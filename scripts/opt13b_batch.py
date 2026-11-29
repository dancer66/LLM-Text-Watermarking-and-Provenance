"""Generate resumable OPT-1.3B/MorphMark-exp pairs from curated JSONL prompts."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import tokenizers
import tempfile
from time import perf_counter

from scripts import opt13b_pilot as pilot

torch = pilot.torch
transformers = pilot.transformers
ROOT = pilot.ROOT
CONFIG_PATH = ROOT / "third_party/MarkLLM/config/MorphMark.json"
PROMPT_DIR = ROOT / "data/prompts/cross_domain_60"
OUTPUT = ROOT / "data/samples/opt13b_cross_domain_60"
DOMAINS = {
    "ST": "science_technology", "NE": "nature_environment", "SE": "society_economy",
    "HC": "history_culture", "DL": "daily_life", "SN": "story_narrative",
}
INPUT_FIELDS = (
    "prompt_id", "domain", "subtopic", "style", "source", "seed", "prompt", "prompt_token_count",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_lines(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream]


def atomic_text(path, content):
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=path.name + ".", suffix=".tmp",
        mode="w", encoding="utf-8", newline="\n", delete=False,
    ) as stream:
        temporary = Path(stream.name)
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(path, document):
    atomic_text(path, json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def save_samples(path, samples):
    atomic_text(path, "".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
        for row in samples.values()
    ))


@contextmanager
def output_lock(directory):
    import msvcrt

    directory.mkdir(parents=True, exist_ok=True)
    # Open without truncating so another process cannot disturb the region being locked.
    with (directory / ".write.lock").open("a+b") as stream:
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError(f"Another batch is writing to {directory}") from error
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def token_fingerprint(tokenizer):
    return hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode("utf-8")).hexdigest()


def load_prompts(path, tokenizer):
    prompts = read_lines(path)
    expected_ids = {f"{prefix}{index:02d}" for prefix in DOMAINS for index in range(1, 11)}
    require(len(prompts) == 60 and {row["prompt_id"] for row in prompts} == expected_ids,
            "Expected all 60 unique formal prompt IDs.")
    require(len({row["seed"] for row in prompts}) == len(prompts), "Prompt seeds are not unique.")
    require(len({row["prompt"] for row in prompts}) == len(prompts), "Duplicate prompts.")
    for row in prompts:
        prompt_id = row["prompt_id"]
        require(row["domain"] == DOMAINS[prompt_id[:2]] and row["source"] == "custom_curated",
                f"{prompt_id}: invalid domain or source")
        require(all(isinstance(row[field], str) and row[field].strip()
                    for field in ("prompt", "subtopic", "style")), f"{prompt_id}: missing text metadata")
        require(type(row["seed"]) is int and 0 <= row["seed"] < 2**32, f"{prompt_id}: invalid seed")
        ids = tokenizer.encode(row["prompt"], add_special_tokens=True)
        require(len(ids) == row["prompt_token_count"] and 25 <= len(ids) <= 35,
                f"{prompt_id}: prompt Token count changed")
    return prompts


def sample_metadata(row, embedded, config):
    return {
        "sample_id": f"{row['prompt_id']}-{'wm' if embedded else 'control'}",
        **{key: row[key] for key in INPUT_FIELDS},
        "embedded": embedded,
        **{key: config[key] for key in (
            "model", "model_revision", "watermark_algorithm", "watermark_config",
            "generation_config", "markllm_commit",
        )},
    }


def detection_fields(result):
    return {key: result[key] for key in (
        "z_score", "is_watermarked", "scored_tokens", "green_tokens", "retokenization_exact",
    )}


def restore_samples(path, prompts, config, tokenizer):
    if not path.is_file():
        return {}
    expected = {}
    for row in prompts:
        for embedded in (True, False):
            sample = sample_metadata(row, embedded, config)
            expected[sample["sample_id"]] = sample
    samples = {}
    for sample in read_lines(path):
        sample_id = sample["sample_id"]
        reference = expected.get(sample_id)
        require(reference is not None and sample_id not in samples, f"Unexpected/duplicate ID: {sample_id}")
        require(all(sample[k] == v for k, v in reference.items()),
                f"{sample_id}: checkpoint metadata differs from the run configuration")
        require(sample["prompt_token_ids"] == tokenizer.encode(sample["prompt"], add_special_tokens=True),
                f"{sample_id}: stored prompt IDs differ")
        raw = sample["generated_token_ids"]
        require(type(raw) is list and len(raw) == sample["generated_token_count"]
                and all(type(token) is int and token >= 0 for token in raw), f"{sample_id}: bad raw IDs")
        require(sample["text"] == decode_text(tokenizer, raw)
                and sample["text_token_ids"] == tokenizer.encode(sample["text"], add_special_tokens=False),
                f"{sample_id}: stored continuation differs from raw IDs")
        require((sample["cpu_detection"] is None and sample["verified_at_utc"] is None)
                or (sample["verified_at_utc"] and all(sample[key] == value for key, value in
                     detection_fields(sample["cpu_detection"]).items())), f"{sample_id}: invalid CPU record")
        samples[sample_id] = sample
    return samples


def decode_text(tokenizer, ids):
    return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def verify_with_cpu(detector, digests, request):
    def reference_digest(context_ids):
        context = tuple(context_ids)
        if context not in digests:
            ids = torch.tensor(context, dtype=torch.long)
            digests[context] = pilot.greenlist_digest(
                detector.watermark.utils.get_greenlist_ids(ids, is_detect=True)
            )
        return digests[context]

    prefix = detector.watermark.config.prefix_length
    for row in request["preflight"]:
        require(reference_digest(row["context_ids"]) == row["greenlist_sha256"], "Preflight green-list mismatch")
    results = {}
    for sample in request["samples"]:
        sample_id = sample["sample_id"]
        raw = sample["generated_token_ids"]
        audit = sample["greenlist_audit"]
        full_ids = sample["prompt_token_ids"] + raw
        start = len(sample["prompt_token_ids"])
        require(len(audit) == (len(raw) if sample["embedded"] else 0), f"{sample_id}: audit count mismatch")
        for position, row in enumerate(audit, start):
            context = full_ids[position - prefix:position]
            require(row["context_ids"] == context and reference_digest(context) == row["greenlist_sha256"],
                    f"{sample_id}: green-list mismatch at continuation position {position - start}")
        ids = detector.tokenizer.encode(sample["text"], add_special_tokens=False)
        require(ids == sample["text_token_ids"], f"{sample_id}: CPU/GPU tokenizer output differs")
        issues = list(sample["generation_issues"])
        exact = ids == raw
        if not exact:
            issues.append("retokenization_differs_from_raw_ids")
        try:
            detection = detector.detect(sample["text"])
        except ValueError:
            if sample["text"].strip() and len(ids) > prefix:
                raise
            issues.append("text_too_short_for_detection")
            detection = {
                "z_score": None, "is_watermarked": None, "threshold": 2.0,
                "total_tokens": len(ids), "scored_tokens": max(0, len(ids) - prefix),
                "green_tokens": None, "red_tokens": None,
            }
        else:
            score, flags = detector.watermark.utils.score_sequence(torch.tensor(ids, dtype=torch.long))
            require(score == detection["z_score"] and detection["threshold"] == 2.0
                    and detection["is_watermarked"] == (score > 2.0)
                    and flags.count(1) + flags.count(0) == detection["scored_tokens"],
                    f"{sample_id}: CPU detector contract mismatch")
            detection.update(green_tokens=flags.count(1), red_tokens=flags.count(0))
        results[sample_id] = {
            **detection, "retokenization_exact": exact, "verified_greenlist_positions": len(audit),
            "technical_issues": issues,
        }
    return {"preflight_positions": len(request["preflight"]), "results": results}


def cpu_worker():
    torch.set_num_threads(1)
    detector = pilot.MorphMarkDetector()
    digests = {}
    hello = {
        "torch": torch.__version__, "transformers": transformers.__version__,
        "tokenizer_sha256": token_fingerprint(detector.tokenizer),
        "z_threshold": detector.watermark.config.z_threshold,
    }
    print(json.dumps(hello), flush=True)
    for line in sys.stdin:
        print(json.dumps(verify_with_cpu(detector, digests, json.loads(line)), allow_nan=False), flush=True)


@contextmanager
def cpu_process():
    with subprocess.Popen(
        [str(pilot.CPU_PYTHON), "-B", "-u", "-m", "scripts.opt13b_batch", "--cpu-worker"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8", cwd=ROOT,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    ) as process:
        try:
            yield process
        finally:
            process.stdin.close()


def verify(process, path, samples, ids, preflight=()):
    selected = [samples[sample_id] for sample_id in ids]
    process.stdin.write(json.dumps({"preflight": preflight, "samples": selected}) + "\n")
    process.stdin.flush()
    response = process.stdout.readline()
    require(response, "Independent CPU verifier exited; see the preceding traceback.")
    checked = json.loads(response)
    require(set(checked["results"]) == set(ids) and checked["preflight_positions"] == len(preflight),
            "Incomplete CPU verifier response")
    for sample in selected:
        result = checked["results"][sample["sample_id"]]
        sample.update(detection_fields(result), cpu_detection=result, verified_at_utc=now())
    save_samples(path, samples)
    return checked["preflight_positions"]


def greenlist_preflight(prompts, tokenizer, adapter):
    native_config = pilot.copy(adapter.official_cpu_utils.config)
    native_config.device = "cuda"
    native = pilot.MorphMarkUtils(native_config)
    prefix = adapter.prefix_length
    adapter.audit.clear()
    different = 0
    for row in prompts:
        ids = tokenizer.encode(row["prompt"], add_special_tokens=True)
        for end in range(prefix, len(ids) + 1):
            context = torch.tensor(ids[end - prefix:end], device="cuda")
            routed = adapter.get_greenlist_ids(context)
            different += int(not torch.equal(routed, native.get_greenlist_ids(context)))
    return adapter.audit.copy(), different


def generate(model, tokenizer, adapter, processor, row, embedded, config):
    from transformers import LogitsProcessorList

    options = config["generation_config"]
    encoded = tokenizer(row["prompt"], return_tensors="pt", add_special_tokens=True).to("cuda")
    prompt_ids = encoded.input_ids[0].tolist()
    torch.manual_seed(row["seed"])
    torch.cuda.manual_seed(row["seed"])
    adapter.audit.clear()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **encoded, **pilot.GENERATION, suppress_tokens=options["suppressed_token_ids"],
            logits_processor=LogitsProcessorList([processor] if embedded else []),
        )
    torch.cuda.synchronize()
    elapsed = perf_counter() - started
    peak = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    output_ids = output[0].tolist()
    require(output_ids[:len(prompt_ids)] == prompt_ids, f"{row['prompt_id']}: unexpected prompt boundary")
    ids = output_ids[len(prompt_ids):]
    text = decode_text(tokenizer, ids)
    text_ids = tokenizer.encode(text, add_special_tokens=False)
    special = sorted(set(ids).intersection(options["suppressed_token_ids"]))
    issues = []
    if len(ids) != options["max_new_tokens"]:
        issues.append("early_eos" if ids and ids[-1] == tokenizer.eos_token_id else "unexpected_length")
    if special:
        issues.append("unexpected_suppressed_token")
    if "\ufffd" in text:
        issues.append("unicode_replacement_character")
    return {
        **sample_metadata(row, embedded, config),
        "prompt_token_ids": prompt_ids, "generated_token_ids": ids, "generated_token_count": len(ids),
        "text": text, "text_token_ids": text_ids, "generation_issues": issues,
        "unexpected_token_ids": special, "seconds": elapsed, "generated_at_utc": now(),
        "peak_allocated_bytes": peak, "peak_reserved_bytes": reserved,
        "greenlist_audit": adapter.audit.copy(), "cpu_detection": None, "verified_at_utc": None,
        "z_score": None, "is_watermarked": None, "scored_tokens": None, "green_tokens": None,
        "retokenization_exact": ids == text_ids,
    }


def gpu_info():
    properties = torch.cuda.get_device_properties(0)
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", "0"], text=True,
    ).strip()
    return {
        "name": properties.name, "total_memory_bytes": properties.total_memory,
        "driver": driver, "cuda_runtime": torch.version.cuda, "torch": torch.__version__,
        "transformers": transformers.__version__, "python": platform.python_version(),
    }


def run(args):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    output = args.output.resolve()
    pilot_dir = pilot.PILOT.resolve()
    require(output != pilot_dir and pilot_dir not in output.parents and output not in pilot_dir.parents,
            "Select an independent output directory; the pilot data is protected.")
    require(args.prompts.is_file() and pilot.CPU_PYTHON.is_file(), "Prompt file or CPU interpreter is missing.")
    require(torch.cuda.is_available(), "CUDA is unavailable in .venv-gen.")
    weight = pilot.SNAPSHOT / "pytorch_model.bin"
    require(weight.is_file() and weight.stat().st_size == pilot.CHECKPOINT_SIZE
            and sha256_file(weight) == pilot.CHECKPOINT_SHA256, "Local pinned OPT weight is missing or corrupt.")
    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(pilot.SNAPSHOT, use_fast=True, local_files_only=True)
    prompts = load_prompts(args.prompts, tokenizer)
    expected_input_sha = sha256_file(args.prompts)
    markllm_root = CONFIG_PATH.parents[1]
    manifest_path = markllm_root / "UPSTREAM.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        require(manifest["commit"] == pilot.MARKLLM_COMMIT, "MarkLLM revision differs from the pilot.")
        for name, expected in manifest["sha256"].items():
            require(sha256_file(markllm_root / name) == expected, f"Vendored MarkLLM file changed: {name}")
        commit = manifest["commit"]
    else:
        commit = subprocess.check_output(["git", "-C", str(markllm_root), "rev-parse", "HEAD"], text=True).strip()
        require(commit == pilot.MARKLLM_COMMIT, "Local MarkLLM revision differs from the pilot.")
        require(not subprocess.check_output(
            ["git", "-C", str(markllm_root), "status", "--porcelain", "--untracked-files=no"], text=True,
        ).strip(), "Tracked MarkLLM source/config is locally modified.")
    model_config = AutoConfig.from_pretrained(pilot.SNAPSHOT, local_files_only=True)
    watermark_config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    require(watermark_config == read_lines(pilot.PILOT / "samples.jsonl")[0]["watermark_parameters"],
            "MorphMark parameters differ from the verified pilot.")
    generation_config = {
        **pilot.GENERATION, "dtype": "float16", "batch_size": 1, "attn_implementation": "sdpa",
        "suppressed_token_ids": sorted(set(tokenizer.all_special_ids) |
                                       set(range(len(tokenizer), model_config.vocab_size))),
    }
    detector = pilot.MorphMarkDetector()
    require(tokenizer.get_vocab() == detector.tokenizer.get_vocab()
            and tokenizer.all_special_ids == detector.tokenizer.all_special_ids, "CPU/GPU vocabulary mismatch.")
    adapter = pilot.CpuGreenlists(detector.watermark.utils)
    processor = pilot.MorphMarkLogitsProcessor(detector.watermark.config, adapter)

    with output_lock(output), cpu_process() as cpu:
        config_path = output / "manifest.json"
        samples_path = output / "samples.jsonl"
        state_path = output / "runtime.json"
        cpu_info = json.loads(cpu.stdout.readline())
        require(cpu_info["z_threshold"] == 2.0
                and cpu_info["tokenizer_sha256"] == token_fingerprint(detector.tokenizer),
                "Independent CPU detector config or tokenizer mismatch.")
        config = {
            "schema_version": 1, "prompt_file_sha256": expected_input_sha, "planned_prompts": len(prompts),
            "model": pilot.MODEL, "model_revision": pilot.REVISION, "checkpoint_sha256": pilot.CHECKPOINT_SHA256,
            "watermark_algorithm": "MorphMark-exp", "markllm_commit": commit, "watermark_config": watermark_config,
            "generation_config": generation_config, "gpu": gpu_info(), "cpu": cpu_info,
            "tokenizer": {
                "class": type(tokenizer).__name__, "revision": pilot.REVISION,
                "tokenizers_version": tokenizers.__version__,
                "sha256": token_fingerprint(tokenizer), "prompt_add_special_tokens": True,
                "detector_add_special_tokens": False, "decode_clean_up_tokenization_spaces": False,
            },
        }
        if config_path.exists():
            require(args.resume, "Output already exists; pass --resume to continue.")
            require(json.loads(config_path.read_text(encoding="utf-8")) == config,
                    "Resume refused: input, model, sampling, or environment config has changed.")
        else:
            require(not samples_path.exists() and not state_path.exists(),
                    "Output contains data without a compatibility manifest.")
            save_json(config_path, config)
        samples = restore_samples(samples_path, prompts, config, tokenizer)
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {
            "sessions": [], "preflight": None, "gate": None,
        }
        session = {"started_at_utc": now(), "requested_groups": args.limit, "resumed": bool(args.resume),
                   "records_at_start": len(samples)}
        state["sessions"].append(session)
        save_json(state_path, state)
        started_at = perf_counter()

        target = [
            (row, embedded, sample_metadata(row, embedded, config)["sample_id"])
            for row in prompts[:args.limit] for embedded in (True, False)
        ]
        gate_ids = [sample_id for _, _, sample_id in target[:6]]
        preflight, different = greenlist_preflight(prompts[:3], tokenizer, adapter)
        checked = verify(cpu, samples_path, samples, [], preflight)
        state["preflight"] = {"cpu_matches": checked, "positions": len(preflight), "native_cuda_differs": different}
        save_json(state_path, state)
        print(f"Preflight: {checked}/{len(preflight)} green lists match independent CPU; "
              f"native CUDA differs at {different}. {len(samples)} checkpointed records.", flush=True)

        if any(sample_id not in samples for _, _, sample_id in target):
            load_start = perf_counter()
            model = AutoModelForCausalLM.from_pretrained(
                pilot.SNAPSHOT, dtype=torch.float16, device_map={"": "cuda:0"},
                local_files_only=True, use_safetensors=False, weights_only=True, attn_implementation="sdpa",
            ).eval()
            torch.cuda.synchronize()
            require(all(p.device.type == "cuda" and p.dtype == torch.float16 for p in model.parameters()),
                    "Expected all model parameters on CUDA in FP16.")
            session["model_load_seconds"] = perf_counter() - load_start
            session["model_loaded_allocated_bytes"] = torch.cuda.memory_allocated()
            print(f"OPT loaded in {session['model_load_seconds']:.2f}s on CUDA FP16.", flush=True)

        for index, (row, embedded, sample_id) in enumerate(target, start=1):
            if sample_id not in samples:
                sample = generate(model, tokenizer, adapter, processor, row, embedded, config)
                samples[sample_id] = sample
                save_samples(samples_path, samples)
                print(f"{index}/{len(target)} {sample_id}: {sample['generated_token_count']} new Tokens, "
                      f"{sample['seconds']:.2f}s, checkpointed.", flush=True)
            if index == len(gate_ids):
                verify(cpu, samples_path, samples, gate_ids)
                issues = {key: samples[key]["cpu_detection"]["technical_issues"] for key in gate_ids
                          if samples[key]["cpu_detection"]["technical_issues"]}
                state["gate"] = {"sample_ids": gate_ids, "issues": issues, "passed": not issues}
                save_json(state_path, state)
                require(not issues, f"Technical anomalies in the initial groups: {issues}")
                print(f"Initial technical gate passed ({len(gate_ids)} samples); "
                      f"z-scores: {[(key, round(samples[key]['z_score'], 4)) for key in gate_ids]}", flush=True)
            elif index > len(gate_ids) and (index % 12 == 0 or index == len(target)):
                pending = [key for _, _, key in target[:index] if samples[key]["cpu_detection"] is None]
                if pending:
                    verify(cpu, samples_path, samples, pending)
                    print(f"Independent CPU validated {index}/{len(target)} samples.", flush=True)

        session["wall_seconds"] = perf_counter() - started_at
        session["finished_at_utc"] = now()
        save_json(state_path, state)
        from scripts.opt13b_batch_report import write_report
        write_report(output, prompts, config, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, default=PROMPT_DIR / "prompts.jsonl")
    parser.add_argument("--output", "--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--limit", type=int, default=60, help="Process at most this many groups from the start.")
    parser.add_argument("--resume", action="store_true", help="Reuse compatible checkpointed samples.")
    parser.add_argument("--cpu-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.cpu_worker:
        cpu_worker()
    else:
        if not 1 <= args.limit <= 60:
            parser.error("--limit must be between 1 and 60.")
        run(args)


if __name__ == "__main__":
    main()
