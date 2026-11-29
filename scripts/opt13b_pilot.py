"""Generate exactly five local OPT-1.3B pairs and verify them in the CPU demo environment."""

import argparse
from copy import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "_model_cache"
MODEL = "facebook/opt-1.3b"
REVISION = "3f5c25d0bc631cb57ac65913f76e22c2dfb61d62"
CHECKPOINT_SIZE = 2631639353
CHECKPOINT_SHA256 = "cf7d5c970d6ddbd3b03009b397c0422e147edd5c8020d47a8d2fac0b11a3b08d"
SNAPSHOT = CACHE / "hub" / "models--facebook--opt-1.3b" / "snapshots" / REVISION
CPU_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
PILOT = ROOT / "data" / "samples" / "opt13b_pilot"
MARKLLM_COMMIT = "0a4fe8c642b31b8a8c4993615b1c70a0c300d918"
PROMPTS = (
    "A city library is often described as a quiet place, but its most important work happens when people share what they learn.",
    "The best way to plan a long walk through the mountains is to pay attention to the weather, the terrain, and the people in the group.",
    "When a garden has been left unattended for several seasons, restoring it begins with observing which plants have survived.",
    "The first lesson in repairing an old bicycle is to understand how its different parts work together.",
    "At the beginning of the school year, the science club decided to build a simple weather station on the roof.",
)
GENERATION = {
    "do_sample": True, "temperature": 0.8, "top_p": 0.95, "top_k": 0,
    "min_new_tokens": 216, "max_new_tokens": 216, "num_beams": 1,
    "use_cache": True, "renormalize_logits": True,
}

# Assign cache locations before importing Torch/Hub/Transformers.
os.environ.update({
    "HF_HOME": str(CACHE),
    "HF_HUB_CACHE": str(CACHE / "hub"),
    "HF_XET_CACHE": str(CACHE / "xet"),
    "TORCH_HOME": str(CACHE / "torch"),
    "HF_HUB_OFFLINE": "1",
})

import torch
import transformers
from core.detector import MorphMarkDetector
from core.gpu_greenlists import CpuGreenlists, greenlist_digest
from watermark.morphmark.morphmark import MorphMarkLogitsProcessor, MorphMarkUtils


def cpu_worker():
    request = json.load(sys.stdin)
    torch.set_num_threads(1)
    detector = MorphMarkDetector()
    watermark = detector.watermark
    digests = {}

    def reference_digest(context_ids):
        context = tuple(context_ids)
        if context not in digests:
            ids = torch.tensor(context, dtype=torch.long)
            digests[context] = greenlist_digest(watermark.utils.get_greenlist_ids(ids, is_detect=True))
        return digests[context]

    for row in request["preflight"]:
        assert reference_digest(row["context_ids"]) == row["greenlist_sha256"], row["context_ids"]

    results = {}
    for sample in request["samples"]:
        audited = sample["greenlist_audit"]
        prefix_length = watermark.config.prefix_length
        full_ids = sample["prompt_token_ids"] + sample["generated_token_ids"]
        start = len(sample["prompt_token_ids"])
        if sample["embedded"]:
            assert len(audited) == len(sample["generated_token_ids"])
        else:
            assert not audited
        for position, row in enumerate(audited, start=start):
            expected = full_ids[position - prefix_length:position]
            assert row["context_ids"] == expected, (sample["sample_id"], position)
            assert reference_digest(expected) == row["greenlist_sha256"], (sample["sample_id"], position)

        text = sample["text"]
        ids = detector.tokenizer.encode(text, add_special_tokens=False)
        assert ids == sample["text_token_ids"], sample["sample_id"]
        assert ids == sample["generated_token_ids"][:len(ids)], sample["sample_id"]
        result = detector.detect(text)
        score, flags = watermark.utils.score_sequence(torch.tensor(ids, dtype=torch.long))
        assert score == result["z_score"]
        results[sample["sample_id"]] = {
            **result,
            "green_tokens": flags.count(1),
            "red_tokens": flags.count(0),
            "retokenization_exact": ids == sample["generated_token_ids"],
            "verified_greenlist_positions": len(audited),
        }
    print(json.dumps({
        "cpu_torch_version": torch.__version__,
        "cpu_transformers_version": transformers.__version__,
        "preflight_positions": len(request["preflight"]),
        "results": results,
    }))


def run_cpu_verification(preflight, samples):
    process = subprocess.run(
        [str(CPU_PYTHON), "-m", "scripts.opt13b_pilot", "--cpu-worker"],
        cwd=ROOT, input=json.dumps({"preflight": preflight, "samples": samples}),
        text=True, encoding="utf-8", capture_output=True, check=False,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    if process.returncode:
        raise RuntimeError(f"Existing CPU detector verification failed:\n{process.stderr}")
    return json.loads(process.stdout)


def preflight_greenlists(detector, tokenizer, adapter):
    native_config = copy(detector.watermark.config)
    native_config.device = "cuda"
    native = MorphMarkUtils(native_config)
    native_different = 0
    prefix = adapter.prefix_length
    for prompt in PROMPTS:
        ids = tokenizer.encode(prompt, add_special_tokens=True)
        assert ids[1:] == detector.tokenizer.encode(prompt, add_special_tokens=False)
        for end in range(prefix, len(ids) + 1):
            context = torch.tensor(ids[end - prefix:end], device="cuda")
            routed = adapter.get_greenlist_ids(context)
            native_different += int(not torch.equal(routed, native.get_greenlist_ids(context)))
    preflight = adapter.audit.copy()
    verification = run_cpu_verification(preflight, [])
    print(f"Green-list preflight: {len(preflight)} ordered lists match the demo CPU; "
          f"native CUDA differs at {native_different} positions.", flush=True)
    return preflight, native_different, verification


def validated_text(tokenizer, ids):
    # A hard length cut can stop inside a UTF-8 character or affect the final BPE piece.
    # Preserve raw IDs and allow a bounded suffix-only trim decided before scoring.
    for trim in range(9):
        retained = ids[:len(ids) - trim]
        text = tokenizer.decode(retained, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if "\ufffd" not in text and tokenizer.encode(text, add_special_tokens=False) == retained:
            return text, retained, trim
    raise ValueError("Generation did not round-trip after checking up to eight trailing IDs.")


def _dump_lines(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def generate_pilot():
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device is available in .venv-gen.")
    from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

    stamp = SNAPSHOT / "pytorch_model.bin"
    if stamp.stat().st_size != CHECKPOINT_SIZE:
        raise ValueError("The local OPT checkpoint size does not match the pinned Hub revision.")
    digest = hashlib.sha256()
    with stamp.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("The local OPT checkpoint SHA-256 does not match the pinned Hub revision.")

    torch.set_num_threads(1)
    detector = MorphMarkDetector()
    tokenizer = AutoTokenizer.from_pretrained(SNAPSHOT, use_fast=True, local_files_only=True)
    assert tokenizer.get_vocab() == detector.tokenizer.get_vocab()
    assert tokenizer.all_special_ids == detector.tokenizer.all_special_ids
    assert detector.watermark.config.type == "exp" and not detector.watermark.config.ewd
    adapter = CpuGreenlists(detector.watermark.utils)
    processor = MorphMarkLogitsProcessor(detector.watermark.config, adapter)
    preflight, native_different, checked = preflight_greenlists(detector, tokenizer, adapter)

    load_start = perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        SNAPSHOT, dtype=torch.float16, device_map={"": "cuda:0"},
        local_files_only=True, use_safetensors=False, weights_only=True,
        attn_implementation="sdpa",
    ).eval()
    torch.cuda.synchronize()
    load_seconds = perf_counter() - load_start
    assert all(parameter.device.type == "cuda" and parameter.dtype == torch.float16
               for parameter in model.parameters())
    loaded_bytes = torch.cuda.memory_allocated()
    print(f"OPT loaded on CUDA FP16 in {load_seconds:.2f}s, "
          f"{loaded_bytes / 2**20:.1f} MiB allocated.", flush=True)

    # OPT has padded output slots beyond the tokenizer vocabulary.
    suppressed = sorted(set(tokenizer.all_special_ids) |
                        set(range(len(tokenizer), model.config.vocab_size)))
    config_file = ROOT / "third_party" / "MarkLLM" / "config" / "MorphMark.json"
    watermark_parameters = json.loads(config_file.read_text(encoding="utf-8"))
    raw_output = ROOT / "_tmp_gen" / "opt13b_pilot_unverified.jsonl"
    raw_output.parent.mkdir(parents=True, exist_ok=True)
    samples = []
    for pair, prompt in enumerate(PROMPTS, start=1):
        encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to("cuda")
        prompt_ids = encoded.input_ids[0].tolist()
        seed = 2026112500 + pair
        for embedded in (True, False):
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            adapter.audit.clear()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started = perf_counter()
            with torch.inference_mode():
                output = model.generate(
                    **encoded, **GENERATION, suppress_tokens=suppressed,
                    logits_processor=LogitsProcessorList([processor] if embedded else []),
                )
            torch.cuda.synchronize()
            elapsed = perf_counter() - started
            peak = torch.cuda.max_memory_allocated()
            reserved = torch.cuda.max_memory_reserved()
            output_ids = output[0].tolist()
            assert output_ids[:len(prompt_ids)] == prompt_ids
            new_ids = output_ids[len(prompt_ids):]
            assert len(new_ids) == GENERATION["max_new_tokens"]
            assert not any(token in suppressed for token in new_ids)
            text, text_ids, trimmed = validated_text(tokenizer, new_ids)
            sample = {
                "sample_id": f"opt13b-{pair:02d}-{'wm' if embedded else 'control'}",
                "pair": pair, "embedded": embedded, "model": MODEL, "revision": REVISION,
                "markllm_commit": MARKLLM_COMMIT, "prompt": prompt, "seed": seed,
                "generation_parameters": {**GENERATION, "dtype": "float16", "batch_size": 1,
                                          "attn_implementation": "sdpa", "suppressed_token_ids": suppressed},
                "watermark_parameters": watermark_parameters,
                "prompt_token_ids": prompt_ids, "generated_token_ids": new_ids,
                "generated_token_count": len(new_ids), "text_token_ids": text_ids,
                "trimmed_suffix_tokens": trimmed, "text": text,
                "seconds": elapsed, "peak_allocated_bytes": peak, "peak_reserved_bytes": reserved,
                "greenlist_audit": adapter.audit.copy(),
            }
            samples.append(sample)
            _dump_lines(raw_output, samples)
            print(f"{sample['sample_id']}: {len(new_ids)} generated, {len(text_ids)} exported IDs, "
                  f"{elapsed:.2f}s, peak {peak / 2**20:.1f} MiB allocated.", flush=True)

    verified = run_cpu_verification(preflight, samples)
    for sample in samples:
        sample["cpu_detection"] = verified["results"][sample["sample_id"]]
        assert sample["cpu_detection"]["green_tokens"] + sample["cpu_detection"]["red_tokens"] == \
            sample["cpu_detection"]["scored_tokens"]
    PILOT.mkdir(parents=True, exist_ok=True)
    _dump_lines(PILOT / "samples.jsonl", samples)
    summary = {
        "model": MODEL, "revision": REVISION, "checkpoint_sha256": CHECKPOINT_SHA256,
        "gpu": torch.cuda.get_device_name(), "gpu_torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda, "transformers_version": transformers.__version__,
        "loaded_allocated_bytes": loaded_bytes, "load_seconds": load_seconds,
        "preflight_positions": checked["preflight_positions"],
        "native_cuda_different_positions": native_different,
        "cpu_torch_version": verified["cpu_torch_version"],
        "cpu_transformers_version": verified["cpu_transformers_version"],
        "verified_generation_positions": sum(s["cpu_detection"]["verified_greenlist_positions"] for s in samples),
        "results": [{"sample_id": s["sample_id"], "embedded": s["embedded"], "seconds": s["seconds"],
                     "peak_allocated_bytes": s["peak_allocated_bytes"],
                     "peak_reserved_bytes": s["peak_reserved_bytes"],
                     "trimmed_suffix_tokens": s["trimmed_suffix_tokens"], **s["cpu_detection"]} for s in samples],
    }
    (PILOT / "run.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-worker", action="store_true", help=argparse.SUPPRESS)
    if parser.parse_args().cpu_worker:
        cpu_worker()
    else:
        generate_pilot()
