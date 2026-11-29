"""Run the reproducible CPU-only formal MorphMark robustness benchmark."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import msvcrt
import os
from pathlib import Path
from time import perf_counter

import torch

from core.batch_evaluator import (
    BATCH_DIR, EXPERIMENT_SEED, METHODS, THRESHOLD, evaluate, source_score, trial_specs,
)
from core.detector import MorphMarkDetector
from core.sample_manager import ROOT, SampleManager
from core.text_attacks import A_FIRST, CONCAT, KEEP_FRONT, MIN_TRUNCATION_SCORED_TOKENS
from core.word_attacks import _load_wordnet


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save_json(path, payload):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staging.replace(path)


def config_for(samples, detector, wordnet):
    files = (
        "core/attacks.py", "core/word_attacks.py", "core/text_attacks.py", "core/batch_evaluator.py",
        "core/detector.py", "third_party/MarkLLM/config/MorphMark.json",
        "third_party/MarkLLM/watermark/morphmark/morphmark.py",
    )
    return {
        "schema_version": 1, "experiment_seed": EXPERIMENT_SEED, "threshold": THRESHOLD,
        "population": "embedded=true", "minimum_scored_tokens": MIN_TRUNCATION_SCORED_TOKENS,
        "exclude_unchanged": True, "sample_sha256": samples.digest, "expected_trials": 1260,
        "methods": {method: list(rates) for method, rates in METHODS.items()},
        "truncate_direction": KEEP_FRONT,
        "mix_mode": CONCAT, "mix_order": A_FIRST, "mix_b": "paired embedded=false",
        "wordnet": wordnet.get_version(),
        "packages": {name: version(name) for name in ("torch", "transformers", "tokenizers", "nltk", "regex")},
        "tokenizer_sha256": sha256(detector.tokenizer.backend_tokenizer.to_str().encode("utf-8")).hexdigest(),
        "implementation_sha256": {
            path: sha256((ROOT / path).read_bytes()).hexdigest() for path in files
        },
    }


def restored(stream, specs, run_id):
    records = {}
    stream.seek(0)
    while line := stream.readline():
        if not line.endswith(b"\n"):
            stream.seek(-len(line), os.SEEK_CUR)
            stream.truncate()
            stream.flush()
            os.fsync(stream.fileno())
            break
        row = json.loads(line)
        trial_id = row["trial_id"]
        spec = specs.get(trial_id)
        if (trial_id in records or spec is None or row["run_id"] != run_id or
                any(row[key] != value for key, value in spec.items())):
            raise ValueError(f"Incompatible or duplicate checkpoint row: {trial_id}")
        records[trial_id] = row
    return records


def save_trial(stream, records, row):
    encoded = json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    stream.write(encoded + b"\n")
    stream.flush()
    os.fsync(stream.fileno())
    records[row["trial_id"]] = row


def without_timings(row):
    return {key: value for key, value in row.items() if not key.endswith("_seconds")}


def run(output, resume, preflight_only):
    output = output.resolve()
    stock = BATCH_DIR.parent
    if output == stock or output in stock.parents or (ROOT / "data/samples") in (output, *output.parents):
        raise ValueError("Use a dedicated batch output directory.")
    torch.set_num_threads(1)
    samples = SampleManager()
    detector = MorphMarkDetector()
    config = config_for(samples, detector, _load_wordnet())
    run_id = sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()[:20]
    config["run_id"] = run_id
    specs = {spec["trial_id"]: spec for spec in trial_specs(samples)}
    if len(specs) != config["expected_trials"]:
        raise ValueError("Incomplete or duplicate trial configuration.")
    domains = list(dict.fromkeys(spec["domain"] for spec in specs.values()))[:4]
    pilot_ids = {samples.prompt_ids(domain)[0] for domain in domains}
    preflight = [spec for spec in specs.values() if spec["prompt_id"] in pilot_ids]
    preflight_ids = {spec["trial_id"] for spec in preflight}

    output.mkdir(parents=True, exist_ok=True)
    with (output / ".write.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            _run_locked(output, resume, preflight_only, samples, detector, config, specs, preflight, preflight_ids)
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def _run_locked(output, resume, preflight_only, samples, detector, config, specs, preflight, preflight_ids):
    config_path, result_path = output / "config.json", output / "results.jsonl"
    runtime_path = output / "runtime.json"
    if config_path.exists():
        if not resume:
            raise ValueError("The output already exists. Use --resume.")
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("Batch configuration or input changed. Select another output directory.")
    else:
        if any(path.exists() for path in (result_path, runtime_path, output / "summary.json", output / "REPORT.md")):
            raise ValueError("Output contains results without a configuration.")
        save_json(config_path, config)
    runtime = json.loads(runtime_path.read_text(encoding="utf-8")) if runtime_path.exists() else {
        "sessions": [], "baselines": {}, "preflight": None,
    }
    run_id = config["run_id"]
    stage_started = perf_counter()
    with result_path.open("a+b") as stream:
        records = restored(stream, specs, run_id)
        session = {"started_at_utc": timestamp(), "records_at_start": len(records)}
        runtime["sessions"].append(session)
        save_json(runtime_path, runtime)
        baseline_by_id = {}

        def evaluate_spec(spec):
            key = spec["sample_id"]
            if key not in baseline_by_id:
                score, elapsed = source_score(detector, samples.by_id[key])
                baseline_by_id[key] = score
                runtime["baselines"][key] = {"score": score, "detection_seconds": elapsed}
            return evaluate(detector, samples, baseline_by_id, spec, run_id)

        def compute_missing(trials):
            for spec in trials:
                key = spec["trial_id"]
                if key not in records:
                    save_trial(stream, records, evaluate_spec(spec))
                    if len(records) % 84 == 0:
                        save_json(runtime_path, runtime)
                        print(f"{len(records)}/{len(specs)} trials saved", flush=True)

        print(f"{len(records)} existing trials; CPU-only run {run_id}.", flush=True)
        try:
            compute_missing(preflight)
            if not runtime["preflight"]:
                gate = [records[spec["trial_id"]] for spec in preflight]
                for row in gate:
                    if row["after"] is None or row["technical_error"]:
                        raise ValueError(f"Preflight failed on {row['trial_id']}")
                replay = preflight[:21]
                for spec in replay:
                    if without_timings(evaluate_spec(spec)) != without_timings(records[spec["trial_id"]]):
                        raise ValueError(f"Seed replay differs: {spec['trial_id']}")
                runtime["preflight"] = {
                    "trials": len(gate),
                    "sample_ids": list(dict.fromkeys(row["sample_id"] for row in gate)),
                    "replayed_trials": len(replay),
                    "mean_detection_seconds": sum(row["detection_seconds"] for row in gate) / len(gate),
                    "max_detection_seconds": max(row["detection_seconds"] for row in gate),
                    "passed": True,
                }
                save_json(runtime_path, runtime)
                print(f"Preflight passed: {len(gate)} trials across four domains; "
                      f"{len(replay)} replayed identically. "
                      f"Mean CPU score {runtime['preflight']['mean_detection_seconds']:.3f}s", flush=True)

            if not preflight_only:
                compute_missing(spec for key, spec in specs.items() if key not in preflight_ids)
        except BaseException as exc:
            session["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            session["finished_at_utc"] = timestamp()
            session["wall_seconds"] = perf_counter() - stage_started
            session["records_at_end"] = len(records)
            save_json(runtime_path, runtime)

    if not preflight_only:
        from core.batch_statistics import write_outputs
        write_outputs(output)
    print(f"Completed {len(records)}/{len(specs)} trials.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=BATCH_DIR)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    run(args.output, args.resume, args.preflight_only)
