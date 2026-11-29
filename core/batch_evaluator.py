"""Formal experiment configuration, eligibility and execution using the demo methods."""

from hashlib import sha256
import json
from time import perf_counter

from core.attacks import apply_character_attack
from core.sample_manager import ROOT
from core.text_attacks import (
    A_FIRST, CONCAT, KEEP_FRONT, MIN_TRUNCATION_SCORED_TOKENS, MIX, TRUNCATE,
    mix_text, truncate_text,
)
from core.word_attacks import WORD_D, WORD_S, apply_word_attack


BATCH_DIR = ROOT / "data/experiments/batch_cross_domain_60"
THRESHOLD = 2.0
EXPERIMENT_SEED = 20261126
METHODS = {
    "同形字符替换": (0.10, 0.30, 0.50),
    "相邻字符交换": (0.10, 0.30, 0.50),
    "字符删除": (0.10, 0.30, 0.50),
    WORD_S: (0.10, 0.30, 0.50),
    WORD_D: (0.10, 0.30, 0.50),
    TRUNCATE: (0.70, 0.50, 0.30),
    MIX: (0.20, 0.30, 0.40),
}
REASONS = {
    "score_short": f"少于 {MIN_TRUNCATION_SCORED_TOKENS} 个评分 Token",
    "no_change": "文本未改变",
    "score_error": "检测异常",
    "attack_error": "攻击执行异常",
    "baseline_not_detected": "原文未检出",
    "threshold_mismatch": "检测阈值不一致",
}


def parameter_label(method, ratio):
    prefix = {TRUNCATE: "保留 ", MIX: "B 占 "}.get(method, "")
    return f"{prefix}{ratio:.0%}"


def trial_specs(samples):
    for pair in samples.pairs.values():
        sample = pair[True]
        for method, ratios in METHODS.items():
            for level, ratio in enumerate(ratios, 1):
                arguments = [EXPERIMENT_SEED, sample["sample_id"], method, level, ratio]
                key = sha256(json.dumps(arguments).encode("ascii")).hexdigest()
                yield {
                    "trial_id": key[:24], "sample_id": sample["sample_id"],
                    "prompt_id": sample["prompt_id"], "domain": sample["domain"], "embedded": True,
                    "method": method, "level": level, "target_ratio": ratio,
                    "seed": int(key[:8], 16),
                }


def source_score(detector, sample):
    started = perf_counter()
    score = detector.detect(sample["text"])
    elapsed = perf_counter() - started
    if (score["threshold"] != THRESHOLD or score["z_score"] != sample["z_score"] or
            score["is_watermarked"] != sample["is_watermarked"] or
            score["scored_tokens"] != sample["scored_tokens"]):
        raise ValueError(f"原文复检与正式归档不同 {sample['sample_id']}")
    return score, elapsed


def eligibility(before, after, changed, scored_tokens, error):
    if error == "attack_error":
        return error
    if before["threshold"] != THRESHOLD or (after and after["threshold"] != THRESHOLD):
        return "threshold_mismatch"
    if not before["is_watermarked"]:
        return "baseline_not_detected"
    if scored_tokens is not None and scored_tokens < MIN_TRUNCATION_SCORED_TOKENS:
        return "score_short"
    if after is None:
        return "score_error"
    if not changed:
        return "no_change"
    return None


def evaluate(detector, samples, baselines, spec, run_id):
    sample = samples.by_id[spec["sample_id"]]
    original = sample["text"]
    before = baselines[sample["sample_id"]]
    method, rate, seed = spec["method"], spec["target_ratio"], spec["seed"]
    tokenizer = detector.tokenizer
    prefix = detector.watermark.config.prefix_length
    started = perf_counter()
    details, after, actual, basis, edited, report, error, technical, b_id = {}, None, None, None, None, "", None, None, None
    try:
        if method == TRUNCATE:
            edited, report, details = truncate_text(tokenizer, original, KEEP_FRONT, rate, prefix)
            actual, basis = details["retained_token_ratio"], "retained_tokens"
        elif method == MIX:
            partner = samples.get(sample["prompt_id"], False)
            b_id = partner["sample_id"]
            edited, report, details = mix_text(
                tokenizer, original, partner["text"], f"{b_id}，生成时未嵌入水印",
                CONCAT, A_FIRST, 0.5, rate,
            )
            actual, basis = details["actual_b_token_ratio"], "b_token_share"
        elif method in (WORD_S, WORD_D):
            edited, report, details = apply_word_attack(original, method, rate, seed)
            actual, basis = details["actual_edit_ratio"], "english_words"
        else:
            edited, report, details = apply_character_attack(original, method, rate, seed, include_details=True)
            actual, basis = details["actual_edit_ratio"], "eligible_english_words"
    except (ValueError, RuntimeError) as exc:
        error, technical = "attack_error", f"{type(exc).__name__}: {exc}"

    attack_seconds = perf_counter() - started
    scored, total, detect_seconds = None, None, None
    if edited is not None:
        started_detection = perf_counter()
        try:
            after = detector.detect(edited)
            scored, total = after["scored_tokens"], after["total_tokens"]
        except (ValueError, RuntimeError) as exc:
            total = len(tokenizer.encode(edited, add_special_tokens=False))
            scored = max(0, total - prefix)
            if edited.strip() and total > prefix:
                error, technical = "score_error", f"{type(exc).__name__}: {exc}"
        detect_seconds = perf_counter() - started_detection

    changed = edited is not None and edited != original
    reason = eligibility(before, after, changed, scored, error)
    delta = after["z_score"] - before["z_score"] if after else None
    return {
        "run_id": run_id, **spec, "source_status": "formal_embedded",
        "original_sha256": sha256(original.encode("utf-8")).hexdigest(),
        "original_retokenization_exact": sample["retokenization_exact"], "b_sample_id": b_id,
        "b_embedded": False if b_id else None, "attack_text": edited,
        "attack_details": details, "attack_log": report, "actual_ratio": actual, "ratio_basis": basis,
        "before": before, "after": after, "before_scored_tokens": before["scored_tokens"],
        "after_scored_tokens": scored, "after_total_tokens": total, "threshold": THRESHOLD,
        "delta_z": delta, "changed": changed, "eligible": not reason,
        "exclusion_reason": reason, "success": after["z_score"] <= THRESHOLD if not reason else None,
        "technical_error": technical, "attack_seconds": attack_seconds,
        "detection_seconds": detect_seconds, "elapsed_seconds": perf_counter() - started,
    }
