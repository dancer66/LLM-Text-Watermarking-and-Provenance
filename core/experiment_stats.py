"""Persist and summarize paired watermark detection trials."""

import hashlib
import json
from collections import defaultdict
from datetime import datetime
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from uuid import uuid4


DEBUG = "功能调试"
UNKNOWN = "来源未知"
CONFIRMED = "已确认的真实 MorphMark 水印"
CONTROL = "正式无水印对照"
SOURCE_STATUSES = (DEBUG, UNKNOWN, CONFIRMED, CONTROL)


def build_record(original, edited, before, after, sample_id, source, provenance, applied):
    """Capture the scores and provenance of one completed text edit."""
    provenance = (provenance or "").strip()
    if original == edited:
        raise ValueError("两侧文本相同，暂无可保存的扰动试验。")
    if not _valid_detection(before) or not _valid_detection(after):
        raise ValueError("请先完成两侧的有效检测。")
    if before["threshold"] != after["threshold"]:
        raise ValueError("两侧检测阈值不同，请重新检测。")
    if source not in SOURCE_STATUSES:
        raise ValueError("请选择有效的样本来源状态。")
    if source == CONFIRMED and not provenance:
        raise ValueError("请填写真实水印的来源依据，例如生成批次或记录编号。")

    record = {
        "record_id": uuid4().hex,
        "recorded_at": None,
        "sample_id": (sample_id or "").strip(),
        "sample_sha256": hashlib.sha256(original.encode("utf-8")).hexdigest(),
        "source_status": source,
        "source_reference": provenance,
        "original_text": original,
        "edited_text": edited,
        "attack_method": applied["method"] if applied else "手动编辑",
        "requested_eligible_word_ratio": applied["rate"] if applied else None,
        "seed": applied["seed"] if applied else None,
        "before": before,
        "after": after,
        "delta_z": after["z_score"] - before["z_score"],
    }
    if applied and "word_edit_details" in applied:
        record["word_edit_details"] = applied["word_edit_details"]
    if applied and "text_attack_details" in applied:
        record["text_attack_details"] = applied["text_attack_details"]
        if applied["text_attack_details"].get("short_sample"):
            record["asr_ineligible_reason"] = "short_truncation"
    return record


def _valid_detection(result):
    return (
        isinstance(result, dict)
        and type(result.get("is_watermarked")) is bool
        and all(
            type(result.get(key)) in (int, float) and isfinite(result[key])
            for key in ("z_score", "threshold")
        )
    )


def eligible_for_asr(record):
    return (
        record["source_status"] == CONFIRMED
        and not record.get("asr_ineligible_reason")
        and bool(record["source_reference"].strip())
        and record["original_text"] != record["edited_text"]
        and _valid_detection(record["before"])
        and _valid_detection(record["after"])
        and record["before"]["threshold"] == record["after"]["threshold"]
        and record["before"]["is_watermarked"]
    )


def summarize(records):
    eligible = [record for record in records if eligible_for_asr(record)]
    successes = sum(not record["after"]["is_watermarked"] for record in eligible)
    count = len(records)
    return {
        "trials": count,
        "samples": len({record["sample_sha256"] for record in records}),
        "asr_trials": len(eligible),
        "asr_samples": len({record["sample_sha256"] for record in eligible}),
        "mean_delta_z": sum(record["delta_z"] for record in records) / count if count else None,
        "successes": successes,
        "asr": successes / len(eligible) if eligible else None,
    }


def group_by_method(records):
    groups = defaultdict(list)
    for record in records:
        groups[record["attack_method"]].append(record)
    return [(method, summarize(group)) for method, group in sorted(groups.items())]


def _valid_record(record):
    if not isinstance(record, dict):
        return False
    string_fields = (
        "record_id", "recorded_at", "sample_id", "sample_sha256", "source_status",
        "source_reference", "original_text", "edited_text", "attack_method",
    )
    rate = record.get("requested_eligible_word_ratio")
    seed = record.get("seed")
    return (
        all(isinstance(record.get(key), str) for key in string_fields)
        and record["source_status"] in SOURCE_STATUSES
        and (rate is None or (type(rate) in (float, int) and 0 < rate <= 1))
        and (seed is None or type(seed) is int)
        and _valid_detection(record.get("before"))
        and _valid_detection(record.get("after"))
        and type(record.get("delta_z")) in (float, int)
        and isfinite(record["delta_z"])
    )


def _json_line(record):
    return json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"


class ExperimentStore:
    """Local JSONL store. A saved detection ID can only be appended once."""

    def __init__(self, path):
        self.path = Path(path)
        self.lock = Lock()

    def _read(self):
        records = {}
        skipped = 0
        try:
            stream = self.path.open("rb")
        except FileNotFoundError:
            return [], 0
        with stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    if not _valid_record(record) or record["record_id"] in records:
                        raise ValueError("Invalid or duplicate record")
                    records[record["record_id"]] = record
                except ValueError:
                    skipped += 1
        return list(records.values()), skipped

    def read(self):
        with self.lock:
            return self._read()

    def save(self, record):
        with self.lock:
            records, _ = self._read()
            if any(existing["record_id"] == record["record_id"] for existing in records):
                return False
            saved = {**record, "recorded_at": datetime.now().astimezone().isoformat(timespec="seconds")}
            payload = _json_line(saved).encode("utf-8")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a+b") as stream:
                if stream.tell():
                    stream.seek(-1, 2)
                    if stream.read(1) != b"\n":
                        payload = b"\n" + payload
                stream.write(payload)
            return True

    def export(self):
        records, skipped = self.read()
        if not records:
            return None, skipped
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n",
            prefix="morphmark-experiments-", suffix=".jsonl", delete=False,
        ) as stream:
            for record in records:
                stream.write(_json_line(record))
            return stream.name, skipped
