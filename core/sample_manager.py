"""Read and index the paired formal OPT-1.3B dataset."""

import hashlib
import json
from math import isfinite
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FORMAL_SAMPLES = ROOT / "data/samples/opt13b_cross_domain_60/samples.jsonl"
DOMAINS = {
    "science_technology": "科学技术",
    "nature_environment": "自然环境",
    "society_economy": "社会经济",
    "history_culture": "历史文化",
    "daily_life": "日常生活",
    "story_narrative": "故事叙事",
}


class SampleManager:
    def __init__(self, path=FORMAL_SAMPLES):
        data = Path(path).read_bytes()
        self.digest = hashlib.sha256(data).hexdigest()
        self.by_id = {}
        self.pairs = {}
        for line in data.decode("utf-8-sig").split("\n"):
            if not line:
                continue
            sample = json.loads(line)
            sample_id, prompt_id = sample["sample_id"], sample["prompt_id"]
            embedded = sample["embedded"]
            if (type(embedded) is not bool or sample_id in self.by_id or
                    sample["domain"] not in DOMAINS or not sample["text"].strip() or
                    type(sample["is_watermarked"]) is not bool or not isfinite(sample["z_score"])):
                raise ValueError(f"正式样本记录无效 {sample_id}")
            pair = self.pairs.setdefault(prompt_id, {})
            if embedded in pair:
                raise ValueError(f"正式样本来源重复 {prompt_id}")
            pair[embedded] = sample
            self.by_id[sample_id] = sample
        if len(self.pairs) != 60 or len(self.by_id) != 120:
            raise ValueError("正式样本应包含 60 组、120 篇。")
        for pair in self.pairs.values():
            if set(pair) != {True, False} or any(
                pair[True][field] != pair[False][field]
                for field in ("prompt", "domain", "seed")
            ):
                raise ValueError("正式样本配对不完整或元数据不一致。")
        if any(len(self.prompt_ids(domain)) != 10 for domain in DOMAINS):
            raise ValueError("正式样本应为六个领域各 10 组。")

    def prompt_ids(self, domain=None):
        return [key for key, pair in self.pairs.items() if not domain or pair[True]["domain"] == domain]

    def get(self, prompt_id, embedded):
        return self.pairs[prompt_id][embedded]
