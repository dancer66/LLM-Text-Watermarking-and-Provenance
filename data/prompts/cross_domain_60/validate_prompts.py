"""Validate the curated prompt package using the pilot's offline OPT tokenizer."""

import argparse
from collections import Counter
import csv
from difflib import SequenceMatcher
from itertools import combinations, product
import json
import os
from pathlib import Path
import re
from statistics import mean
import sys
import unicodedata


PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parents[2]
PILOT = ROOT / "data" / "samples" / "opt13b_pilot"
FIELDS = (
    "prompt_id", "domain", "subtopic", "style", "prompt", "prompt_token_count", "source", "seed",
)
DOMAINS = {
    "science_technology": "ST",
    "nature_environment": "NE",
    "society_economy": "SE",
    "history_culture": "HC",
    "daily_life": "DL",
    "story_narrative": "SN",
}
SEEDS = {
    f"{prefix}{index:02d}": 2026112505 + domain_index * 10 + index
    for domain_index, prefix in enumerate(DOMAINS.values())
    for index in range(1, 11)
}
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
COMMON_WORDS = {
    "a", "an", "and", "as", "at", "but", "by", "can", "for", "from", "had", "has",
    "in", "is", "it", "of", "on", "some", "that", "the", "their", "through", "to",
    "was", "were", "when", "which", "while", "with",
}
INSTRUCTION = re.compile(
    r"^(?:please\b|(?:write|generate|compose|summarize|continue) (?:a|an|the|this|in|here)\b)",
    re.IGNORECASE,
)


def read_jsonl(path):
    rows = []
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}:{number}: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}:{number}: expected a JSON object")
            rows.append(row)
    return rows


def words(text):
    normalized = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return tuple(WORD.findall(normalized))


def looks_like_english_prose(text, tokens):
    return (
        text == text.strip()
        and not any(not char.isprintable() for char in text)
        and bool(re.match(r"^[\"'“‘]?[A-Z]", text))
        and bool(re.search(r"[.!?][\"'”’]?$", text))
        and all(not char.isalpha() or "LATIN" in unicodedata.name(char, "") for char in text)
        and not re.search(r"[{}\[\]|<>_\x60\\]|\d{3,}", text)
        and not INSTRUCTION.match(text)
        and len(tokens) >= 12
        and len(COMMON_WORDS.intersection(tokens)) >= 3
    )


def repeated(values):
    return [value for value, count in Counter(values).items() if count > 1]


def load_tokenizer():
    from transformers import AutoTokenizer, __version__

    manifest = json.loads((PILOT / "run.json").read_text(encoding="utf-8"))
    if __version__ != manifest["transformers_version"]:
        raise ValueError(f"Use the pilot's Transformers {manifest['transformers_version']} environment.")
    if manifest["model"] != "facebook/opt-1.3b":
        raise ValueError("Unexpected model in the pilot manifest.")
    snapshot = (ROOT / "_model_cache" / "hub" / "models--facebook--opt-1.3b"
                / "snapshots" / manifest["revision"])
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, use_fast=True)
    if not tokenizer.is_fast or tokenizer.bos_token_id is None:
        raise ValueError("Expected the pilot's fast OPT tokenizer with a BOS token.")
    return tokenizer, manifest["revision"], __version__


def validate_rows(rows, tokenizer, pilot, refresh):
    errors = []
    if len(rows) != 60:
        errors.append(f"Expected 60 prompts, received {len(rows)}.")
    if Counter(row.get("domain") for row in rows) != Counter(dict.fromkeys(DOMAINS, 10)):
        errors.append("Expected exactly 10 prompts in each of the six domains.")
    required_strings = set(FIELDS) - {"prompt_token_count", "seed"}
    normalized = {}
    seeds = []
    pilot_words = {words(prompt) for prompt in pilot}
    pilot_seeds = {seed for _, seed in pilot.values()}

    for line, row in enumerate(rows, start=1):
        if set(row) != set(FIELDS) or any(
            not isinstance(row[key], str) or not row[key].strip() for key in required_strings
        ):
            errors.append(f"Line {line}: expected eight populated fields with the required types.")
            continue
        item = row["prompt_id"]
        text = row["prompt"]
        if item in normalized:
            errors.append(f"Duplicate prompt ID: {item}.")
        prefix = DOMAINS.get(row["domain"])
        if item not in SEEDS or item[:2] != prefix:
            errors.append(f"{item}: ID does not match its domain and index.")
        seed = row["seed"]
        if type(seed) is not int or seed != SEEDS.get(item) or seed in pilot_seeds:
            errors.append(f"{item}: invalid seed, unstable seed assignment or pilot seed collision.")
        else:
            seeds.append(seed)
        if row["source"] != "custom_curated":
            errors.append(f"{item}: source must be custom_curated.")

        tokens = words(text)
        normalized[item] = tokens
        if not looks_like_english_prose(text, tokens):
            errors.append(f"{item}: review the English prose, punctuation or prompt framing.")
        if tokens in pilot_words:
            errors.append(f"{item}: duplicates a pilot prompt after normalization.")
        ids = tokenizer.encode(text, add_special_tokens=True)
        if not ids or ids[0] != tokenizer.bos_token_id:
            errors.append(f"{item}: tokenization does not start with the expected BOS.")
        count = len(ids)
        if not 25 <= count <= 35:
            errors.append(f"{item}: {count} OPT tokens outside 25–35.")
        if refresh:
            row["prompt_token_count"] = count
        elif type(row["prompt_token_count"]) is not int or row["prompt_token_count"] != count:
            errors.append(f"{item}: stored count differs from {count} OPT tokens.")

    if set(normalized) != set(SEEDS):
        errors.append("The set of prompt IDs differs from the 60 specified IDs.")
    if repeated(seeds):
        errors.append(f"Duplicate seeds: {repeated(seeds)}.")
    by_text = {}
    for item, text in normalized.items():
        if text in by_text:
            errors.append(f"Duplicate normalized prompts: {by_text[text]} and {item}.")
        by_text[text] = item
    for domain in DOMAINS:
        topics = [row.get("subtopic", "").casefold() for row in rows
                  if row.get("domain") == domain and isinstance(row.get("subtopic"), str)]
        if repeated(topics):
            errors.append(f"{domain}: repeated subtopic labels.")
    return errors, normalized


def check_similarity(pairs):
    flagged = []
    max_sequence = 0.0
    max_bigram = 0.0
    pair_count = 0
    for (left_id, left), (right_id, right) in pairs:
        pair_count += 1
        sequence = SequenceMatcher(None, left, right, autojunk=False).ratio()
        a, b = set(zip(left, left[1:])), set(zip(right, right[1:]))
        bigram = len(a & b) / len(a | b) if a or b else 0.0
        max_sequence = max(max_sequence, sequence)
        max_bigram = max(max_bigram, bigram)
        if sequence >= 0.65 or bigram >= 0.30:
            flagged.append((left_id, right_id, sequence, bigram))
    return pair_count, max_sequence, max_bigram, flagged


def export_rows(rows):
    jsonl_temp = PACKAGE / "prompts.jsonl.tmp"
    csv_temp = PACKAGE / "prompts.csv.tmp"
    with jsonl_temp.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps({key: row[key] for key in FIELDS}, ensure_ascii=False) + "\n")
    # BOM helps desktop Excel detect UTF-8. CSV quoting preserves commas and apostrophes.
    with csv_temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    jsonl_temp.replace(PACKAGE / "prompts.jsonl")
    csv_temp.replace(PACKAGE / "prompts.csv")


def validate_csv(rows):
    with (PACKAGE / "prompts.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("CSV fields or their order differ from the expected schema.")
        expected = [{key: str(row[key]) for key in FIELDS} for row in rows]
        if list(reader) != expected:
            raise ValueError("CSV values or row order differ from JSONL.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true",
                        help="Recount JSONL tokens and re-export CSV after validating the edits.")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    tokenizer, revision, version = load_tokenizer()
    rows = read_jsonl(PACKAGE / "prompts.jsonl")
    pilot = {}
    for row in read_jsonl(PILOT / "samples.jsonl"):
        pilot[row["prompt"]] = (f"pilot-{row['pair']:02d}", row["seed"])
    if len(pilot) != 5:
        raise ValueError(f"Expected five unique pilot prompts, found {len(pilot)}.")

    errors, normalized = validate_rows(rows, tokenizer, pilot, args.refresh)
    if errors:
        raise ValueError("\n".join(errors))

    checks = {
        "curated vs curated": check_similarity(combinations(normalized.items(), 2)),
        "curated vs pilot": check_similarity(product(
            normalized.items(), [(item, words(prompt)) for prompt, (item, _) in pilot.items()],
        )),
    }
    for name, (n, seq, bigram, flagged) in checks.items():
        print(f"{name}: {n} pairs, max sequence {seq:.3f}, max bigram Jaccard {bigram:.3f}, "
              f"{len(flagged)} flagged")
        for left, right, score, overlap in flagged:
            print(f"  REVIEW {left} / {right}: sequence {score:.3f}, bigram Jaccard {overlap:.3f}")
    if args.refresh:
        export_rows(rows)
    validate_csv(rows)

    counts = [row["prompt_token_count"] for row in rows]
    print(f"PASS: {len(rows)} prompts, {len(set(row['seed'] for row in rows))} distinct seeds, "
          "zero exact/normalized duplicates, JSONL and CSV identical.")
    print(f"OPT tokens including BOS: min {min(counts)}, max {max(counts)}, mean {mean(counts):.2f}.")
    for domain in DOMAINS:
        domain_counts = [row["prompt_token_count"] for row in rows if row["domain"] == domain]
        print(f"  {domain}: {len(domain_counts)} prompts, {min(domain_counts)}–{max(domain_counts)} tokens")
    print(f"Tokenizer: {type(tokenizer).__name__}, Transformers {version}, OPT revision {revision}.")
    print("English format checks are heuristic. Review prose and similarity flags when editing.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
