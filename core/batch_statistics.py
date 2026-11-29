"""Aggregate, filter and export the formal batch without touching manual records."""

from collections import Counter
import csv
import json
from statistics import mean

from core.batch_evaluator import BATCH_DIR, METHODS, parameter_label
from core.sample_manager import DOMAINS
from core.text_attacks import MIN_TRUNCATION_SCORED_TOKENS


def load_batch(directory=BATCH_DIR):
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    rows, seen = [], set()
    with (directory / "results.jsonl").open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            key = row["trial_id"]
            if key in seen or row["run_id"] != config["run_id"] or not row["embedded"]:
                raise ValueError(f"重复或不兼容的正式记录 {key}")
            seen.add(key)
            rows.append(row)
    if len(rows) > config["expected_trials"]:
        raise ValueError("正式结果超过预期记录数。")
    return config, rows


def average(values):
    available = [value for value in values if value is not None]
    return mean(available) if available else None


def summarize(rows):
    eligible = [row for row in rows if row["eligible"]]
    scored = [row for row in rows if row["after"] is not None]
    successes = sum(row["success"] is True for row in eligible)
    exclusions = Counter(row["exclusion_reason"] for row in rows if not row["eligible"])
    anomalies = sum(bool(row["technical_error"]) or row["exclusion_reason"] in {
        "score_error", "attack_error", "baseline_not_detected", "threshold_mismatch",
    } for row in rows)
    short = sum(row["after_scored_tokens"] is not None and
                row["after_scored_tokens"] < MIN_TRUNCATION_SCORED_TOKENS for row in rows)
    return {
        "trials": len(rows), "samples": len({row["sample_id"] for row in rows}),
        "eligible": len(eligible), "eligible_samples": len({row["sample_id"] for row in eligible}),
        "successes": successes, "asr": successes / len(eligible) if eligible else None,
        "detected_rate": (len(eligible) - successes) / len(eligible) if eligible else None,
        "scored": len(scored), "mean_before_z": average(row["before"]["z_score"] for row in scored),
        "mean_after_z": average(row["after"]["z_score"] for row in scored),
        "mean_delta_z": average(row["delta_z"] for row in scored),
        "mean_actual_ratio": average(row["actual_ratio"] for row in rows),
        "mean_before_total_tokens": average(row["before"]["total_tokens"] for row in rows),
        "mean_after_total_tokens": average(row["after_total_tokens"] for row in rows),
        "mean_before_scored_tokens": average(row["before_scored_tokens"] for row in rows),
        "mean_after_scored_tokens": average(row["after_scored_tokens"] for row in rows),
        "short_count": short, "short_rate": short / len(rows) if rows else None,
        "no_change_count": sum(row["attack_text"] is not None and not row["changed"] for row in rows),
        "excluded": len(rows) - len(eligible), "excluded_rate": (len(rows) - len(eligible)) / len(rows) if rows else None,
        "anomaly_count": anomalies, "exclusions": dict(exclusions),
        "mean_detection_seconds": average(row["detection_seconds"] for row in rows),
        "total_evaluation_seconds": sum(row["elapsed_seconds"] for row in rows),
    }


def group_metrics(rows):
    groups = []
    for method, ratios in METHODS.items():
        for level, ratio in enumerate(ratios, 1):
            selected = [row for row in rows if row["method"] == method and row["level"] == level]
            if selected:
                groups.append({
                    "method": method, "level": level, "parameter": parameter_label(method, ratio),
                    **summarize(selected),
                })
    return groups


def filter_rows(rows, method="all", level="all", domain="all", status="all"):
    return [
        row for row in rows if
        (method == "all" or row["method"] == method) and
        (level == "all" or row["level"] == int(level)) and
        (domain == "all" or row["domain"] == domain) and
        (status == "all" or row["eligible"] == (status == "eligible"))
    ]


def fmt(value, spec=".3f"):
    return "—" if value is None else format(value, spec)


RESULT_COLUMNS = (
    "run_id", "trial_id", "sample_id", "prompt_id", "domain", "embedded", "source_status", "method",
    "level", "target_ratio", "actual_ratio", "ratio_basis", "seed", "threshold", "before_z", "after_z",
    "delta_z", "before_detected", "after_detected", "before_total_tokens", "before_scored_tokens", "after_scored_tokens",
    "after_total_tokens", "changed", "eligible", "exclusion_reason", "success", "technical_error",
    "attack_seconds", "detection_seconds", "elapsed_seconds", "b_sample_id", "b_embedded", "original_sha256",
    "original_retokenization_exact", "attack_text",
)


def csv_cell(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def write_csv(path, rows, columns):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({key: csv_cell(row.get(key)) for key in columns} for row in rows)


def export_rows(directory, rows, config, images):
    directory.mkdir(parents=True, exist_ok=True)
    flattened = [
        {**row, "before_z": row["before"]["z_score"], "before_detected": row["before"]["is_watermarked"],
         "before_total_tokens": row["before"]["total_tokens"],
         "after_z": row["after"]["z_score"] if row["after"] else None,
         "after_detected": row["after"]["is_watermarked"] if row["after"] else None}
        for row in rows
    ]
    groups = group_metrics(rows)
    write_csv(directory / "results.csv", flattened, RESULT_COLUMNS)
    summary = {
        "run_id": config["run_id"], "minimum_scored_tokens": config["minimum_scored_tokens"],
        "overall": summarize(rows), "by_strength": groups,
    }
    (directory / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_csv(directory / "summary.csv", groups, ("method", "level", "parameter", *summary["overall"]))
    names = ("01_asr.png", "02_mean_z.png", "03_domains.png", "04_z_distribution.png")
    for image, name in zip(images, names):
        image.save(directory / name, dpi=(200, 200))
    return [str(directory / name) for name in ("results.csv", "summary.csv", "summary.json", *names)]


def write_outputs(directory):
    from core.batch_charts import render_charts

    config, rows = load_batch(directory)
    if len(rows) != config["expected_trials"]:
        raise ValueError("Formal run is incomplete.")
    runtime = json.loads((directory / "runtime.json").read_text(encoding="utf-8"))
    metrics = summarize(rows)
    strength = group_metrics(rows)
    by_method = {method: summarize([row for row in rows if row["method"] == method]) for method in METHODS}
    by_domain = {
        domain: {
            method: summarize([row for row in rows if row["domain"] == domain and row["method"] == method])
            for method in METHODS
        }
        for domain in DOMAINS
    }
    wall = sum(item.get("wall_seconds", 0) for item in runtime["sessions"] if item.get("records_at_end", 0) >
               item.get("records_at_start", 0))
    summary = {
        "run_id": config["run_id"], "threshold": config["threshold"],
        "minimum_scored_tokens": config["minimum_scored_tokens"], "overall": metrics,
        "by_strength": strength, "by_method": by_method, "by_domain_method": by_domain,
        "wall_seconds": wall, "preflight": runtime["preflight"], "baseline_count": len(runtime["baselines"]),
        "baseline_detection_seconds": sum(row["detection_seconds"] for row in runtime["baselines"].values()),
    }
    export_rows(directory / "exports", rows, config, render_charts(rows))
    (directory / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# MorphMark 跨领域正式评测", "",
        f"共 {metrics['trials']} 次试验，覆盖 {metrics['samples']} 篇真实有水印续写。"
        f"有效 {metrics['eligible']} 次，攻击成功 {metrics['successes']} 次，"
        f"ASR {fmt(metrics['asr'], '.2%')}，攻击后仍检出 {fmt(metrics['detected_rate'], '.2%')}。",
        "",
        "原文须真实嵌入、复检达 @z > 2.0@，且攻击产生实际修改并完成至少 50 个评分 Token 的检测，才计入 ASR。"
        "50 是项目评测规则。有效试验中 @z ≤ 2.0@ 记为成功。z 均值和 Δz 使用全部已获成对分数的记录。"
        "裁切比例是原文 Token 保留比例，混合比例是结果中 B 的 Token 占比。"
        "截断固定保留前部，混合按 A → B 拼接，B 使用同 Prompt 的真实无水印对照。",
        "",
        f"排除 {metrics['excluded']} 次（{fmt(metrics['excluded_rate'], '.2%')}），"
        f"其中少于 50 个评分 Token {metrics['short_count']} 次（{fmt(metrics['short_rate'], '.2%')}）。"
        f"文本未改变 {metrics['no_change_count']} 次，异常 {metrics['anomaly_count']} 次。",
        "",
        "正式原文中重新分词曾有偏差的 DL07-wm 按归档正文复检，并保留其全部 21 次试验。"
        "SE10-control、SN04-control 在原始检测中曾被误报，配对混合仍按生成记录认定其来源为无水印。",
        "", "## 三档结果", "",
        "| 方法 | 档位 | 成功/有效 | ASR | 平均 z（前 / 后） | 平均 Δz | 平均实际比例 | 评分 Token（前 / 后） | 排除 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for entry in strength:
        lines.append(f"| {entry['method']} | {entry['parameter']} | {entry['successes']}/{entry['eligible']} | "
                     f"{fmt(entry['asr'], '.2%')} | {fmt(entry['mean_before_z'])} / {fmt(entry['mean_after_z'])} | "
                     f"{fmt(entry['mean_delta_z'], '+.3f')} | {fmt(entry['mean_actual_ratio'], '.2%')} | "
                     f"{fmt(entry['mean_before_scored_tokens'], '.1f')} / {fmt(entry['mean_after_scored_tokens'], '.1f')} | "
                     f"{entry['excluded']}/{entry['trials']} |")
    lines.extend(["", "## 运行与复现", "",
                  f"- 固定实验种子 @{config['experiment_seed']}@。试验 seed 取实验种子、样本 ID、方法和档位"
                  "序列化后 SHA-256 的前 32 位。预检从四个领域各取一篇，共 84 次，另重复第一篇的 21 次核对。",
                  f"- 平均单次 CPU 攻击后检测 {metrics['mean_detection_seconds']:.4f} 秒，"
                  f"1260 次的攻击与检测累计 {metrics['total_evaluation_seconds']:.2f} 秒，"
                  f"完成这些记录的运行段合计 {wall:.2f} 秒。",
                  "- [逐次试验](results.jsonl) 保存攻击正文和修改日志。原文可按样本 ID 回查正式样本 JSONL。",
                  "- [汇总 JSON](summary.json) 保存分方法、强度与领域数据。CSV、可投影 PNG 位于 @exports/@。",
                  ""])
    (directory / "REPORT.md").write_text("\n".join(lines).replace("@", chr(96)), encoding="utf-8")
