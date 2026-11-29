"""Summarize batch JSONL and write the run log and reader-facing report."""

from collections import Counter
import json
from statistics import mean


def counts(values):
    return dict(sorted(Counter(values).items()))


def condition_stats(rows, embedded):
    selected = [row for row in rows if row["embedded"] is embedded]
    measured = [row for row in selected if row["z_score"] is not None]
    scores = [row["z_score"] for row in measured]
    correct = sum(row["is_watermarked"] is embedded for row in measured)
    return {
        "samples": len(selected), "scored": len(measured), "correct": correct,
        "correct_rate": correct / len(selected) if selected else None,
        "z_mean": mean(scores) if scores else None, "z_min": min(scores) if scores else None,
        "z_max": max(scores) if scores else None,
        "misclassified_ids": [
            row["sample_id"] for row in measured if row["is_watermarked"] is not embedded
        ],
        "mean_generation_seconds": mean(row["seconds"] for row in selected) if selected else None,
    }


def summarize(prompts, rows, state):
    expected = {f"{p['prompt_id']}-{suffix}" for p in prompts for suffix in ("wm", "control")}
    observed = {row["sample_id"] for row in rows}
    if len(rows) != len(observed) or not observed <= expected:
        raise ValueError("Unexpected or duplicate sample IDs in samples.jsonl.")
    verified = [row for row in rows if row["cpu_detection"] is not None]
    groups = Counter(row["prompt_id"] for row in rows)
    by_domain = {}
    for domain in dict.fromkeys(p["domain"] for p in prompts):
        keys = {p["prompt_id"] for p in prompts if p["domain"] == domain}
        selected = [row for row in rows if row["domain"] == domain]
        by_domain[domain] = {
            "planned_prompts": len(keys), "completed_pairs": sum(groups[key] == 2 for key in keys),
            "watermarked": condition_stats(selected, True), "control": condition_stats(selected, False),
        }
    technical = {
        row["sample_id"]: row["cpu_detection"]["technical_issues"] if row["cpu_detection"]
        else [*row["generation_issues"], "pending_cpu_verification"]
        for row in rows if not row["cpu_detection"] or row["cpu_detection"]["technical_issues"]
    }
    return {
        "expected_samples": len(expected), "completed_pairs": sum(amount == 2 for amount in groups.values()),
        "saved_samples": len(rows), "verified_samples": len(verified),
        "missing_sample_ids": sorted(expected - observed),
        "no_detection_score_ids": [row["sample_id"] for row in rows if row["z_score"] is None],
        "watermarked": condition_stats(rows, True), "control": condition_stats(rows, False), "by_domain": by_domain,
        "generated_token_counts": counts(row["generated_token_count"] for row in rows),
        "scored_token_counts": counts(row["scored_tokens"] for row in verified),
        "retokenization_exact": sum(row["retokenization_exact"] for row in verified),
        "retokenization_checked": len(verified),
        "greenlist_positions_verified": sum(row["cpu_detection"]["verified_greenlist_positions"] for row in verified),
        "greenlist_positions_observed": sum(len(row["greenlist_audit"]) for row in rows),
        "technical_issues": technical,
        "technical_issue_details": {
            row["sample_id"]: {
                "generated_tokens": row["generated_token_count"],
                "retokenized_tokens": len(row["text_token_ids"]),
                "scored_tokens": row["scored_tokens"],
                "unexpected_token_ids": row["unexpected_token_ids"],
                "replacement_characters": row["text"].count("\ufffd"),
            }
            for row in rows if row["sample_id"] in technical
        },
        "total_generation_seconds": sum(row["seconds"] for row in rows),
        "recorded_session_wall_seconds": sum(session.get("wall_seconds", 0) for session in state["sessions"]),
        "gpu_peak_allocated_bytes": max((row["peak_allocated_bytes"] for row in rows), default=0),
        "gpu_peak_reserved_bytes": max((row["peak_reserved_bytes"] for row in rows), default=0),
    }


def score_cell(stats):
    if stats["z_mean"] is None:
        return "—"
    return f"{stats['z_mean']:.4f} / {stats['z_min']:.4f} / {stats['z_max']:.4f}"


def fraction(stats):
    if stats["samples"] == 0:
        return "—"
    return f"{stats['correct']}/{stats['samples']}（{stats['correct_rate']:.2%}）"


def ids_text(values):
    return "、".join(values) or "无"


def lengths(distribution):
    return "，".join(f"{length} Token × {quantity} 篇" for length, quantity in distribution.items()) or "无"


def markdown(config, state, stats, output_bytes):
    generation = config["generation_config"]
    gpu, cpu = config["gpu"], config["cpu"]
    preflight = state.get("preflight") or {}
    wm, control = stats["watermarked"], stats["control"]
    checked = stats["retokenization_checked"]
    rate = f"{stats['retokenization_exact'] / checked:.2%}" if checked else "—"
    lines = [
        "# OPT-1.3B MorphMark 跨领域配对生成", "",
        f"已保存 **{stats['completed_pairs']}/{config['planned_prompts']} 组、"
        f"{stats['saved_samples']}/{stats['expected_samples']} 篇**，"
        f"其中 {stats['verified_samples']} 篇经过独立 CPU 校验。", "",
        "## 运行配置", "",
        f"- 模型 `{config['model']}`，revision `{config['model_revision']}`。"
        f"分词器 `{config['tokenizer']['class']}`，使用同一 revision，"
        f"Transformers {gpu['transformers']}，Tokenizers {config['tokenizer']['tokenizers_version']}。",
        f"- {config['watermark_algorithm']}，MarkLLM `{config['markllm_commit']}`。"
        "沿用 pilot 参数，评分规则 `z > 2.0`。每组水印和对照共用 Prompt 与 seed。",
        f"- {gpu['name']}，驱动 {gpu['driver']}，GPU PyTorch {gpu['torch']}，"
        f"CUDA runtime {gpu['cuda_runtime']}，独立 CPU PyTorch {cpu['torch']}。",
        f"- FP16，batch size {generation['batch_size']}，`do_sample=true`，"
        f"`temperature={generation['temperature']}`，`top_p={generation['top_p']}`，"
        f"`top_k={generation['top_k']}`，`min_new_tokens={generation['min_new_tokens']}`，"
        f"`max_new_tokens={generation['max_new_tokens']}`。",
        "- Prompt 分词含 BOS。续写解码时关闭空格清理。CPU 检测只读取续写，分词时关闭特殊 Token 添加。",
        "", "## 检测结果", "",
        "| 范围 | 完整配对 | 水印篇数 | 无水印篇数 | 水印检出 | 无水印未检出 | 水印 z 均值 / 最小 / 最大 | 无水印 z 均值 / 最小 / 最大 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| 全部 | {stats['completed_pairs']} | {wm['samples']} | {control['samples']} | "
        f"{fraction(wm)} | {fraction(control)} | {score_cell(wm)} | {score_cell(control)} |",
    ]
    for domain, group in stats["by_domain"].items():
        marked, plain = group["watermarked"], group["control"]
        lines.append(f"| {domain} | {group['completed_pairs']} | {marked['samples']} | {plain['samples']} | "
                     f"{fraction(marked)} | {fraction(plain)} | {score_cell(marked)} | {score_cell(plain)} |")
    lines.extend([
        "", f"- 水印漏检（有分数） {ids_text(wm['misclassified_ids'])}。",
        f"- 无水印误报（有分数） {ids_text(control['misclassified_ids'])}。",
        f"- 缺失 {len(stats['missing_sample_ids'])} 篇，ID {ids_text(stats['missing_sample_ids'])}。",
        f"- 未得到检测分数 {len(stats['no_detection_score_ids'])} 篇，"
        f"ID {ids_text(stats['no_detection_score_ids'])}。",
        "", "## Token 与一致性", "",
        f"- 实际生成长度为 {lengths(stats['generated_token_counts'])}。",
        f"- CPU 评分长度为 {lengths(stats['scored_token_counts'])}。",
        f"- 精确重新分词 {stats['retokenization_exact']}/{checked} 篇（{rate}）。"
        "两套环境对同一续写正文计算出的 Token ID 逐篇一致，经比较后单独记录是否等于原始生成 ID。",
        f"- 首三条 Prompt 的生成前绿表核验 "
        f"{preflight.get('cpu_matches', 0)}/{preflight.get('positions', 0)} 位置匹配。"
        f"原生 CUDA 排列与 CPU 在这批上下文中有 {preflight.get('native_cuda_differs', 0)} 处不同。",
        f"- 独立 CPU 对应复算了水印生成时的 "
        f"{stats['greenlist_positions_verified']}/{stats['greenlist_positions_observed']} 个绿表位置。",
    ])
    for reason, label in (
        ("early_eos", "提前 EOS"), ("unexpected_suppressed_token", "异常 Token"),
        ("unicode_replacement_character", "Unicode 替代字符"),
        ("retokenization_differs_from_raw_ids", "重新分词偏差"),
    ):
        affected = [sample_id for sample_id, issues in stats["technical_issues"].items() if reason in issues]
        lines.append(f"- {label} {len(affected)} 篇，ID {ids_text(affected)}。")
    if stats["technical_issues"]:
        lines.extend(["", "### 技术异常处理", "",
                      "保留原始生成 ID 与逐篇结果，按解码后的正文评分，记录实际长度及偏差。"])
        for sample_id, issues in stats["technical_issues"].items():
            detail = stats["technical_issue_details"][sample_id]
            lines.append(f"- `{sample_id}`  {', '.join(issues)}。"
                         f"原始 {detail['generated_tokens']} Token，"
                         f"重新分词 {detail['retokenized_tokens']} Token，"
                         f"CPU 评分 {detail['scored_tokens']} Token，"
                         f"Unicode 替代字符 {detail['replacement_characters']} 个。")
    lines.extend(["", "## 运行开销", "",
                  f"- 累计生成 {stats['total_generation_seconds']:.2f} 秒。"
                  f"已结束运行段在绿表预检、模型加载、推理、保存和 CPU 核验上"
                  f"共耗时 {stats['recorded_session_wall_seconds']:.2f} 秒。"])
    if wm["samples"] and control["samples"]:
        lines.append(f"- 水印篇均 {wm['mean_generation_seconds']:.2f} 秒，"
                     f"无水印篇均 {control['mean_generation_seconds']:.2f} 秒。")
    lines.extend([
        f"- 推理时 PyTorch 峰值已分配 {stats['gpu_peak_allocated_bytes'] / 2**20:.2f} MiB，"
        f"峰值保留 {stats['gpu_peak_reserved_bytes'] / 2**20:.2f} MiB。",
        f"- 输出目录新增文件共 {output_bytes:,} 字节（{output_bytes / 2**20:.2f} MiB）。",
        "", "## 实验输入", "",
        "- [samples.jsonl](samples.jsonl) 保存配对正文、真实嵌入状态、检测结果、原始 Token ID 及绿表审计。",
        "- [run.json](run.json) 保存运行配置、逐篇记录索引和统计，可用 `sample_id` 回查原样本。",
        "",
    ])
    return "\n".join(lines)


def write_report(output, prompts, config, state):
    from scripts.opt13b_batch import atomic_text, read_lines

    rows = read_lines(output / "samples.jsonl")
    statistics = summarize(prompts, rows, state)
    run = {
        "configuration": config, **state, "prompts": prompts, "summary": statistics,
        "results": [{key: row[key] for key in (
            "sample_id", "prompt_id", "domain", "embedded", "seed", "seconds", "generated_at_utc",
            "verified_at_utc", "generated_token_count", "peak_allocated_bytes", "peak_reserved_bytes",
            "unexpected_token_ids", "cpu_detection",
        )} for row in rows],
    }
    base_bytes = sum(
        path.stat().st_size for path in output.iterdir()
        if path.is_file() and path.name not in {"REPORT.md", "run.json"}
    )
    total = base_bytes
    while True:
        statistics["output_bytes"] = total
        run_text = json.dumps(run, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        report_text = markdown(config, state, statistics, total)
        next_total = base_bytes + len(run_text.encode("utf-8")) + len(report_text.encode("utf-8"))
        if next_total == total:
            break
        total = next_total
    atomic_text(output / "run.json", run_text)
    atomic_text(output / "REPORT.md", report_text)
    print(f"Saved {statistics['completed_pairs']} pairs ({len(rows)} samples). "
          f"See {output / 'REPORT.md'}", flush=True)
