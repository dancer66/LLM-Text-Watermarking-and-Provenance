from html import escape
from pathlib import Path
from uuid import uuid4

import gradio as gr

from core.detector import MorphMarkDetector
from core.sample_manager import DOMAINS, SampleManager
from core.batch_ui import build_batch_area
from core.token_view import render_token_html
from core.attacks import apply_character_attack
from core.word_attacks import WORD_METHODS, WordNetUnavailable, apply_word_attack
from core.text_attacks import (
    A_FIRST, B_FIRST, CONCAT, INSERT, KEEP_BACK, KEEP_FRONT, MIX, TRUNCATE,
    TRUNCATION_SHORT, mix_text, truncate_text,
)
from core.experiment_stats import (
    CONFIRMED, CONTROL, DEBUG, SOURCE_STATUSES, UNKNOWN, ExperimentStore, build_record,
    eligible_for_asr, group_by_method, summarize,
)
from core.principle_demo import (
    SCENARIOS,
    render_principle,
    move_step,
)
from core.compare_view import (
    render_text_diff,
    render_score_comparison
)

# Initialize once. No language model is loaded.
detector = MorphMarkDetector()
store = ExperimentStore(Path(__file__).resolve().parent / "data" / "experiments" / "records.jsonl")


try:
    catalog = SampleManager()
    catalog_status = ""
except (OSError, ValueError, KeyError, TypeError) as exc:
    catalog = None
    catalog_status = f"无法读取正式样本。{exc}"


def resolve_source(original, sample_id, source, provenance, active_id):
    row = catalog.by_id.get(active_id or (sample_id or "").strip()) if catalog else None
    if row is None:
        return sample_id, source, provenance
    if original != row["text"]:
        return "", UNKNOWN, ""
    return row["sample_id"], CONFIRMED if row["embedded"] else CONTROL, f"正式生成记录 {row['sample_id']}"


def filter_prompts(domain):
    choices = catalog.prompt_ids(None if domain == "all" else domain) if catalog else []
    return gr.update(choices=choices, value=choices[0] if choices else None)


def scrollable_text(text, label):
    if not text:
        return ""
    return (
        f'<pre class="lab-readonly-text" tabindex="0" role="region" '
        f'aria-label="{escape(label)}">{escape(text)}</pre>'
    )


def prompt_preview(prompt_id):
    if not catalog or prompt_id not in catalog.pairs:
        return ""
    return scrollable_text(catalog.get(prompt_id, True)["prompt"], "所选 Prompt")


def sample_info(row, edited=False):
    if not row:
        return catalog_status
    partner = catalog.get(row["prompt_id"], not row["embedded"])
    kind = "生成时嵌入 MorphMark" if row["embedded"] else "生成时未嵌入水印"
    warning = ""
    if not row["retokenization_exact"]:
        warning = "该续写重新分词后的 ID 与生成 ID 存在偏差，归档分数来自解码后的正文。"
    if edited:
        warning += " 当前左侧文本已修改，来源记为未知。"
    return (
        f"**{row['sample_id']}** · {DOMAINS[row['domain']]} · {kind} · "
        f"归档 z **{row['z_score']:.4f}** · 生成 **{row['generated_token_count']} Token** · "
        f"评分 **{row['scored_tokens']} Token**。配对样本 {partner['sample_id']} 的归档 z 为 "
        f"{partner['z_score']:.4f}。{warning}"
    )


def sample_values(row):
    original = row["text"] if row else ""
    sample_id, kind, reference = resolve_source(original, "", DEBUG, "", row["sample_id"] if row else None)
    partner = catalog.get(row["prompt_id"], False) if row and row["embedded"] else None
    return (
        original, "",
        gr.update(value=sample_id, interactive=not row),
        gr.update(value=kind, interactive=not row),
        gr.update(value=reference, interactive=not row),
        partner["text"] if partner else "", f"{partner['sample_id']}，生成时未嵌入水印" if partner else "",
        row["sample_id"] if row else None, sample_info(row),
        *clear_results_and_attack(),
    )


def load_sample(prompt_id, kind):
    if not catalog or prompt_id not in catalog.pairs:
        raise gr.Error(catalog_status or "请先选择正式 Prompt。")
    return sample_values(catalog.get(prompt_id, kind == "wm"))


def restore_sample(active_id):
    if not catalog or active_id not in catalog.by_id:
        raise gr.Error("请先加载正式样本。")
    return sample_values(catalog.by_id[active_id])


def manual_input():
    return sample_values(None)


def original_edited(original, active_id):
    if not catalog or active_id not in catalog.by_id:
        return (*clear_results_and_attack(), gr.skip(), gr.skip(), gr.skip(), gr.skip())
    row = catalog.by_id[active_id]
    source = resolve_source(original, "", UNKNOWN, "", active_id)
    return (*clear_results_and_attack(), *source, sample_info(row, original != row["text"]))


def inspect_text(text):
    """Detect a watermark and produce token visualization."""

    if not text or not text.strip():
        return "尚未输入文本。", "", None

    try:
        # Official MorphMark detection.
        result = detector.detect(text)

        # Official MarkLLM token visualization data.
        vis_data = detector.watermark.get_data_for_visualization(
            text
        )

        flags = vis_data.highlight_values

        # Map each token back to its position in the original text.
        encoding = detector.tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True
        )

        offsets = encoding["offset_mapping"]

        green_count = sum(flag == 1 for flag in flags)
        red_count = sum(flag == 0 for flag in flags)
        scored_count = green_count + red_count

        green_ratio = (
            green_count / scored_count
            if scored_count > 0 else 0.0
        )

        status = (
            "检出MorphMark水印"
            if result["is_watermarked"]
            else "未检出MorphMark水印"
        )

        summary = (
            f"检测结果：{status}\n"
            f"z-score：{result['z_score']:.4f}\n"
            f"检测阈值：{result['threshold']:.4f}\n"
            f"Token总数：{result['total_tokens']}\n"
            f"参与评分：{scored_count}\n"
            f"绿表Token：{green_count}\n"
            f"红表Token：{red_count}\n"
            f"绿表比例：{green_ratio:.2%}"
        )

        colored_html = render_token_html(text, offsets, flags)

        return summary, colored_html, result

    except Exception as exc:
        return (
            f"检测失败：{type(exc).__name__}: {exc}",
            "",
            None
        )



def render_detection_card(summary, result):
    if result is None:
        return f'<p class="lab-result-empty">{escape(summary)}</p>'
    state, score, threshold, *metrics = summary.splitlines()
    status = state.split("：", 1)[1]
    tone = "detected" if result["is_watermarked"] else "not-detected"
    values = []
    for metric in metrics:
        label, value = metric.split("：", 1)
        values.append(f'<div><dt>{escape(label)}</dt><dd>{escape(value)}</dd></div>')
    return (
        '<section class="lab-result" aria-label="水印检测结果">'
        '<div class="lab-result-head"><div><span>z-score</span>'
        f'<strong>{escape(score.split("：", 1)[1])}</strong></div>'
        f'<span class="lab-status lab-status-{tone}">{escape(status)}</span></div>'
        f'<dl class="lab-result-metrics">{"".join(values)}</dl>'
        f'<small>{escape(threshold)}</small></section>'
    )


def _text_settings(method, controls):
    if method == TRUNCATE:
        return controls[:2]
    if method == MIX:
        return controls[2:]
    return ()


def _matching_attack(applied, original, attacked):
    if applied and (applied["original"], applied["edited"]) == (original, attacked):
        return applied
    return None


def check_both(original, attacked, method, rate, seed, sample_id, source, provenance,
               applied, previous, active_id, *text_controls):
    """检测左右文本，并自动分析攻击效果。"""

    # 左侧：原始文本
    original_info, original_html, original_data = (
        inspect_text(original)
    )

    # 右侧：攻击后文本
    attacked_info, attacked_html, attacked_data = (
        inspect_text(attacked)
    )

    # 比较两段文本的字符差异
    (
        original_diff,
        attacked_diff,
        diff_details,
        diff_statistics
    ) = render_text_diff(original, attacked)

    actual_attack = _matching_attack(applied, original, attacked)
    short_truncation = (
        actual_attack and actual_attack["method"] == TRUNCATE
        and actual_attack["text_attack_details"]["short_sample"]
    )
    sample_id, source, provenance = resolve_source(original, sample_id, source, provenance, active_id)
    # 根据真实检测数据分析攻击效果
    comparison_html = render_score_comparison(
        original,
        attacked,
        original_data,
        attacked_data,
        diff_statistics,
        source_confirmed=source == CONFIRMED and bool((provenance or "").strip()),
        caution=TRUNCATION_SHORT if short_truncation else "",
    )

    display = (
        render_detection_card(original_info, original_data),
        original_html,
        render_detection_card(attacked_info, attacked_data),
        attacked_html,
        comparison_html,
        original_diff,
        attacked_diff,
        diff_details
    )

    if actual_attack and "text_settings" in actual_attack:
        if actual_attack["text_settings"] != _text_settings(actual_attack["method"], text_controls):
            return (*display, None, "文本级攻击参数已变更。请重新施加攻击并检测后保存。")

    controls = (original, attacked, method, rate, seed, sample_id, source, provenance, active_id, *text_controls)
    try:
        record = build_record(
            original, attacked, original_data, attacked_data, sample_id, source, provenance,
            actual_attack,
        )
    except ValueError as exc:
        return (*display, None, str(exc))

    snapshot_key = (controls, actual_attack["id"] if actual_attack else None)
    if previous and previous["key"] == snapshot_key:
        record["record_id"] = previous["record"]["record_id"]
    snapshot = {"key": snapshot_key, "record": record}
    status = f"已完成检测，可保存为「{record['attack_method']}」试验。"
    return (*display, snapshot, status)


def clear_results():
    return ("",) * 8 + (None, "当前输入已变更，请点击「检测水印」。")


def clear_results_and_attack():
    return (*clear_results(), None, "")


def copy_text(original):
    return (original, *clear_results_and_attack())


def apply_attack(original, method, rate, seed, direction, retain_ratio,
                 text_b, source_b, mode, order, position, mix_ratio):
    details = {}
    parameters = (direction, retain_ratio, text_b, source_b, mode, order, position, mix_ratio)
    try:
        if method == TRUNCATE:
            edited, report, text_details = truncate_text(
                detector.tokenizer, original, direction, retain_ratio,
                detector.watermark.config.prefix_length,
            )
        elif method == MIX:
            edited, report, text_details = mix_text(
                detector.tokenizer, original, text_b, source_b, mode, order, position, mix_ratio,
            )
        elif method in WORD_METHODS:
            edited, report, word_edit_details = apply_word_attack(original, method, rate, seed)
            details["word_edit_details"] = word_edit_details
        else:
            edited, report = apply_character_attack(original, method, rate, seed)
        if method in (TRUNCATE, MIX):
            rate, seed = None, None
            details["text_attack_details"] = text_details
            details["text_settings"] = _text_settings(method, parameters)
    except WordNetUnavailable as exc:
        raise gr.Error(str(exc)) from exc
    except (ValueError, TypeError, OverflowError) as exc:
        raise gr.Error(f"无法施加攻击。请检查攻击参数。{exc}") from exc
    applied = (
        {
            "id": uuid4().hex,
            "original": original,
            "edited": edited,
            "method": method,
            "rate": rate,
            "seed": int(seed) if seed is not None else None,
            **details,
        }
        if original and edited != original
        else None
    )
    return (edited, *clear_results(), applied, scrollable_text(report, "攻击操作记录"))


def save_experiment(original, attacked, method, rate, seed, sample_id, source, provenance,
                    applied, snapshot, active_id, *text_controls):
    sample_id, source, provenance = resolve_source(original, sample_id, source, provenance, active_id)
    controls = (original, attacked, method, rate, seed, sample_id, source, provenance, active_id, *text_controls)
    actual_attack = _matching_attack(applied, original, attacked)
    actual_id = actual_attack["id"] if actual_attack else None
    if not snapshot or snapshot["key"] != (controls, actual_id):
        return "当前文本或参数与检测结果不一致。请点击「检测水印」后再保存。"
    try:
        saved = store.save(snapshot["record"])
    except (OSError, ValueError) as exc:
        return f"保存失败。{exc}"
    if not saved:
        return "这次检测已保存。"
    return f"已保存实验 {snapshot['record']['record_id'][:8]}。"


def _format_asr(metrics):
    asr = metrics["asr"]
    if asr is None:
        return "暂无有效样本"
    return f"{asr:.1%}（{metrics['successes']}/{metrics['asr_trials']}）"


def _format_delta(metrics):
    delta = metrics["mean_delta_z"]
    return "—" if delta is None else f"{delta:+.4f}"


def _format_requested_ratio(record):
    ratio = record.get("requested_eligible_word_ratio")
    if ratio is not None:
        return f"{ratio:.0%}"
    details = record.get("text_attack_details")
    if isinstance(details, dict):
        if record["attack_method"] == TRUNCATE:
            ratio = details.get("target_retention_ratio")
            if isinstance(ratio, (float, int)):
                return f"保留 {ratio:.0%}"
        if record["attack_method"] == MIX:
            ratio = details.get("target_b_token_ratio")
            if isinstance(ratio, (float, int)):
                return f"B 占 {ratio:.0%}"
    return "—"


def refresh_statistics():
    try:
        records, skipped = store.read()
    except OSError as exc:
        return f"无法读取实验记录。{exc}", [], []

    metrics = summarize(records)
    overview = (
        f"**累计实验次数** {metrics['trials']}　 ·　 "
        f"**独立原始样本** {metrics['samples']}　 ·　 "
        f"**平均 Δz** {_format_delta(metrics)}\n\n"
        f"**有效水印攻击次数** {metrics['asr_trials']}　 ·　 "
        f"**有效独立样本** {metrics['asr_samples']}　 ·　 "
        f"**手动记录 ASR** {_format_asr(metrics)}"
    )
    if not records:
        overview = "尚无实验记录。检测后点击「保存本次实验」。\n\n" + overview
    if skipped:
        overview += f"\n\n读取时跳过 {skipped} 条无法解析、格式无效或重复的记录。"

    groups = [
        [method, stats["trials"], stats["samples"], stats["asr_trials"],
         stats["asr_samples"], _format_delta(stats), _format_asr(stats)]
        for method, stats in group_by_method(records)
    ]
    details = []
    for record in reversed(records):
        before, after = record["before"], record["after"]
        seed = record.get("seed")
        details.append([
            record["record_id"][:8], record["recorded_at"],
            record["sample_id"] or record["sample_sha256"][:12], record["source_status"],
            record["source_reference"] or "—", record["attack_method"],
            _format_requested_ratio(record), "—" if seed is None else str(seed),
            f"{before['z_score']:.4f}", f"{after['z_score']:.4f}",
            f"{record['delta_z']:+.4f}", f"{before['threshold']:.4f}",
            "检出" if before["is_watermarked"] else "未检出",
            "检出" if after["is_watermarked"] else "未检出",
            "是" if eligible_for_asr(record) else "否",
        ])
    return overview, groups, details


def export_experiments():
    try:
        path, skipped = store.export()
    except OSError as exc:
        return None, f"导出失败。{exc}"
    if path is None:
        return None, "尚无可导出的实验记录。"
    summary = "已生成 JSONL 文件，包含完整实验记录。"
    if skipped:
        summary += f"已跳过 {skipped} 条无效或重复记录。"
    return path, summary


def attack_parameter_visibility(method, mode):
    mixing = method == MIX
    return (
        gr.update(visible=method not in (TRUNCATE, MIX)),
        gr.update(visible=method == TRUNCATE),
        gr.update(visible=mixing),
        gr.update(visible=mixing and mode == CONCAT),
        gr.update(visible=mixing and mode == INSERT),
    )


with gr.Blocks(
    title="MorphMark Watermark Security Lab",
    fill_width=True,
    theme=gr.themes.Base(
        primary_hue=gr.themes.colors.teal,
        neutral_hue=gr.themes.colors.gray,
    ),
    css=(Path(__file__).resolve().parent / "assets" / "lab.css").read_text(encoding="utf-8"),
) as demo:

    gr.Markdown("# MorphMark演示系统", elem_id="lab-title")

    with gr.Tabs(elem_id="lab-tabs"):

        # ========== Tab 1: Detection and attacks ==========
        with gr.Tab("水印检测与攻击"):

            with gr.Accordion("正式跨领域样本", open=True, elem_classes="lab-card lab-sample"):
                choices = catalog.prompt_ids() if catalog else []
                with gr.Row(elem_classes="lab-sample-bar"):
                    with gr.Row(scale=5):
                        formal_domain = gr.Dropdown(
                            [("全部领域", "all"), *((label, key) for key, label in DOMAINS.items())],
                            value="all", label="领域", min_width=126,
                        )
                        formal_prompt = gr.Dropdown(choices, value=choices[0] if choices else None, label="Prompt ID", min_width=104)
                        formal_kind = gr.Dropdown(
                            [("有水印续写", "wm"), ("无水印对照", "control")],
                            value="wm", label="样本类型", min_width=126,
                        )
                    with gr.Row(scale=4, elem_classes="lab-actions"):
                        load_btn = gr.Button("加载样本", variant="primary", interactive=bool(catalog), min_width=92)
                        restore_btn = gr.Button("恢复原始样本", min_width=110)
                        manual_btn = gr.Button("清空并手动输入", min_width=122)
                with gr.Row(elem_classes="lab-sample-detail"):
                    with gr.Accordion("查看完整 Prompt", open=False, elem_classes="lab-fold"):
                        prompt_display = gr.HTML(
                            value=prompt_preview(choices[0]) if choices else "",
                            label="所选 Prompt", padding=False,
                        )
                    formal_info = gr.Markdown(catalog_status, elem_classes="lab-sample-note")


            with gr.Column(elem_classes="lab-card lab-controls"):
                with gr.Row(elem_classes="lab-toolbar"):
                    with gr.Row(scale=5, elem_classes="lab-parameters"):
                        attack_method = gr.Dropdown(
                            choices=[
                                "相邻字符交换",
                                "字符删除",
                                "同形字符替换",
                                *((label, method) for method, label in WORD_METHODS.items()),
                                TRUNCATE, MIX,
                            ],
                            value="同形字符替换",
                            label="攻击类型", scale=1, min_width=154
                        )

                        with gr.Row(scale=2) as edit_settings:
                            attack_rate = gr.Slider(
                                minimum=0.05,
                                maximum=0.50,
                                value=0.10,
                                step=0.05,
                                label="修改比例（合格英文词）", min_width=146
                            )

                            random_seed = gr.Number(
                                value=42,
                                precision=0,
                                label="随机种子", min_width=78
                            )

                    with gr.Row(scale=4, elem_classes="lab-actions lab-run-actions"):
                        attack_btn = gr.Button(
                            "施加攻击", min_width=92,
                            variant="primary"
                        )

                        detect_btn = gr.Button(
                            "检测水印", min_width=92,
                            variant="primary"
                        )

                        copy_btn = gr.Button("复制原始文本", min_width=110)

                        save_btn = gr.Button("保存本次实验", min_width=110)

                with gr.Row(visible=False) as truncation_settings:
                    keep_direction = gr.Dropdown(
                        choices=[KEEP_FRONT, KEEP_BACK], value=KEEP_FRONT, label="截断方向",
                    )
                    retain_ratio = gr.Slider(
                        minimum=0.05, maximum=0.95, step=0.05, value=0.50,
                        label="目标保留比例（原文 Token）",
                    )
                with gr.Group(visible=False) as mixing_settings:
                    text_b = gr.Textbox(value="", label="文本 B（由你提供）",
                                        lines=2, max_lines=10, autoscroll=False, elem_classes="lab-grow-text")
                    source_b = gr.Textbox(
                        value="", label="文本 B 来源（可选）", placeholder="留空按来源未知记录",
                    )
                    with gr.Row():
                        mix_mode = gr.Dropdown(
                            choices=[CONCAT, INSERT], value=CONCAT, label="混合方式",
                        )
                        mix_ratio = gr.Slider(
                            minimum=0.05, maximum=0.95, step=0.05, value=0.30,
                            label="目标 B 占比（混合结果中的 Token）",
                        )
                    order = gr.Dropdown(choices=[A_FIRST, B_FIRST], value=A_FIRST, label="拼接顺序")
                    position = gr.Slider(
                        minimum=0, maximum=1, step=0.05, value=0.50, visible=False,
                        label="插入位置（A 的 Token 进度，0 为开头，1 为末尾）",
                    )
                    gr.Markdown("完整保留 A，从 B 的开头取一段。若 B 长度不足或比例落在分词边界之间，日志会显示实际占比。")

                save_status = gr.Textbox(label="实验状态", interactive=False, container=False, elem_classes="lab-state")

            with gr.Row(equal_height=True, elem_classes="lab-text-pair"):

                with gr.Column(scale=1, min_width=0, elem_classes="lab-card lab-editor"):
                    original = gr.Textbox(
                        label="原始文本",
                        lines=12, max_lines=12, autoscroll=False,
                        elem_classes="lab-text-input",
                        placeholder="输入原始文本"
                    )

                with gr.Column(scale=1, min_width=0, elem_classes="lab-card lab-editor"):
                    attacked = gr.Textbox(
                        label="攻击后文本",
                        lines=12, max_lines=12, autoscroll=False,
                        elem_classes="lab-text-input",
                        placeholder="输入或编辑攻击后文本"
                    )




            with gr.Row(equal_height=True, elem_classes="lab-text-pair lab-result-pair"):
                original_result = gr.HTML(elem_classes="lab-score-slot")
                attacked_result = gr.HTML(elem_classes="lab-score-slot")

            with gr.Accordion("Token 着色对照", open=False, elem_classes="lab-fold"):
                with gr.Row(equal_height=True, elem_classes="lab-text-pair lab-token-pair"):
                    with gr.Column(min_width=0, elem_classes="lab-token-column"):
                        gr.Markdown("**原始文本 Token 着色**")
                        original_visual = gr.HTML(elem_classes="lab-token-pane", padding=False)
                    with gr.Column(min_width=0, elem_classes="lab-token-column"):
                        gr.Markdown("**攻击后文本 Token 着色**")
                        attacked_visual = gr.HTML(elem_classes="lab-token-pane", padding=False)

            with gr.Column(elem_classes="lab-card lab-compare"):
                gr.Markdown("### 检测对比")
                comparison_visual = gr.HTML()

            with gr.Accordion("高级信息 · 来源、操作日志与字符差异", open=False, elem_classes="lab-card lab-fold"):
                with gr.Row():
                    sample_id = gr.Textbox(label="样本 ID（可选）")
                    source_status = gr.Dropdown(
                        choices=list(SOURCE_STATUSES), value=DEBUG, label="原始文本来源",
                    )
                    provenance = gr.Textbox(
                        label="来源依据（确认真实水印时必填）",
                        placeholder="例如 MorphMark 生成批次和样本编号",
                    )

                attack_info = gr.HTML(
                    label="攻击操作记录", show_label=True, padding=False,
                )


                with gr.Row():
                    with gr.Column():
                        gr.Markdown("**原始文本修改位置**")
                        original_diff_visual = gr.HTML(elem_classes="lab-detail-scroll")

                    with gr.Column():
                        gr.Markdown("**攻击后文本修改位置**")
                        attacked_diff_visual = gr.HTML(elem_classes="lab-detail-scroll")

                gr.Markdown("**字符修改详情与Unicode码点**")

                diff_details = gr.HTML(elem_classes="lab-detail-scroll")

                gr.Markdown(
                    "高亮说明：红色表示被替换或删除的原文；"
                    "黄色表示替换后的字符；"
                    "绿色表示新增字符。"
                    "灰色方括号是位置标记，不属于实际文本。"
                )


            
                gr.Markdown(
                    "Token 着色说明：绿色为绿表，红色为红表，灰色为不参与评分的前缀，"
                    "浅黄色表示同一字符覆盖多种 Token 标记。"
                )

            # 所有检测及比较结果组件
            result_components = [
                original_result, original_visual, attacked_result, attacked_visual,
                comparison_visual, original_diff_visual, attacked_diff_visual, diff_details,
            ]
            applied_attack = gr.State()
            detection_snapshot = gr.State()
            active_sample = gr.State()
            detection_outputs = result_components + [detection_snapshot, save_status]
            edit_outputs = detection_outputs + [applied_attack, attack_info]
            parameters = [attack_method, attack_rate, random_seed, sample_id, source_status, provenance]
            text_parameters = [
                keep_direction, retain_ratio, text_b, source_b, mix_mode, order, position, mix_ratio,
            ]
            experiment_inputs = [
                original, attacked, *parameters, applied_attack, detection_snapshot, active_sample, *text_parameters,
            ]
            # Serialize callbacks that share the detector or a session's experiment state.
            events = {"concurrency_id": "experiment"}
            copy_btn.click(copy_text, original, [attacked, *edit_outputs], **events)
            attack_btn.click(
                apply_attack, [original, attack_method, attack_rate, random_seed, *text_parameters],
                [attacked, *edit_outputs], **events,
            )
            detect_btn.click(check_both, experiment_inputs, detection_outputs, api_name="inspect_pair", **events)
            save_btn.click(save_experiment, experiment_inputs, save_status, api_name="save_manual", **events)
            original.input(
                original_edited, [original, active_sample],
                [*edit_outputs, sample_id, source_status, provenance, formal_info],
                api_name="original_edited", **events,
            )
            attacked.input(clear_results_and_attack, outputs=edit_outputs, **events)
            gr.on(
                [component.input for component in [*parameters, *text_parameters]], clear_results_and_attack,
                outputs=edit_outputs, api_name="invalidate_attack", **events,
            )
            formal_domain.change(filter_prompts, formal_domain, formal_prompt, api_name="formal_filter", **events)
            formal_prompt.change(prompt_preview, formal_prompt, prompt_display, **events)
            gr.on([formal_prompt.input, formal_kind.input, formal_domain.input],
                  clear_results_and_attack, outputs=edit_outputs, api_name=False, **events)
            formal_outputs = [original, attacked, sample_id, source_status, provenance, text_b, source_b,
                              active_sample, formal_info, *edit_outputs]
            load_btn.click(load_sample, [formal_prompt, formal_kind], formal_outputs, api_name="formal_load", **events)
            restore_btn.click(restore_sample, active_sample, formal_outputs, api_name="formal_restore", **events)
            manual_btn.click(manual_input, outputs=formal_outputs, api_name="manual_input", **events)
            gr.on(
                [attack_method.change, mix_mode.change], attack_parameter_visibility,
                inputs=[attack_method, mix_mode],
                outputs=[edit_settings, truncation_settings, mixing_settings, order, position],
                queue=False,
            )


        # ========== Tab 2: MorphMark principle ==========
        with gr.Tab("MorphMark原理"):

            gr.Markdown(
                "### MorphMark自适应水印嵌入原理\n"
                "教学模拟：使用预设概率逐步展示水印嵌入机制，与真实 OPT-1.3B 生成过程分开。"
            )

            with gr.Row(elem_classes="lab-card lab-principle-controls"):
                scenario = gr.Dropdown(
                    choices=list(SCENARIOS.keys()),
                    value="低 P_G",
                    label="选择红绿词表划分场景"
                )

                principle_step = gr.Slider(
                    minimum=0,
                    maximum=4,
                    value=0,
                    step=1,
                    label="演示步骤"
                )

                with gr.Row():
                    prev_btn = gr.Button("上一步")
                    next_btn = gr.Button(
                        "下一步",
                        variant="primary"
                    )

            principle_visual = gr.HTML(
                value=render_principle("低 P_G", 0), elem_classes="lab-card lab-principle"
            )

            scenario.change(
                fn=render_principle,
                inputs=[scenario, principle_step],
                outputs=principle_visual
            )

            principle_step.change(
                fn=render_principle,
                inputs=[scenario, principle_step],
                outputs=principle_visual
            )

            prev_btn.click(
                fn=lambda name, step: move_step(
                    name, step, -1
                ),
                inputs=[scenario, principle_step],
                outputs=[principle_step, principle_visual]
            )

            next_btn.click(
                fn=lambda name, step: move_step(
                    name, step, 1
                ),
                inputs=[scenario, principle_step],
                outputs=[principle_step, principle_visual]
            )


        # ========== Tab 3: Statistics ==========
        with gr.Tab("攻击实验统计") as statistics_tab:
            build_batch_area(statistics_tab)
            with gr.Accordion("手动实验记录", open=False, elem_classes="lab-card lab-fold"):

                gr.Markdown(
                    "### 手动记录统计\n\n"
                    "Δz 为攻击后分数减去攻击前分数。此处 ASR 只统计来源已确认、"
                    "攻击前检出且攻击后有效检测的试验。独立样本按原始文本去重。"
                )
                overview = gr.Markdown()
                with gr.Row():
                    refresh_btn = gr.Button("刷新统计", variant="primary")
                    export_btn = gr.Button("导出 JSONL")
                grouped_table = gr.Dataframe(
                    label="按攻击方法分组",
                    headers=["攻击方法", "试验次数", "独立原始样本", "有效次数",
                             "有效独立样本", "平均 Δz", "手动记录 ASR"],
                    interactive=False,
                )
                detail_table = gr.Dataframe(
                    label="实验明细（最新在前）",
                    headers=["记录 ID", "保存时间", "样本 ID", "来源状态", "来源依据",
                             "攻击方法", "设定比例", "随机种子", "攻击前 z", "攻击后 z",
                             "Δz", "阈值", "攻击前", "攻击后", "纳入 ASR"],
                    interactive=False,
                )
                exported_file = gr.File(label="下载完整实验记录", interactive=False)
                export_status = gr.Markdown()
                statistics_outputs = [overview, grouped_table, detail_table]
                demo.load(refresh_statistics, outputs=statistics_outputs)
                statistics_tab.select(refresh_statistics, outputs=statistics_outputs)
                refresh_btn.click(refresh_statistics, outputs=statistics_outputs)
                export_btn.click(export_experiments, outputs=[exported_file, export_status])


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        share=False
    )
