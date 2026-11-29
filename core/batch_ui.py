"""Gradio views for the saved formal experiment."""

from tempfile import mkdtemp
from pathlib import Path

import gradio as gr

from core.batch_charts import render_charts
from core.batch_evaluator import METHODS, REASONS, parameter_label
from core.batch_statistics import export_rows, filter_rows, fmt, group_metrics, load_batch, summarize
from core.sample_manager import DOMAINS


def selected_batch(method, level, domain, eligibility):
    config, rows = load_batch()
    if len(rows) != config["expected_trials"]:
        raise ValueError(f"批次仍未完成，已保存 {len(rows)}/{config['expected_trials']} 次。")
    return config, filter_rows(rows, method, level, domain, eligibility)


def refresh_batch(method, level, domain, eligibility):
    try:
        config, rows = selected_batch(method, level, domain, eligibility)
    except FileNotFoundError:
        return ("尚未找到正式批量结果。请先运行批量评测命令。", [], [], None, None, None, None)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return (f"无法显示批量结果。{exc}", [], [], None, None, None, None)

    stats = summarize(rows)
    overview = (
        f"**{stats['trials']} 次试验** · **{stats['samples']} 篇独立原文** · "
        f"**{stats['eligible']} 次有效** · **ASR {fmt(stats['asr'], '.1%')}**"
        f"（{stats['successes']}/{stats['eligible']}） · "
        f"**攻击后仍检出 {fmt(stats['detected_rate'], '.1%')}**\n\n"
        f"平均 z **{fmt(stats['mean_before_z'])} → {fmt(stats['mean_after_z'])}** · "
        f"平均 Δz **{fmt(stats['mean_delta_z'], '+.3f')}** · 平均评分 Token "
        f"**{fmt(stats['mean_before_scored_tokens'], '.1f')} → {fmt(stats['mean_after_scored_tokens'], '.1f')}** · "
        f"平均总 Token **{fmt(stats['mean_before_total_tokens'], '.1f')} → "
        f"{fmt(stats['mean_after_total_tokens'], '.1f')}**\n\n"
        f"排除 **{stats['excluded']} 次（{fmt(stats['excluded_rate'], '.1%')}）**。"
        f"少于 {config['minimum_scored_tokens']} 个评分 Token "
        f"{stats['short_count']} 次（{fmt(stats['short_rate'], '.1%')}），"
        f"未修改 {stats['no_change_count']} 次，其他异常 {stats['anomaly_count']} 次。"
    )
    groups = [
        [item["method"], item["parameter"], item["trials"], item["samples"], item["eligible"],
         f"{item['successes']}/{item['eligible']}", fmt(item["asr"], ".1%"), fmt(item["detected_rate"], ".1%"),
         fmt(item["mean_before_z"]), fmt(item["mean_after_z"]), fmt(item["mean_delta_z"], "+.3f"),
         fmt(item["mean_actual_ratio"], ".1%"), item["excluded"]]
        for item in group_metrics(rows)
    ]
    detail = [
        [row["trial_id"], row["sample_id"], DOMAINS[row["domain"]], row["method"],
         parameter_label(row["method"], row["target_ratio"]), fmt(row["actual_ratio"], ".1%"),
         fmt(row["before"]["z_score"]), fmt(row["after"]["z_score"] if row["after"] else None),
         fmt(row["delta_z"], "+.3f"), f"{row['before_scored_tokens']} → {row['after_scored_tokens']}",
         "是" if row["changed"] else "否", "有效" if row["eligible"] else REASONS[row["exclusion_reason"]],
         ("成功" if row["success"] else "仍检出") if row["eligible"] else "—", str(row["seed"])]
        for row in rows
    ]
    return overview, groups, detail, *render_charts(rows)


def export_batch(method, level, domain, eligibility):
    try:
        config, rows = selected_batch(method, level, domain, eligibility)
        if not rows:
            return None, "当前筛选没有试验可以导出。"
        directory = Path(mkdtemp(prefix="morphmark-formal-"))
        files = export_rows(directory, rows, config, render_charts(rows))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return None, f"无法导出。{exc}"
    return files, f"已导出当前筛选的 {len(rows)} 次试验与 4 张高清图表。"


def build_batch_area(statistics_tab):
    gr.Markdown(
        "### 正式批量评测\n\n"
        "有效试验须来自真实嵌入水印且原文检出的样本，攻击确实改变文本，"
        "攻击后有至少 50 个评分 Token。50 是本项目的评测规则。"
        "有效试验中攻击后 z ≤ 2.0 记为成功。平均 z 和 Δz 使用获得前后分数的试验。"
    )
    with gr.Row(elem_classes="lab-card lab-filters"):
        method = gr.Dropdown([("全部方法", "all"), *METHODS], value="all", label="攻击方法")
        level = gr.Dropdown([("全部档位", "all"), ("低档", "1"), ("中档", "2"), ("高档", "3")],
                            value="all", label="攻击强度")
        domain = gr.Dropdown([("全部领域", "all"), *((label, key) for key, label in DOMAINS.items())],
                             value="all", label="文本领域")
        eligibility = gr.Dropdown([("全部试验", "all"), ("有效试验", "eligible"), ("排除试验", "excluded")],
                                  value="all", label="统计资格")
    with gr.Row(elem_classes="lab-actions"):
        refresh = gr.Button("刷新正式结果", variant="primary")
        export = gr.Button("导出当前筛选 CSV、JSON 和 PNG")
    overview = gr.Markdown(elem_classes="lab-card lab-stat-overview")
    with gr.Tabs(elem_classes="lab-card lab-charts"):
        with gr.Tab("攻击成功率"):
            bars = gr.Image(label="攻击成功率", interactive=False, format="png", show_label=False, elem_classes="lab-chart")
        with gr.Tab("强度与 z"):
            line = gr.Image(label="强度与平均 z-score", interactive=False, format="png", show_label=False, elem_classes="lab-chart")
        with gr.Tab("跨领域"):
            heat = gr.Image(label="跨领域攻击效果", interactive=False, format="png", show_label=False, elem_classes="lab-chart")
        with gr.Tab("分数分布"):
            distribution = gr.Image(label="前后 z-score 分布", interactive=False, format="png", show_label=False, elem_classes="lab-chart")
        with gr.Tab("数据明细"):
            groups = gr.Dataframe(
                label="方法与档位汇总", interactive=False,
                headers=["方法", "目标档位", "试验", "独立原文", "有效", "成功/有效", "ASR",
                         "仍检出", "前 z", "后 z", "平均 Δz", "平均实际比例", "排除"],
            )
            detail = gr.Dataframe(
                label="逐次试验", interactive=False,
                headers=["试验 ID", "样本", "领域", "方法", "目标比例", "实际比例", "前 z", "后 z",
                         "Δz", "评分 Token", "改变", "资格/排除原因", "攻击结果", "种子"],
            )
    files = gr.File(label="筛选结果下载", file_count="multiple", interactive=False)
    export_info = gr.Markdown()
    inputs = [method, level, domain, eligibility]
    outputs = [overview, groups, detail, bars, line, heat, distribution]
    callback = {"inputs": inputs, "outputs": outputs, "concurrency_id": "formal_views"}
    statistics_tab.select(refresh_batch, api_name="formal_results_on_select", **callback)
    refresh.click(refresh_batch, api_name="formal_results", **callback)
    gr.on([control.change for control in inputs], refresh_batch, api_name=False, **callback)
    export.click(export_batch, inputs, [files, export_info], api_name="formal_export", concurrency_id="formal_views")
