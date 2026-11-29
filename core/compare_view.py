
"""MorphMark攻击结果对比与文本修改高亮。"""

from difflib import SequenceMatcher
from html import escape
import unicodedata


def _panel(content):
    """生成文本差异展示容器。"""
    return (
        '<div style="white-space:pre-wrap;'
        'overflow-wrap:anywhere;line-height:1.9;'
        'min-height:65px;padding:12px;'
        'border:1px solid #d5dbe3;'
        'border-radius:9px;">'
        + content +
        '</div>'
    )


def _mark(text, background, tooltip, crossed=False):
    """给修改部分添加背景色和提示信息。"""
    decoration = (
        "text-decoration:line-through;"
        if crossed else ""
    )

    return (
        f'<span title="{escape(tooltip, quote=True)}" '
        f'style="background:{background};'
        f'border-radius:3px;{decoration}">'
        f'{escape(text)}</span>'
    )


def _codepoints(text):
    """显示Unicode码点，便于识别同形字符。"""
    if not text:
        return "无"

    result = []

    for char in text[:4]:
        name = unicodedata.name(char, "UNNAMED")
        result.append(
            f"U+{ord(char):04X} ({name})"
        )

    if len(text) > 4:
        result.append("...")

    return "; ".join(result)


def render_text_diff(original, attacked):
    """比较两段文本，返回左右高亮HTML及修改详情。"""

    original = original or ""
    attacked = attacked or ""

    matcher = SequenceMatcher(
        None, original, attacked, autojunk=False
    )

    left = []
    right = []
    details = []
    change_count = 0

    for action, a0, a1, b0, b1 in matcher.get_opcodes():

        before = original[a0:a1]
        after = attacked[b0:b1]

        # 没有变化的部分，直接保留原文
        if action == "equal":
            left.append(escape(before))
            right.append(escape(after))
            continue

        change_count += 1

        info = (
            f"原文：{_codepoints(before)} | "
            f"修改后：{_codepoints(after)}"
        )

        if action == "replace":
            # 原文和修改后分别标记
            left.append(
                _mark(before, "#ffd9d5", info)
            )
            right.append(
                _mark(after, "#ffeca8", info)
            )
            operation = "替换 / 交换"

        elif action == "delete":
            # 左侧划掉被删除字符
            left.append(
                _mark(before, "#ffd9d5", info, crossed=True)
            )

            # 右侧显示删除位置提示
            right.append(
                _mark(
                    f"[删除{len(before)}字]",
                    "#f2f4f7",
                    info
                )
            )
            operation = "删除"

        else:
            # insert：左侧显示新增位置
            left.append(
                _mark(
                    f"[新增{len(after)}字]",
                    "#f2f4f7",
                    info
                )
            )
            right.append(
                _mark(after, "#d9f4e4", info)
            )
            operation = "插入"

        # 修改详情最多显示12处
        if len(details) < 12:

            old_text = repr(before[:32])
            new_text = repr(after[:32])

            details.append(
                '<div style="padding:7px 0;'
                'border-bottom:1px solid #eeeeee;">'
                f'<strong>{change_count}. '
                f'{operation}</strong>　'
                f'<code>{escape(old_text)}</code>'
                ' → '
                f'<code>{escape(new_text)}</code>'
                '<div style="font-size:12px;'
                'color:#667085;">'
                f'{escape(info)}'
                '</div></div>'
            )

    if change_count == 0:
        detail_html = (
            '<div style="color:#667085;">'
            '两段文本完全相同，没有检测到字符修改。'
            '</div>'
        )

    else:
        detail_html = "".join(details)

        if change_count > len(details):
            remaining = change_count - len(details)
            detail_html += (
                f'<div>另有{remaining}处差异未展开。</div>'
            )

        detail_html = (
            '<div style="font-size:13px;line-height:1.7;">'
            f'<strong>共{change_count}个差异片段</strong>'
            + detail_html +
            '</div>'
        )

    statistics = {
        "changes": change_count,
        "similarity": matcher.ratio()
    }

    return (
        _panel("".join(left)),
        _panel("".join(right)),
        detail_html,
        statistics
    )


def render_score_comparison(
    original,
    attacked,
    original_result,
    attacked_result,
    statistics,
    source_confirmed=False,
    caution="",
):
    """生成攻击前后的MorphMark检测对比面板。"""

    if not (original or "").strip() or not (attacked or "").strip():
        return (
            '<div>请提供左右两段文本，'
            '才能比较攻击前后的检测结果。</div>'
        )

    if original_result is None or attacked_result is None:
        return (
            '<div>至少一侧检测失败或文本过短，'
            '暂时无法计算攻击效果。'
            f'{escape(caution)}</div>'
        )

    z0 = float(original_result["z_score"])
    z1 = float(attacked_result["z_score"])
    threshold = float(original_result["threshold"])

    # 攻击后分数减去攻击前分数
    delta = z1 - z0

    before_detected = bool(
        original_result["is_watermarked"]
    )

    after_detected = bool(
        attacked_result["is_watermarked"]
    )

    # Describe the detector decision without inferring sample provenance.
    if statistics["changes"] == 0:
        conclusion = (
            "未发生文本修改，两侧检测结果应当相同。"
        )

    elif caution:
        conclusion = caution

    elif before_detected and not after_detected and source_confirmed:
        conclusion = "本次水印移除成功。原始文本检出，修改后未检出。"

    elif before_detected and not after_detected:
        conclusion = (
            "检测结果由检出变为未检出。"
            "正式水印移除判定还需确认原文来源。"
        )

    elif before_detected and after_detected:
        conclusion = "检测结果保持为检出。"

    elif not before_detected and not after_detected:
        conclusion = (
            "原始文本本来就未检出水印，"
            "不能将攻击后未检出视为攻击成功。"
        )

    else:
        conclusion = (
            "原始文本未检出、攻击后检出，"
            "不属于水印移除成功。"
        )

    def card(label, value, emphasis=""):
        return (
            f'<div class="lab-compare-metric {emphasis}">'
            f'<span>{escape(label)}</span><strong>{escape(value)}</strong></div>'
        )

    cards = (
        card("攻击前z-score", f"{z0:.4f}")
        + card("攻击后z-score", f"{z1:.4f}")
        + card("Δz（后－前）", f"{delta:+.4f}", "is-delta")
        + card("检测阈值", f"{threshold:.2f}")
    )

    return (
        f'<div class="lab-score-compare">{cards}</div>'
        '<div class="lab-compare-note">'
        '<strong>攻击效果判定：</strong>'
        f'{escape(conclusion)}'

        '<div style="font-size:12px;'
        'color:#667085;margin-top:6px;">'

        f'差异片段数：{statistics["changes"]}；'
        f'字符相似度参考：'
        f'{statistics["similarity"]:.1%}。'

        '字符相似度不是语义保持指标；'
        '单篇文本的结果不代表攻击总体成功率。'

        '</div></div>'
    )


if __name__ == "__main__":

    examples = [
        ("hello", "hello"),
        ("models", "mоdels"),
        ("hello", "helo"),
        ("abc", "xabcd")
    ]

    for before, after in examples:
        result = render_text_diff(before, after)

        assert len(result) == 4
        print(
            before,
            "->",
            after,
            "差异片段：",
            result[3]["changes"]
        )

    print("字符差异模块测试通过。")
