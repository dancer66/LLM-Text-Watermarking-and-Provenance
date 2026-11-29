
"""Render watermark labels on the original text.

Use character offsets rather than decoding each token
individually, to preserve Chinese and other UTF-8 text.
"""

from html import escape


COLORS = {
    1: ("#d6f5df", "绿表Token"),
    0: ("#fbe0df", "红表Token"),
    -1: ("#e5e7eb", "前缀Token，不参与评分"),
    "mixed": ("#fff0bb", "多个Token覆盖同一字符，标签不同"),
}


def render_token_html(text, offset_mapping, highlight_values):
    """Color original characters using token offset mapping."""

    if len(offset_mapping) != len(highlight_values):
        raise ValueError("Token偏移与水印标记数量不一致。")

    # Each character may be covered by one or more tokens.
    char_flags = [set() for _ in text]

    for (start, end), flag in zip(
        offset_mapping, highlight_values
    ):
        if flag not in (-1, 0, 1):
            raise ValueError(f"未知Token标记：{flag}")

        for pos in range(max(0, start), min(len(text), end)):
            char_flags[pos].add(flag)

    def get_label(flags):
        if not flags:
            return None
        if len(flags) == 1:
            return next(iter(flags))
        return "mixed"

    def make_span(content, label):
        safe_content = escape(content)

        if label is None:
            return safe_content

        color, description = COLORS[label]

        return (
            f'<span title="{description}" '
            f'style="background:{color};'
            f'border-radius:3px;">'
            f'{safe_content}</span>'
        )

    # Merge adjacent characters with the same display label.
    pieces = []
    current_label = None
    buffer = ""

    for char, flags in zip(text, char_flags):
        label = get_label(flags)

        if label != current_label and buffer:
            pieces.append(make_span(buffer, current_label))
            buffer = ""

        current_label = label
        buffer += char

    if buffer:
        pieces.append(make_span(buffer, current_label))

    return (
        '<div style="white-space:pre-wrap;'
        'overflow-wrap:anywhere;'
        'line-height:2.1;'
        'font-size:15px;'
        'padding:12px;'
        'border:1px solid #dddddd;'
        'border-radius:8px;">'
        + "".join(pieces) +
        "</div>"
    )
