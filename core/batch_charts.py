"""Render four projection-ready figures from saved formal trials with Pillow."""

from functools import lru_cache
from math import ceil, floor
import os
from pathlib import Path
from statistics import mean, quantiles

from PIL import Image, ImageDraw, ImageFont

from core.batch_evaluator import METHODS, parameter_label, THRESHOLD
from core.batch_statistics import group_metrics, summarize
from core.sample_manager import DOMAINS


SIZE = (1680, 930)
PLOT = (150, 225, 1570, 770)
INK, MUTED, BLUE = "#10243e", "#45607a", "#1555a2"
GRID, AMBER = "#d8e3ed", "#ab5a15"
LEVELS = ("低档", "中档", "高档")
LEVEL_COLORS = ("#497dbc", "#177985", "#b45c30")
PALETTE = (BLUE, "#167b73", "#a44e31", "#7453a4", "#835b20", "#aa4372", "#405f76")
SHORT_NAMES = ("同形替换", "相邻交换", "字符删除", "Word-S", "Word-D", "截断", "混合")
SHORT = dict(zip(METHODS, SHORT_NAMES))


@lru_cache
def font(size, bold=False):
    windows = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for path in (windows / ("msyhbd.ttc" if bold else "msyh.ttc"),
                 windows / "simsun.ttc", Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")):
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


def draw_label(draw, xy, value, size=26, *, color=INK, anchor="mm", bold=False):
    draw.text(xy, str(value), font=font(size, bold), fill=color, anchor=anchor)


def canvas(title, subtitle, foot):
    image = Image.new("RGB", SIZE, "#ffffff")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((66, 48, 78, 150), radius=6, fill=BLUE)
    draw_label(draw, (104, 48), title, 48, anchor="lt", bold=True)
    draw_label(draw, (105, 116), subtitle, 25, color=MUTED, anchor="lt")
    draw.line((104, 830, 1575, 830), fill=GRID, width=2)
    draw_label(draw, (106, 861), foot, 23, color=MUTED, anchor="lt")
    return image, draw


def axes(draw, low, high, ticks, percent=False):
    left, top, right, bottom = PLOT

    def y(value):
        return bottom - (value - low) / (high - low) * (bottom - top)

    for value in ticks:
        position = y(value)
        draw.line((left, position, right, position), fill=GRID, width=2)
        draw_label(draw, (left - 15, position), f"{value:.0%}" if percent else value, 22, color=MUTED, anchor="rm")
    return y


def reference(draw, y, value, label, color):
    left, _, right, _ = PLOT
    position = y(value)
    for x in range(left, right, 26):
        draw.line((x, position, min(x + 13, right), position), fill=color, width=3)
    width = draw.textlength(label, font=font(22))
    draw.rectangle((right - width - 17, position - 35, right, position - 5), fill="#ffffff")
    draw_label(draw, (right - 7, position - 20), label, 22, color=color, anchor="rm")


def legend(draw, terms, colors):
    x = 150
    for term, color in zip(terms, colors):
        draw.rounded_rectangle((x, 162, x + 27, 182), radius=5, fill=color)
        draw_label(draw, (x + 36, 172), term, 22, color=MUTED, anchor="lm")
        x += 67 + int(draw.textlength(term, font=font(22)))


def empty(draw):
    draw_label(draw, (SIZE[0] // 2, SIZE[1] // 2), "当前筛选无可绘制记录", 34, color=MUTED)


def positions(labels):
    left, _, right, _ = PLOT
    width = (right - left) / len(labels)
    return [left + width * (i + .5) for i in range(len(labels))], width


def bars(groups, trial_count):
    image, draw = canvas(
        "攻击成功率", f"按方法与强度 · 当前筛选 {trial_count} 次试验",
        "标注为成功次数 / ASR 有效次数。截断档位表示保留比例，混合档位表示 B 占比。",
    )
    if not groups:
        empty(draw)
        return image
    legend(draw, LEVELS, LEVEL_COLORS)
    y = axes(draw, 0, 1.10, [0, .25, .5, .75, 1], percent=True)
    methods = list(dict.fromkeys(group["method"] for group in groups))
    centers, space = positions(methods)
    bar = min(85, space / 3.6)
    for method, center in zip(methods, centers):
        relevant = [group for group in groups if group["method"] == method]
        for j, group in enumerate(relevant):
            x = center + (j - (len(relevant) - 1) / 2) * bar
            level, value = group["level"], group["asr"]
            high = y(value or 0)
            draw.rounded_rectangle((x - bar * .4, min(high, PLOT[3] - 5), x + bar * .4, PLOT[3]),
                                   radius=6, fill=LEVEL_COLORS[level - 1] if value is not None else GRID)
            draw_label(draw, (x, high - 19), f"{group['successes']}/{group['eligible']}", 19, bold=True)
        draw_label(draw, (center, PLOT[3] + 29), SHORT[method], 21)
    return image


def z_scale(draw, values):
    low = floor(min(min(values), THRESHOLD) - .5)
    high = ceil(max(max(values), THRESHOLD) + .5)
    step = max(1, ceil((high - low) / 7))
    return axes(draw, low, high, range(low, high + 1, step))


def lines(groups, scored):
    image, draw = canvas(
        "强度与平均 z-score", "使用攻击前后均获得分数的试验",
        "橙色虚线为检测阈值。横轴按方法自身的低、中、高档排列，具体比例见汇总表。",
    )
    if not scored:
        empty(draw)
        return image
    methods = list(dict.fromkeys(group["method"] for group in groups))
    colors = {method: PALETTE[list(METHODS).index(method)] for method in methods}
    legend(draw, [SHORT[method] for method in methods], [colors[method] for method in methods])
    before = mean({row["sample_id"]: row["before"]["z_score"] for row in scored}.values())
    points = [group["mean_after_z"] for group in groups if group["mean_after_z"] is not None]
    y = z_scale(draw, [before, *points])
    reference(draw, y, before, f"原文均值 {before:.2f}", MUTED)
    reference(draw, y, THRESHOLD, "阈值 2.0", AMBER)
    active_levels = sorted({group["level"] for group in groups})
    centers, _ = positions(active_levels)
    x = dict(zip(active_levels, centers))
    for level, center in x.items():
        tick = parameter_label(methods[0], METHODS[methods[0]][level - 1]) if len(methods) == 1 else LEVELS[level - 1]
        draw_label(draw, (center, PLOT[3] + 31), tick)
    for method, color in colors.items():
        series = [(x[group["level"]], y(group["mean_after_z"])) for group in groups
                  if group["method"] == method and group["mean_after_z"] is not None]
        if len(series) > 1:
            draw.line(series, fill=color, width=5)
        for px, py in series:
            draw.ellipse((px - 8, py - 8, px + 8, py + 8), fill=color, outline="#ffffff", width=2)
    return image


def heatmap(rows):
    image, draw = canvas(
        "跨领域攻击效果", "各领域与方法的 ASR · 汇总当前选择的强度",
        "色块越深，ASR 越高。每个色块同时给出成功次数 / 有效次数。",
    )
    if not rows:
        empty(draw)
        return image
    domains = [domain for domain in DOMAINS if any(row["domain"] == domain for row in rows)]
    methods = [method for method in METHODS if any(row["method"] == method for row in rows)]
    left, top, right, bottom = 244, 224, 1570, 784
    width, height = (right - left) / len(methods), min(106, (bottom - top) / len(domains))
    for j, method in enumerate(methods):
        draw_label(draw, (left + (j + .5) * width, top - 28), SHORT[method], 24)
    for i, domain in enumerate(domains):
        draw_label(draw, (left - 18, top + (i + .5) * height), DOMAINS[domain], 25, anchor="rm")
        for j, method in enumerate(methods):
            cell = summarize([row for row in rows if row["domain"] == domain and row["method"] == method])
            rate = cell["asr"]
            x0, y0 = left + j * width, top + i * height
            color = GRID if rate is None else tuple(round(a + (b - a) * rate) for a, b in zip((232, 244, 252), (15, 68, 128)))
            draw.rounded_rectangle((x0 + 3, y0 + 3, x0 + width - 4, y0 + height - 4), radius=9, fill=color)
            cx, cy = x0 + width / 2, y0 + height / 2
            foreground = "#ffffff" if rate is not None and rate >= .54 else INK
            draw_label(draw, (cx, cy - 13), "—" if rate is None else f"{rate:.0%}", 28, color=foreground, bold=True)
            draw_label(draw, (cx, cy + 18), f"{cell['successes']}/{cell['eligible']}", 19, color=foreground)
    return image


def distribution(scored):
    image, draw = canvas(
        "攻击前后 z-score 分布", "原文按样本去重 · 攻击后按有分数的试验汇总",
        "箱体为四分位区间，线为中位数，须为最小值和最大值。类别旁数字为分数数量。",
    )
    if not scored:
        empty(draw)
        return image
    baseline = list({row["sample_id"]: row["before"]["z_score"] for row in scored}.values())
    distributions = {"原文": baseline}
    for method in METHODS:
        values = [row["after"]["z_score"] for row in scored if row["method"] == method]
        if values:
            distributions[SHORT[method]] = values
    y = z_scale(draw, [value for values in distributions.values() for value in values])
    reference(draw, y, THRESHOLD, "阈值 2.0", AMBER)
    centers, space = positions(distributions)
    box = min(52, space * .22)
    for (label, values), x in zip(distributions.items(), centers):
        low, high = min(values), max(values)
        q1, middle, q3 = quantiles(values, n=4, method="inclusive") if len(values) > 1 else values * 3
        draw.line((x, y(low), x, y(high)), fill=BLUE, width=4)
        for cap in (low, high):
            draw.line((x - box / 2, y(cap), x + box / 2, y(cap)), fill=BLUE, width=4)
        draw.rectangle((x - box, y(q3), x + box, y(q1) + 2), fill="#d9e9f8", outline=BLUE, width=3)
        draw.line((x - box, y(middle), x + box, y(middle)), fill=BLUE, width=5)
        draw_label(draw, (x, PLOT[3] + 25), f"{label}  {len(values)}", 21)
    return image


def render_charts(rows):
    groups = group_metrics(rows)
    scored = [row for row in rows if row["after"] is not None]
    return bars(groups, len(rows)), lines(groups, scored), heatmap(rows), distribution(scored)
