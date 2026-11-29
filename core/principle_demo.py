
"""MorphMark自适应水印嵌入原理演示。

使用论文Figure 2的候选Token概率进行教学模拟。
不加载语言模型，不需要GPU。
"""

from html import escape
from math import exp, isclose
from random import Random


# 论文Figure 2中的六个候选Token及其原始概率
TOKENS = [
    ("shell", 0.31),
    ("bottle", 0.27),
    ("crab", 0.19),
    ("coconut", 0.12),
    ("wallet", 0.06),
    ("camera", 0.05),
]

# 三种教学预设的红绿词表划分
# 每组有3个绿表Token，gamma = 0.5
SCENARIOS = {
    "低 P_G": {"coconut", "wallet", "camera"},
    "中 P_G": {"bottle", "wallet", "camera"},
    "高 P_G": {"bottle", "crab", "camera"},
}

STEPS = [
    "模型输出原始Token概率",
    "根据上下文和密钥划分红绿词表",
    "计算绿表总概率与自适应强度",
    "从红表向绿表转移概率质量",
    "按调整后概率采样下一个Token",
]

K_EXP = 1.30
P_0 = 0.15
EPSILON = 1e-10
MAX_BAR_PROB = 0.65


def _measure(name):
    """计算指定场景下的MorphMark概率调整。"""

    if name not in SCENARIOS:
        raise ValueError(f"未知演示场景：{name}")

    greens = SCENARIOS[name]

    # 原始绿表累积概率
    pg = sum(
        prob for token, prob in TOKENS
        if token in greens
    )

    # MorphMark-exp：按照论文公式限制r的范围
    if pg <= P_0:
        r = EPSILON
    else:
        r = min(
            exp(K_EXP * pg) - 1.0,
            1.0 - EPSILON
        )

    # 从红表转移到绿表的总概率质量
    beta = r * (1.0 - pg)

    updated = []

    for token, prob in TOKENS:

        if token in greens:
            # 按绿表内部原始概率的比例增加
            adjusted = prob + (prob / pg) * beta

        else:
            # 按红表内部原始概率的比例减少
            adjusted = (
                prob
                - (prob / (1.0 - pg)) * beta
            )

        updated.append(max(0.0, adjusted))

    # 检查概率分布是否合法
    if not isclose(
        sum(updated), 1.0, abs_tol=1e-10
    ):
        raise ArithmeticError(
            "调整后概率之和不为1。"
        )

    # 固定随机种子，保证演示结果可复现
    chosen = Random(42).choices(
        population=[
            token for token, _ in TOKENS
        ],
        weights=updated,
        k=1
    )[0]

    return greens, pg, r, updated, chosen


def _bar(prob, color):
    """绘制一个HTML概率条。"""

    width = min(
        100.0,
        100.0 * prob / MAX_BAR_PROB
    )

    return (
        '<div style="height:13px;'
        'background:#e9edf3;'
        'border-radius:7px;'
        'overflow:hidden;'
        'flex:1;min-width:55px">'
        f'<div style="height:100%;'
        f'width:{width:.2f}%;'
        f'background:{color};'
        'border-radius:7px"></div>'
        '</div>'
    )


def render_principle(name, step):
    """生成Gradio原理页面所需的HTML。"""

    step = max(
        0,
        min(4, int(round(float(step))))
    )

    greens, pg, r, updated, chosen = _measure(name)
    new_pg = pg + r * (1.0 - pg)

    html = [
        '<div style="font-family:system-ui,Arial,sans-serif;'
        'color:#202b2a">',

        # 当前Prompt
        '<div class="lab-principle-prompt" style="padding:12px 16px;'
        'border:1px solid #e0e5eb;'
        'background:#f8f9f9;'
        'border-radius:12px;margin-bottom:14px">',

        '<div style="font-size:12px;color:#667085">'
        '当前提示词</div>',

        '<div style="font-size:17px;margin-top:6px">'
        'He was walking on the beach when his '
        'foot suddenly touched a '
        '<strong>___</strong></div>',

        '</div>',

        # 五个步骤的导航标记
        '<div class="lab-principle-flow">',
    ]

    for index, label in enumerate(STEPS):

        active = index == step
        completed = index < step

        if completed:
            bg = "#e2f2ea"
            fg = "#176b46"
        elif active:
            bg = "#e5f4f0"
            fg = "#087366"
        else:
            bg = "#f2f4f7"
            fg = "#667085"

        weight = "700" if active else "400"

        current = ' aria-current="step"' if active else ''
        html.append(
            f'<div class="lab-step"{current} style="border-radius:18px;' 
            f'padding:8px 11px;'
            f'background:{bg};'
            f'color:{fg};'
            f'font-size:12px;'
            f'font-weight:{weight}">'
            f'{index + 1}. {escape(label)}'
            '</div>'
        )

    html.append("</div>")

    # 概率对比区域
    html.extend([
        '<div class="lab-probabilities" style="border:1px solid #e0e5eb;'
        'border-radius:12px;'
        'padding:15px;overflow-x:auto">',

        '<div style="font-size:16px;'
        'font-weight:700;margin-bottom:12px">'
        f'步骤 {step + 1}：{escape(STEPS[step])}'
        '</div>',

        '<div style="display:grid;'
        'grid-template-columns:110px '
        'minmax(140px,1fr) minmax(140px,1fr);'
        'gap:10px;min-width:450px;'
        'font-size:12px;color:#667085;'
        'margin-bottom:8px">',

        '<div>Token / 词表</div>'
        '<div>原始概率 P</div>'
        '<div>调整后概率 P̂</div>',

        '</div>',
    ])

    # 逐个绘制候选Token
    for index, (token, prob) in enumerate(TOKENS):

        green = token in greens

        color = (
            "#16a36c" if green
            else "#dc675d"
        )

        visible_color = (
            color if step >= 1
            else "#8c99a8"
        )

        flag = "绿表" if green else "红表"

        selected = (
            token == chosen and step >= 4
        )

        if selected:
            bg = "#fff3cd"
        elif index % 2 == 0:
            bg = "#f8f9f9"
        else:
            bg = "#ffffff"

        weight = "700" if selected else "500"

        html.append(
            '<div style="display:grid;'
            'grid-template-columns:110px '
            'minmax(140px,1fr) minmax(140px,1fr);'
            'gap:10px;align-items:center;'
            'min-width:450px;'
            f'background:{bg};'
            'border-radius:6px;'
            'padding:8px 4px">'
        )

        # Token名称和红绿表标签
        html.append(
            f'<div style="font-size:14px;'
            f'font-weight:{weight}">'
            f'{escape(token)}'

            '<div style="font-size:11px;'
            f'color:{visible_color}">'
            f'{flag if step >= 1 else "待划分"}'
            f'{" ★ 已采样" if selected else ""}'
            '</div></div>'
        )

        # 原始概率
        html.append(
            '<div style="display:flex;'
            'gap:7px;align-items:center">'
            + _bar(prob, visible_color)
            + f'<span style="min-width:42px;'
            f'font-size:12px">{prob:.3f}</span>'
            '</div>'
        )

        # 第4步开始展示调整后的概率
        if step >= 3:
            html.append(
                '<div style="display:flex;'
                'gap:7px;align-items:center">'
                + _bar(
                    updated[index],
                    visible_color
                )
                + f'<span style="min-width:42px;'
                f'font-size:12px">'
                f'{updated[index]:.3f}</span>'
                '</div>'
            )
        else:
            html.append(
                '<div style="color:#9aa3af;'
                'font-size:12px">'
                '第4步显示</div>'
            )

        html.append("</div>")

    html.append("</div>")

    # 第3步开始展示PG、r
    if step >= 2:

        html.extend([
            '<div style="display:flex;'
            'flex-wrap:wrap;gap:10px;'
            'margin-top:13px">',

            '<div style="flex:1;min-width:160px;'
            'background:#f3f7fa;'
            'padding:14px;border-radius:10px">',

            '<div style="font-size:12px;'
            'color:#667085">'
            '绿表累积概率 P_G</div>',

            f'<div style="font-size:25px;'
            f'font-weight:700">{pg:.3f}</div>'
            '</div>',

            '<div style="flex:1;min-width:160px;'
            'background:#f3f7fa;'
            'padding:14px;border-radius:10px">',

            '<div style="font-size:12px;'
            'color:#667085">'
            '自适应强度 r</div>',

            f'<div style="font-size:25px;'
            f'font-weight:700">{r:.3f}</div>'
            '</div>',
        ])

        # 第4步开始展示调整后绿表概率
        if step >= 3:
            html.extend([
                '<div style="flex:1;min-width:160px;'
                'background:#e8f7ee;'
                'padding:14px;border-radius:10px">',

                '<div style="font-size:12px;'
                'color:#176b46">'
                '调整后绿表概率 P̂_G</div>',

                f'<div style="font-size:25px;'
                f'font-weight:700">'
                f'{new_pg:.3f}</div>'
                '</div>',
            ])

        html.append("</div>")

        html.append(
            '<div style="font-size:13px;'
            'color:#475467;margin-top:10px">'
            '计算：r = min(exp(1.30 × P_G) − 1, 1 − ε)，'
            '当 P_G ≤ 0.15 时取 ε。'
            '</div>'
        )

    # 第5步展示模拟采样结果
    if step >= 4:
        html.append(
            '<div style="background:#f0f8f5;'
            'border:1px solid #f6d491;'
            'border-radius:10px;'
            'margin-top:14px;padding:14px">'

            '<strong>教学模拟采样结果：</strong>'
            f'下一Token为 <strong>{escape(chosen)}</strong>。'

            '点击更换场景，可以观察不同绿表划分'
            '对采样结果的影响。'

            '</div>'
        )

    # 方法说明
    html.append(
        '<div style="margin-top:14px;'
        'font-size:12px;line-height:1.7;'
        'color:#667085">'

        '说明：候选词和概率取自论文Figure 2；'
        '红绿划分为教学预设，采样使用固定随机种子。'
        '此处按论文公式（含r上界）计算，'
        '不是OPT的实际推理轨迹，'
        '也不代表官方代码的全部边界处理细节。'

        '</div></div>'
    )

    return "".join(html)


def move_step(name, step, direction):
    """上一步或下一步，返回步骤编号和HTML。"""

    next_step = max(
        0,
        min(
            4,
            int(round(float(step))) + int(direction)
        )
    )

    return (
        next_step,
        render_principle(name, next_step)
    )


if __name__ == "__main__":

    # 独立测试三个场景的全部五个步骤
    for name in SCENARIOS:

        for step in range(5):

            rendered = render_principle(
                name, step
            )

            assert "概率" in rendered
            assert "<div" in rendered

        _, pg, r, probs, _ = _measure(name)

        print(
            f"{name}: "
            f"P_G={pg:.3f}, "
            f"r={r:.3f}, "
            f"概率和={sum(probs):.6f}"
        )

    print("渲染与步骤测试通过。")
