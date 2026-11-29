
"""Character-level perturbation attacks for watermark demos."""

import math
import random
import re


# Latin characters and visually similar Unicode characters.
HOMOGLYPHS = {
    "a": "а", "c": "с", "e": "е", "i": "і",
    "o": "о", "p": "р", "x": "х", "y": "у",
    "A": "А", "B": "В", "C": "С", "E": "Е",
    "H": "Н", "K": "К", "M": "М", "O": "О",
    "P": "Р", "T": "Т", "X": "Х",
}


def is_eligible(word: str, method: str) -> bool:
    """Check whether a word can be modified."""

    if method == "同形字符替换":
        return any(char in HOMOGLYPHS for char in word)

    if method == "相邻字符交换":
        return any(
            word[i] != word[i + 1]
            for i in range(1, len(word) - 2)
        )

    if method == "字符删除":
        return len(word) >= 5

    raise ValueError(f"未知攻击类型：{method}")


def edit_word(
    word: str,
    method: str,
    rng: random.Random
) -> str:
    """Apply one character-level edit to a word."""

    if method == "同形字符替换":
        positions = [
            i for i, char in enumerate(word)
            if char in HOMOGLYPHS
        ]
        pos = rng.choice(positions)

        return (
            word[:pos]
            + HOMOGLYPHS[word[pos]]
            + word[pos + 1:]
        )

    if method == "相邻字符交换":
        positions = [
            i for i in range(1, len(word) - 2)
            if word[i] != word[i + 1]
        ]
        pos = rng.choice(positions)

        return (
            word[:pos]
            + word[pos + 1]
            + word[pos]
            + word[pos + 2:]
        )

    if method == "字符删除":
        # Keep the first and last characters unchanged.
        pos = rng.randrange(1, len(word) - 1)

        return word[:pos] + word[pos + 1:]

    raise ValueError(f"未知攻击类型：{method}")


def apply_character_attack(
    text: str,
    method: str,
    rate: float,
    seed: int = 42,
    *,
    include_details: bool = False,
):
    """Return attacked text and an attack operation report."""

    def result(edited, report, eligible, edits):
        if include_details:
            return edited, report, {
                "eligible_word_count": eligible,
                "actual_edit_count": len(edits),
                "actual_edit_ratio": len(edits) / eligible if eligible else 0.0,
                "edits": edits,
            }
        return edited, report

    if not text or not text.strip():
        return result("", "请先输入原始文本。", 0, [])

    if not 0 < rate <= 1:
        raise ValueError("攻击比例必须在0到1之间。")

    rng = random.Random(int(seed))

    # V1 targets English words containing at least 4 letters.
    matches = [
        match
        for match in re.finditer(r"\b[A-Za-z]{4,}\b", text)
        if is_eligible(match.group(), method)
    ]

    if not matches:
        return result(text, "没有找到适合该攻击的英文单词，文本未改变。", 0, [])

    # Number of eligible words to modify.
    count = min(
        len(matches),
        max(1, math.ceil(len(matches) * rate))
    )

    selected = rng.sample(matches, count)

    attacked_text = text
    changes = []

    # Reverse order prevents index shifts after editing.
    for match in sorted(
        selected,
        key=lambda item: item.start(),
        reverse=True
    ):
        original_word = match.group()

        modified_word = edit_word(
            original_word, method, rng
        )

        attacked_text = (
            attacked_text[:match.start()]
            + modified_word
            + attacked_text[match.end():]
        )

        changes.append({"start": match.start(), "end": match.end(),
                        "before": original_word, "after": modified_word})

    examples = "；".join(
        f"{edit['before']} → {edit['after']}"
        for edit in changes[:3]
    )

    report = (
        f"攻击方法：{method}\n"
        f"符合条件的英文单词：{len(matches)}\n"
        f"修改单词数：{count}\n"
        f"实际修改比例：{count / len(matches):.2%}\n"
        f"随机种子：{int(seed)}\n"
        f"修改示例：{examples}\n\n"
        "已生成攻击文本，请点击「检测水印」比较结果。"
    )

    return result(attacked_text, report, len(matches), changes)
