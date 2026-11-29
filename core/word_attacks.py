"""Seeded English word edits for the local watermark robustness demo."""

import math
import random
import re
import unicodedata
from functools import lru_cache
from zipfile import BadZipFile


WORD_S = "Word-S"
WORD_D = "Word-D"
WORD_METHODS = {
    WORD_S: "Word-S · 随机同义词替换",
    WORD_D: "Word-D · 随机单词删除",
}
ENGLISH_WORD = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]+(?:['’\-][A-Za-z]+)*(?![A-Za-z0-9_])")
HORIZONTAL_SPACE = " \t"


class WordNetUnavailable(RuntimeError):
    """The Word-S dependency or its corpus is missing."""


def _load_wordnet():
    try:
        from nltk.corpus import wordnet
    except ImportError as exc:
        raise WordNetUnavailable(
            r"Word-S 需要 NLTK。请在演示目录运行 .\.venv\Scripts\python.exe -m pip install nltk==3.9.4。"
        ) from exc
    try:
        wordnet.ensure_loaded()
    except (LookupError, BadZipFile) as exc:
        raise WordNetUnavailable(
            "无法读取 WordNet 语料。请在演示目录运行 "
            r".\.venv\Scripts\python.exe -m nltk.downloader -f -d .\.venv\share\nltk_data wordnet"
            "，下载后再次执行 Word-S。"
        ) from exc
    return wordnet


def _english_words(text):
    # Allow adjacent CJK characters while excluding fragments of accented Latin words.
    for match in ENGLISH_WORD.finditer(text):
        left = text[match.start() - 1] if match.start() else ""
        right = text[match.end():match.end() + 1]
        if any(
            char and not char.isascii() and (
                unicodedata.name(char, "").startswith("LATIN ")
                or unicodedata.category(char).startswith("M")
            )
            for char in (left, right)
        ):
            continue
        yield match


@lru_cache(maxsize=4096)
def _synonyms(wordnet, lower):
    return sorted({
        lemma.name().lower()
        for synset in wordnet.synsets(lower)
        for lemma in synset.lemmas()
        if re.fullmatch(r"[A-Za-z]+", lemma.name())
        and lemma.name().lower() != lower
    })


def _substitute(wordnet, word, rng):
    if not (word.isalpha() and (word.islower() or word.isupper() or word.istitle())):
        return None
    candidates = _synonyms(wordnet, word.lower())
    if not candidates:
        return None
    substitute = rng.choice(candidates)
    if word.isupper():
        return substitute.upper()
    if word.istitle():
        return substitute.capitalize()
    return substitute


def _deletion_spans(text, edits):
    """Combine adjacent removals and consume whitespace at each edit seam."""
    blocks = []
    for edit in edits:
        start, end = edit["start"], edit["end"]
        if blocks:
            gap = text[blocks[-1][1]:start]
            if gap and not gap.strip(HORIZONTAL_SPACE):
                blocks[-1] = (blocks[-1][0], end)
                continue
        blocks.append((start, end))

    for start, end in blocks:
        left = start
        while left > 0 and text[left - 1] in HORIZONTAL_SPACE:
            left -= 1
        right = end
        while right < len(text) and text[right] in HORIZONTAL_SPACE:
            right += 1
        at_line_start = left == 0 or text[left - 1] in "\r\n"
        at_line_end = right == len(text) or text[right] in "\r\n"
        closes_phrase = right < len(text) and text[right] in ",.!?;:，。！？；：、)]}\"'”’»"
        if closes_phrase or at_line_end:
            yield (start if at_line_start else left), end
        else:
            yield start, right


def _splice(text, changes):
    parts = []
    cursor = 0
    for start, end, replacement in changes:
        parts.extend((text[cursor:start], replacement))
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


def apply_word_attack(text, method, rate, seed=42):
    """Return edited text, a report and original-text offsets for successful edits."""
    text = text or ""
    if method not in WORD_METHODS:
        raise ValueError(f"未知词级攻击类型：{method}")
    if not 0 < rate <= 1:
        raise ValueError("攻击比例必须在0到1之间。")

    matches = list(_english_words(text))
    rng = random.Random(int(seed))
    target = math.ceil(len(matches) * rate)
    selected = sorted(rng.sample(matches, target), key=lambda match: match.start())
    wordnet = _load_wordnet() if selected and method == WORD_S else None
    edits = []
    for match in selected:
        word = match.group()
        replacement = _substitute(wordnet, word, rng) if method == WORD_S else ""
        if replacement is not None:
            edits.append({
                "start": match.start(), "end": match.end(),
                "before": word, "after": replacement,
            })

    if method == WORD_D:
        changes = ((start, end, "") for start, end in _deletion_spans(text, edits))
    else:
        changes = ((edit["start"], edit["end"], edit["after"]) for edit in edits)
    edited = _splice(text, changes)
    actual = len(edits)
    ratio = actual / len(matches) if matches else None
    report = [
        f"攻击方法：{WORD_METHODS[method]}",
        f"英文单词数：{len(matches)}",
        f"设定比例：{rate:.0%}（抽取 {target} 个词）",
        f"实际{'替换' if method == WORD_S else '删除'}：{actual} 个词",
        f"实际修改比例：{ratio:.2%}" if ratio is not None else "实际修改比例：无英文单词",
        f"随机种子：{int(seed)}",
    ]
    if method == WORD_S:
        report.append(f"无合适候选而跳过：{target - actual} 个词")
    if edits:
        report.append("修改位置以原文字符索引表示，从 0 开始，右端不含。")
        for edit in edits:
            replacement = edit["after"] or "（删除）"
            report.append(f"[{edit['start']}, {edit['end']}) {edit['before']} → {replacement}")
        report.append("点击「检测水印」比较结果。")
    elif not text.strip():
        report.append("请先输入原始文本。")
    else:
        report.append("本次没有修改文本。")

    return edited, "\n".join(report), {
        "eligible_word_count": len(matches),
        "requested_edit_count": target,
        "actual_edit_count": actual,
        "actual_edit_ratio": ratio,
        "edits": edits,
    }
