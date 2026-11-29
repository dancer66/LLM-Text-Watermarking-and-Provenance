"""Token-aware truncation and mixing of user-provided text."""

import regex


TRUNCATE = "文本截断"
MIX = "文本混合"
KEEP_FRONT = "保留前部"
KEEP_BACK = "保留后部"
CONCAT = "拼接"
INSERT = "插入"
A_FIRST = "A → B"
B_FIRST = "B → A"
UNKNOWN_B = "来源未知（用户提供）"

# Demo policy for interpreting short truncations, separate from the detector threshold.
MIN_TRUNCATION_SCORED_TOKENS = 50
TRUNCATION_SHORT = (
    f"截断后少于 {MIN_TRUNCATION_SCORED_TOKENS} 个评分 Token，"
    "检测分数仅供参考，本次不计入正式 ASR。"
)
GRAPHEME = regex.compile(r"\X")
LATIN_OR_DIGIT = regex.compile(r"[\p{Script=Latin}\p{Nd}]")
SEPARATOR = "\n\n"


def _offsets(tokenizer, text):
    return tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]


def _cuts(text, offsets, keep_front, target):
    """Find nearby token boundaries that preserve graphemes and Latin words."""
    boundaries = {match.end() for match in GRAPHEME.finditer(text)}
    candidates = {len(text) if keep_front else 0: len(offsets)}
    for index, (start, end) in enumerate(offsets):
        cut = end if keep_front else start
        if cut not in boundaries or not 0 < cut < len(text):
            continue
        if LATIN_OR_DIGIT.fullmatch(text[cut - 1]) and LATIN_OR_DIGIT.fullmatch(text[cut]):
            continue
        # Byte-level tokens may share the same character range.
        approximate = index + 1 if keep_front else len(offsets) - index
        candidates[cut] = max(candidates.get(cut, 0), approximate)
    return sorted(candidates, key=lambda cut: abs(candidates[cut] - target))[:16]


def _nearest_cut(tokenizer, text, offsets, keep_front, target, *, include_empty=False):
    cuts = _cuts(text, offsets, keep_front, target)
    if include_empty:
        cuts.append(0 if keep_front else len(text))
    measured = []
    for cut in cuts:
        retained = text[:cut] if keep_front else text[cut:]
        if not include_empty and not retained.strip():
            continue
        count = len(_offsets(tokenizer, retained))
        measured.append((abs(count - target), count > target, count, cut, retained))
    return min(measured)[2:]


def truncate_text(tokenizer, text, direction, ratio, prefix_length):
    text = text or ""
    if not text.strip():
        return text, "请先输入待截断的原始文本。", None
    if direction not in (KEEP_FRONT, KEEP_BACK) or not 0 < ratio < 1:
        raise ValueError("请指定截断方向和 0% 至 100% 之间的保留比例。")

    offsets = _offsets(tokenizer, text)
    target = ratio * len(offsets)
    count, cut, retained = _nearest_cut(tokenizer, text, offsets, direction == KEEP_FRONT, target)
    actual = count / len(offsets)
    short = count - prefix_length < MIN_TRUNCATION_SCORED_TOKENS
    details = {
        "direction": direction,
        "target_retention_ratio": ratio,
        "before_tokens": len(offsets),
        "after_tokens": count,
        "retained_token_ratio": actual,
        "cut_char_offset": cut,
        "short_sample": short,
    }
    report = (
        f"截断方向：{direction}\n"
        f"设定保留比例：{ratio:.0%}\n"
        f"Token 数量：{len(offsets)} → {count}（截断后重新分词）\n"
        f"实际保留比例：{actual:.2%}\n"
        f"截断位置：原文第 {cut} 个字符之后。"
    )
    if retained == text:
        report += "\n在可读边界上未找到更接近目标的截断结果，文本保持原样。"
    if short:
        report += "\n" + TRUNCATION_SHORT
    return retained, report, details


def _assemble(left, excerpt, right):
    start = left + (SEPARATOR if left else "")
    end = SEPARATOR + right if right else ""
    return start + excerpt + end, len(start)


def mix_text(tokenizer, text_a, text_b, source_b, mode, order, position_ratio, ratio):
    text_a = text_a or ""
    text_b = text_b or ""
    if not text_a.strip() or not text_b.strip():
        return text_a, "文本混合需要同时填写原始文本 A 和文本 B。", None
    if mode not in (CONCAT, INSERT) or not 0 < ratio < 1:
        raise ValueError("请指定混合方式和 0% 至 100% 之间的文本 B 占比。")
    if mode == CONCAT and order not in (A_FIRST, B_FIRST):
        raise ValueError("请选择 A → B 或 B → A 的拼接顺序。")
    if mode == INSERT and not 0 <= position_ratio <= 1:
        raise ValueError("插入位置必须介于原文的 0% 和 100% 之间。")

    offsets_a = _offsets(tokenizer, text_a)
    offsets_b = _offsets(tokenizer, text_b)
    if mode == CONCAT:
        position = len(text_a) if order == A_FIRST else 0
        left_tokens = len(offsets_a) if position else 0
    elif position_ratio in (0, 1):
        position = len(text_a) if position_ratio == 1 else 0
        left_tokens = len(offsets_a) if position else 0
    else:
        left_tokens, position, _ = _nearest_cut(
            tokenizer, text_a, offsets_a, True, position_ratio * len(offsets_a), include_empty=True,
        )
    left, right = text_a[:position], text_a[position:]
    separator_tokens = len(_offsets(tokenizer, SEPARATOR)) * (bool(left) + bool(right))
    target = ratio * (len(offsets_a) + separator_tokens) / (1 - ratio)

    measured = []
    for cut in _cuts(text_b, offsets_b, True, target):
        excerpt = text_b[:cut]
        if not excerpt.strip():
            continue
        mixed, start = _assemble(left, excerpt, right)
        offsets = _offsets(tokenizer, mixed)
        end = start + len(excerpt)
        # Attribute any token covering a character of B to B. Delimiter-only tokens
        # contribute to the total but not the B count.
        b_count = sum(token_end > start and token_start < end for token_start, token_end in offsets)
        actual = b_count / len(offsets)
        measured.append((abs(actual - ratio), actual > ratio, len(offsets), b_count, cut, start, mixed))
    _, _, total, b_count, used_chars, b_start, mixed = min(measured)
    actual = b_count / total
    source = (source_b or "").strip() or UNKNOWN_B
    details = {
        "mode": mode,
        "order": order if mode == CONCAT else None,
        "target_insert_position_ratio": position_ratio if mode == INSERT else None,
        "a_char_offset": position,
        "a_prefix_tokens": left_tokens,
        "a_input_tokens": len(offsets_a),
        "b_input_tokens": len(offsets_b),
        "b_start_in_output": b_start,
        "b_chars_used": used_chars,
        "b_source": source,
        "target_b_token_ratio": ratio,
        "b_tokens_in_output": b_count,
        "output_tokens": total,
        "actual_b_token_ratio": actual,
    }
    position_info = (
        f"拼接顺序：{order}" if mode == CONCAT else
        f"插入位置：A 的 {position_ratio:.0%} 附近，实际在原文第 {position} 个字符之后"
        f"（前方 {left_tokens}/{len(offsets_a)} 个 Token）"
    )
    report = (
        f"混合方式：{mode}\n{position_info}\n"
        f"文本 B 来源：{source}\n"
        f"目标 B 占比：{ratio:.0%}\n"
        f"实际 B 占比：{actual:.2%}（{b_count}/{total} 个 Token，按混合结果重新分词）"
    )
    if round(actual, 4) != round(ratio, 4):
        report += "\n实际比例受 B 长度和可用分词边界限制。"
    return mixed, report, details
