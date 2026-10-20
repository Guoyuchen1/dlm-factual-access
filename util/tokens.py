"""Token-level helpers shared by all experiments (no special tokens anywhere)."""


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def find_span(tokenizer, ids, text):
    """[start, end) of ``text`` inside ``ids``; tries ``text`` then ``" " + text``."""
    for s in (text, " " + text):
        sub = encode(tokenizer, s)
        if not sub:
            continue
        for i in range(len(ids) - len(sub) + 1):
            if ids[i:i + len(sub)] == sub:
                return (i, i + len(sub))
    return None


def find_span_robust(tokenizer, ids, text):
    """``find_span`` that falls back to the longest contiguous word sub-span of ``text``."""
    span = find_span(tokenizer, ids, text)
    if span is not None:
        return span
    words = (text or "").split()
    for n in range(len(words), 0, -1):
        for st in range(len(words) - n + 1):
            span = find_span(tokenizer, ids, " ".join(words[st:st + n]))
            if span is not None:
                return span
    return None


def first_token_id(tokenizer, text):
    """First token of ``text`` as a continuation (leading-space form preferred)."""
    for s in (" " + text, text):
        ids = encode(tokenizer, s)
        if ids:
            return ids[0]
    return None


def encode_target(tokenizer, text):
    """All tokens of ``text`` as a continuation (leading-space form preferred)."""
    if not text:
        return []
    return encode(tokenizer, " " + text) or encode(tokenizer, text)


def pick_position(span, n_tokens, mode="last"):
    """Write/read position inside a span: first / mean / last token.

    Falls back to the last prompt token when the span was not found.
    """
    if span is None:
        return n_tokens - 1
    start, end = span
    if mode == "first":
        return start
    if mode == "mean":
        return (start + end - 1) // 2
    return end - 1
