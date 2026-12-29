from __future__ import annotations

import itertools
import re
import unicodedata
from collections.abc import Iterator, Sequence
from functools import lru_cache

from factcheck.module.models import Block, Sentence

MIN_QUOTE_CHARS = 12  # a normalized quote shorter than this is too short to prove anything

_LINK_TARGET = re.compile(r"\]\([^)\n]*\)")  # the (url) part of a Markdown link
_MD_LINK = re.compile(r"\[([^\]]*)\]\([^)\n]*\)")
_TAG = re.compile(r"\[[^\]\n]{1,30}\]")  # tags in captions such as [music], [applause]
_HR = re.compile(r"-{3,}|\*{3,}|_{3,}")
_HEADING = re.compile(r"\s{0,3}#{1,6}\s+\S")
_PLACEHOLDER = re.compile(r"\x00(\d+)\x00")
# sentence = non-greedy text + terminator (CJK/Latin punctuation plus closing quotes/brackets, or
# "period + space + capital", or end of string)
_SENTENCE = re.compile(
    r".+?(?:[。！？!?]+[」』”’）)】\"']*|\.(?=\s+[A-Z])|$)",
    re.DOTALL,
)


def plain(text: str) -> str:
    """Remove Markdown link syntax, keeping the link text; collapse whitespace."""
    return " ".join(_MD_LINK.sub(r"\1", text).split())


def split_sentences(paragraph: str) -> list[str]:
    """Rule-based sentence splitting. Link (url) parts are masked first so a ? inside a URL is not
    taken as a sentence end.

    Known limitation: a Latin abbreviation followed by a capital letter (e.g. "e.g. Apple") is split
    wrongly.
    """
    stash: list[str] = []

    def hide(match: re.Match[str]) -> str:
        stash.append(match.group(0))
        return f"\x00{len(stash) - 1}\x00"

    masked = _LINK_TARGET.sub(hide, paragraph)
    parts = (m.group(0).strip() for m in _SENTENCE.finditer(masked))
    return [_PLACEHOLDER.sub(lambda m: stash[int(m.group(1))], p) for p in parts if p]


def parse_body(body: str) -> list[Block]:
    """Body -> blocks. Headings and rules are kept as-is (verbatim); the rest are paragraphs split
    into sentences."""
    blocks: list[Block] = []
    paragraph_no = 0
    for kind, text in _blocks(body):
        if kind == "verbatim":
            blocks.append(Block(kind="verbatim", text=text))
            continue
        paragraph_no += 1
        parts = split_sentences(text)
        sentences = [
            Sentence(
                id=f"p{paragraph_no}s{n}",
                text=s,
                claim=plain(s),
                context=plain(parts[n - 2]) if n > 1 else "",
            )
            for n, s in enumerate(parts, start=1)
        ]
        blocks.append(Block(kind="paragraph", text=text, sentences=sentences))
    return blocks


def _blocks(body: str) -> Iterator[tuple[str, str]]:
    """Split into blocks on blank lines, then extract heading lines (`# Title`, space required
    after #) and rules as separate verbatim blocks.

    If body text follows a heading with no blank line, that text is still a paragraph and is not
    swallowed by the heading; `#hashtag` is not a heading.
    """
    for raw in re.split(r"\n\s*\n", body.strip()):
        paragraph: list[str] = []
        for line in raw.splitlines():
            if _HEADING.match(line) or _HR.fullmatch(line.strip()):
                if paragraph:
                    yield "paragraph", "\n".join(paragraph).strip()
                    paragraph = []
                yield "verbatim", line.strip()
            else:
                paragraph.append(line)
        if "".join(paragraph).strip():
            yield "paragraph", "\n".join(paragraph).strip()


_NOTHING = {"", "none", "nothing", "n/a", "na", "null", "無", "没有", "沒有", "無缺漏", "沒有缺漏"}


def means_nothing(text: str) -> bool:
    """Field values with which the model says "nothing", e.g. "none" or "無"."""
    return text.strip().strip("。.!！\"'「」 ").casefold() in _NOTHING


def chunk_spans(text: str, max_chars: int, overlap: int) -> list[tuple[int, int]]:
    """Split long text into (start, end) ranges; a single range if within max_chars. Prefers
    breaking at whitespace."""
    if overlap >= max_chars // 2:
        raise ValueError("overlap must be less than half of max_chars")
    if len(text) <= max_chars:
        return [(0, len(text))]
    spans: list[tuple[int, int]] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            cut = text.rfind(" ", start + max_chars // 2, end)
            if cut > start:
                end = cut
        spans.append((start, end))
        if end >= len(text):
            break
        start = end - overlap
    return spans


@lru_cache(maxsize=8)
def _fold(text: str) -> tuple[str, tuple[int, ...]]:
    """Normalize: NFKC, casefold, keep only alphanumerics, collapse whitespace to one space, skip
    [tag]s.

    Returns (normalized string, original-text index of each normalized character), so the quote
    range can be restored.
    """
    skipped = {i for m in _TAG.finditer(text) for i in range(m.start(), m.end())}
    chars: list[str] = []
    index: list[int] = []
    pending_space = False
    for i, original in enumerate(text):
        if i in skipped:
            pending_space = True
            continue
        for c in unicodedata.normalize("NFKC", original).casefold():
            if c in "'’":  # contractions (don't / dont) count as one word, not a separator
                continue
            if c.isalnum():
                if pending_space and chars:
                    chars.append(" ")
                    index.append(i)
                chars.append(c)
                index.append(i)
                pending_space = False
            else:
                pending_space = True
    return "".join(chars), tuple(index)


def appears_in(fragment: str, text: str, min_chars: int = 6) -> bool:
    """Whether `fragment` occurs in `text`, ignoring case, punctuation and whitespace. A fragment
    shorter than `min_chars` (normalized) proves nothing and never counts."""
    folded = _fold(fragment)[0]
    return len(folded) >= min_chars and folded in _fold(text)[0]


_GRAM = 12  # characters of a normalized quote used as an anchor
_DRIFT = 15  # anchors whose offsets differ by at most this much belong to the same passage


def locate_quote_fuzzy(quote: str, text: str, min_share: float = 0.6) -> tuple[int, int] | None:
    """Where a quote that is NOT verbatim (a word dropped or changed, a stutter smoothed away) most
    likely comes from: every 12-character piece of the quote votes for the place it occurs in
    `text`; the densest place wins if at least `min_share` of the pieces agree on it and no
    other place does. Returns the range in the original text (so the caller can quote the source's
    own words), or None if the quote has no single clear origin."""
    folded_quote, _ = _fold(quote)
    folded_text, index = _fold(text)
    if len(folded_quote) < max(MIN_QUOTE_CHARS, 2 * _GRAM):
        return None
    positions: dict[str, list[int]] = {}
    for i in range(len(folded_text) - _GRAM + 1):
        positions.setdefault(folded_text[i : i + _GRAM], []).append(i)
    pairs: list[tuple[int, int]] = []  # (text position - quote position, text position)
    anchors = len(folded_quote) - _GRAM + 1
    for q in range(anchors):
        pairs.extend((t - q, t) for t in positions.get(folded_quote[q : q + _GRAM], ()))
    if not pairs:
        return None
    pairs.sort()
    clusters: list[list[int]] = [
        [pairs[0][1]]
    ]  # text positions of anchors on (nearly) one diagonal
    for (previous, _), (diagonal, t) in itertools.pairwise(pairs):
        if diagonal - previous > _DRIFT:
            clusters.append([])
        clusters[-1].append(t)
    clusters.sort(key=len, reverse=True)
    if len(clusters[0]) < min_share * anchors:
        return None
    if len(clusters) > 1 and len(clusters[1]) >= min_share * anchors:
        return None  # the same words occur in two places: cannot tell which one was meant
    start, end = min(clusters[0]), max(clusters[0]) + _GRAM
    if end - start > 1.6 * len(folded_quote) + _DRIFT:
        return None
    return index[start], index[end - 1] + 1


def locate_quote(quote: str, text: str) -> tuple[int, int] | None:
    """Find the quote in text (ignoring case, punctuation, whitespace differences) and return the
    character range in the original.

    Returns None if not found, too short, or found multiple times in text (cannot tell which one).
    """
    found = _exact_spans(quote, text)
    return found[0] if len(found) == 1 else None


def _exact_spans(quote: str, text: str) -> list[tuple[int, int]]:
    """Every place the quote occurs, compared as in `locate_quote`; none if it is too short."""
    folded_quote, _ = _fold(quote)
    if len(folded_quote) < MIN_QUOTE_CHARS:
        return []
    folded_text, index = _fold(text)
    found: list[tuple[int, int]] = []
    pos = folded_text.find(folded_quote)
    while pos >= 0:
        found.append((index[pos], index[pos + len(folded_quote) - 1] + 1))
        pos = folded_text.find(folded_quote, pos + 1)
    return found


def locate_in_excerpts(
    quote: str, text: str, excerpts: Sequence[tuple[int, int]]
) -> tuple[int, int] | None:
    """Range in `text` of a quote that lies inside one of the excerpts (ranges of `text`). A
    verbatim match in any excerpt beats a fuzzy one in another. None if it is in none of them, or
    if several places match equally well (cannot tell which one was meant)."""
    exact = [(a + s, a + e) for a, b in excerpts for s, e in _exact_spans(quote, text[a:b])]
    if exact:
        return exact[0] if len(exact) == 1 else None
    close = [(a, locate_quote_fuzzy(quote, text[a:b])) for a, b in excerpts]
    found = [(a + span[0], a + span[1]) for a, span in close if span is not None]
    return found[0] if len(found) == 1 else None


# --- numbers: a figure in a statement has to be in its quote (LABELING.md: "every number") ---

_MAGNITUDE = {
    "萬億": 1e12,
    "千萬": 1e7,
    "百萬": 1e6,
    "兆": 1e12,
    "億": 1e8,
    "萬": 1e4,
    "千": 1e3,
    "trillion": 1e12,
    "billion": 1e9,
    "million": 1e6,
    "thousand": 1e3,
    "bn": 1e9,
}
_WORD_NUMBER = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "ten": 10}
_NUMBER = re.compile(
    r"(?<![A-Za-z0-9_.,])(\d[\d,]*(?:\.\d+)?)\s*(%|％|percent\b|萬億|千萬|百萬|兆|億|萬|千|trillion|billion|million|thousand|bn)?",
    re.IGNORECASE,
)
_WORD_QUANTITY = re.compile(
    r"\b(a|an|one|two|three|four|five|ten)\s+(trillion|billion|million|thousand)\b",
    re.IGNORECASE,
)
_NUMBER_TOLERANCE = 0.001  # 1,037 億 and 1,042 億 are different figures


def figures(text: str) -> set[tuple[bool, float]]:
    """(is a percentage, value) of every figure worth checking: percentages, amounts with a
    magnitude word (億, billion, ...), and plain numbers that are not years or small counts."""
    found: set[tuple[bool, float]] = set()
    for match in _NUMBER.finditer(text):
        digits, unit = match.group(1), (match.group(2) or "").lower()
        value = float(digits.replace(",", ""))
        if unit in ("%", "％", "percent"):
            found.add((True, value))
        elif unit:
            found.add((False, value * _MAGNITUDE[unit]))
        elif "," in digits or "." in digits or value >= 1000:
            if "," not in digits and "." not in digits and 1900 <= value <= 2099:
                continue  # a year: the document's own date is implied
            found.add((False, value))
    for match in _WORD_QUANTITY.finditer(text):
        found.add(
            (False, _WORD_NUMBER[match.group(1).lower()] * _MAGNITUDE[match.group(2).lower()])
        )
    return found


def missing_figures(statement: str, quote: str) -> list[str]:
    """Figures of the statement that no figure of the quote matches (within 0.1%)."""
    available = figures(quote)
    missing: list[str] = []
    for is_percent, value in sorted(figures(statement)):
        if not any(
            p == is_percent and abs(v - value) <= _NUMBER_TOLERANCE * max(abs(value), 1e-9)
            for p, v in available
        ):
            shown = f"{value:,.0f}" if value >= 1000 else f"{value:g}"
            missing.append(f"{shown}{'%' if is_percent else ''}")
    return missing


_CLOSERS = "\"'”’)\\]」』）】"
# A unit ends after a sentence end plus its closing quotes/brackets (kept in the unit): a Latin end
# only before whitespace (not "3.5" or "e.g.x"), a CJK end anywhere (CJK text has no spaces).
# A line break also ends a unit.
_UNIT_END = re.compile(rf"[.!?][{_CLOSERS}]*(?=\s)|[。！？][{_CLOSERS}]*|\n")
# where an over-long unit is cut: after a space or CJK clause punctuation
_SOFT_BREAK = re.compile(r"[ \t，、；：,;:]")


def unit_spans(text: str, max_chars: int = 300) -> list[tuple[int, int]]:
    """Cut `text` into sentence-sized units: (start, end) offsets, in order, that never overlap,
    never start or end with whitespace, and are verbatim slices of `text`. Auto-generated captions
    have no punctuation, so a unit longer than `max_chars` is cut at the last space or CJK comma
    in its second half (hard cut at `max_chars` if there is none)."""
    spans: list[tuple[int, int]] = []

    def keep(start: int, end: int) -> None:
        piece = text[start:end]
        if piece.strip():  # trimmed, so never empty or inverted
            spans.append(
                (start + len(piece) - len(piece.lstrip()), end - len(piece) + len(piece.rstrip()))
            )

    def add(start: int, end: int) -> None:
        while end - start > max_chars:
            window = text[start + max_chars // 2 : start + max_chars]
            breaks = list(_SOFT_BREAK.finditer(window))
            cut = start + max_chars // 2 + breaks[-1].end() if breaks else start + max_chars
            keep(start, cut)
            start = cut
        keep(start, end)

    start = 0
    for match in _UNIT_END.finditer(text):
        end = match.start() if match.group() == "\n" else match.end()
        add(start, end)
        start = match.end()
    add(start, len(text))
    return spans
