"""When a reference was published, and which period a time expression in it means."""

from __future__ import annotations

import re

_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_MONTH = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_HEADER_CHARS = 1500
_HEADER_LINE = 160  # a longer line is running text, where a date may be about anything

_DATES = (  # pattern, positions of year, month, day
    (re.compile(r"\b(20\d\d)-(\d\d)-(\d\d)(?!\d)"), (1, 2, 3)),
    (re.compile(rf"\b(\d{{1,2}})[- ]{_MONTH}[- ](20\d\d)\b", re.I), (3, 2, 1)),
    (re.compile(rf"\b{_MONTH} (\d{{1,2}}),? (20\d\d)\b", re.I), (3, 1, 2)),
    (re.compile(r"(20\d\d) ?年 ?(\d{1,2}) ?月(?: ?(\d{1,2}) ?日)?"), (1, 2, 3)),
)
_YEAR = re.compile(r"(?<!\d)(20\d\d)(?!\d)")


def _date(text: str) -> str:
    found = [(m.start(), m, order) for p, order in _DATES for m in p.finditer(text)]
    if not found:
        return ""
    _, match, (year, month, day) = min(found, key=lambda f: f[0])
    name = match[month]
    number = int(name) if name.isdigit() else _MONTHS.index(name[:3].lower()) + 1
    return f"{match[year]}-{number:02d}" + (f"-{int(match[day]):02d}" if match[day] else "")


def published(text: str, title: str = "") -> str:
    """ "YYYY-MM-DD", "YYYY-MM" or "YYYY" from the heading lines of a document or else its title;
    "" if neither says."""
    lines = text[:_HEADER_CHARS].splitlines()
    lines.sort(key=lambda line: not line.startswith("published:"))  # before a date in the URL
    for line in lines:
        if len(line) <= _HEADER_LINE and (date := _date(line)):
            return date
    if date := _date(title):
        return date
    year = _YEAR.search(title)
    return year[1] if year else ""


_NUMBERS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
_ORDINALS = ("first", "second", "third", "fourth")
_YEAR_IN = r"(?: (?:of |fiscal )*(20\d\d))?"
_QUARTER = re.compile(rf"\b(?:q([1-4])|({'|'.join(_ORDINALS)}) quarter){_YEAR_IN}\b", re.I)
_HALF = re.compile(rf"\b(first|second|back) half(?: of)?(?: (?:the|this) year)?{_YEAR_IN}\b", re.I)
_NEXT_YEAR = re.compile(r"\b(this|last|next) year\b", re.I)
_YEARS_AWAY = re.compile(rf"\b(a|\d{{1,2}}|{'|'.join(_NUMBERS)}) years? (ago|from now)\b", re.I)
_PART = re.compile(rf"\b(?:q[1-4]|back|{'|'.join(_ORDINALS)})\b", re.I)
_LISTED = re.compile(r"(?:\b(?:to|or|and)|-) ?$", re.I)


def period(expression: str, as_of: str, *, past: bool = False) -> str:
    """ "2026", "2026-Q3" or "2026-H2"; "" when the words do not settle it or name several
    periods. "This quarter" never does: on an earnings call it may be the one reported or the one
    under way. `past`: it has happened, so "the fourth quarter" said in February is last year's."""
    said = int(as_of[:4]) if as_of else None
    years = set(_YEAR.findall(expression))
    if len(years) > 1 or len({p.lower() for p in _PART.findall(expression)}) > 1:
        return ""
    year = None
    if relative := _NEXT_YEAR.search(expression):
        year = said and said + {"last": -1, "this": 0, "next": 1}[relative[1].lower()]
    elif years:
        year = int(years.pop())
    for pattern, sign, months in ((_QUARTER, "Q", 3), (_HALF, "H", 6)):
        if part := pattern.search(expression):
            word = next(g for g in part.groups()[:-1] if g).lower()
            number = (
                int(word)
                if word.isdigit()
                else {"back": 2}.get(word) or (_ORDINALS.index(word) + 1)
            )
            if year is None and said:
                month = int(as_of[5:7] or 12)
                year = said - (past and (number - 1) * months + 1 > month)
            return f"{year}-{sign}{number}" if year else ""
    if year:
        return str(year)
    away = _YEARS_AWAY.search(expression)
    if said and away and not _LISTED.search(expression[: away.start()]):
        word = away[1].lower()
        count = int(word) if word.isdigit() else 1 if word == "a" else _NUMBERS.index(word) + 1
        return str(said - count if away[2].lower() == "ago" else said + count)
    return ""
