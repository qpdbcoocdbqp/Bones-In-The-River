import pytest

from factcheck.module.app.dates import period, published


@pytest.mark.parametrize(
    ("text", "title", "date"),
    [
        ("# CoreWeave\n\n11-Aug-2026 · Q2 2026 Earnings Call", "", "2026-08-11"),
        ("Conference 2026 September 8, 2026 4:45 PM EDT", "", "2026-09-08"),
        (
            "---\nsource: x/a-2026-10-16/\npublished: 2026-10-17\ncreated: 2026-11-24",
            "2026 年 10 月 16 日",
            "2026-10-17",
        ),
        ("Aug. 05, 2026 (NEWSWIRE)", "", "2026-08-05"),
        ("published: 2026-01-02T10:00:00Z", "", "2026-01-02"),
        ("No date here.", "Dylan Field，2026 年 9 月", "2026-09"),
        ("No date here.", "Hard Fork Live 2026", "2026"),
        ("No date here.", "An interview", ""),
        ("He wrote " + "a long message " * 20 + "on August 5, 2019.", "", ""),
    ],
)
def test_published(text, title, date):
    assert published(text, title) == date


@pytest.mark.parametrize(
    ("expression", "as_of", "expected"),
    [
        ("Q3", "2026-08-11", "2026-Q3"),
        ("second quarter of 2025", "2026-08-11", "2025-Q2"),
        ("Q4 of last year", "2026-08-11", "2025-Q4"),
        ("the second half of the year", "2026-08-11", "2026-H2"),
        ("back half of next year", "2026-08-11", "2027-H2"),
        ("by the end of 2027", "", "2027"),
        ("next year", "2026", "2027"),
        ("three years ago", "2026-09", "2023"),
        ("a year from now", "2026-09", "2027"),
        ("next year", "", ""),
        ("Q3", "", ""),
        ("Q3 and Q4", "2026-08-11", ""),
        ("first and second quarter", "2026-08-11", ""),
        ("first half and second half", "2026-08-11", ""),
        ("between 2026 and 2028", "2026-08-11", ""),
        ("three to five years from now", "2026-08-11", ""),
        ("fourth quarter", "2026-02-10", "2026-Q4"),
        ("this quarter", "2026-08-11", ""),
        ("two weeks ago", "2026-08-11", ""),
        ("", "2026-08-11", ""),
    ],
)
def test_period(expression, as_of, expected):
    assert period(expression, as_of) == expected


@pytest.mark.parametrize(
    ("expression", "as_of", "expected"),
    [
        ("fourth quarter", "2026-02-10", "2025-Q4"),
        ("Q2", "2026-08-11", "2026-Q2"),
        ("Q3", "2026-08-11", "2026-Q3"),
        ("Q4 2026", "2026-02-10", "2026-Q4"),
    ],
)
def test_what_has_happened_is_not_in_the_future(expression, as_of, expected):
    assert period(expression, as_of, past=True) == expected
