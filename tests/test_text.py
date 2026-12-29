from itertools import pairwise

import pytest

from factcheck.module.app.text import (
    chunk_spans,
    locate_in_excerpts,
    locate_quote,
    parse_body,
    plain,
    split_sentences,
)


def test_split_sentences_chinese_keeps_decimals_and_percent():
    text = "Shopify 向商家收取約 3.5% 的手續費。這是真的嗎？是的！"
    assert split_sentences(text) == [
        "Shopify 向商家收取約 3.5% 的手續費。",
        "這是真的嗎？",
        "是的！",
    ]


def test_split_sentences_keeps_closing_quote_with_sentence():
    assert split_sentences("他說：「好。」然後離開。") == ["他說：「好。」", "然後離開。"]


def test_split_sentences_does_not_split_inside_link_url():
    text = "請看[影片](https://youtu.be/watch?v=abc)。下一句。"
    assert split_sentences(text) == ["請看[影片](https://youtu.be/watch?v=abc)。", "下一句。"]


def test_split_sentences_english_period_before_capital():
    assert split_sentences("It rose 3.5 percent. Then it fell.") == [
        "It rose 3.5 percent.",
        "Then it fell.",
    ]


def test_split_sentences_trailing_text_without_terminator():
    assert split_sentences("第一句。沒有句號的尾巴") == ["第一句。", "沒有句號的尾巴"]


def test_plain_strips_markdown_link_syntax():
    assert plain("見[之前的分析](https://x.test/a)了嗎") == "見之前的分析了嗎"


def test_parse_body_blocks_and_ids():
    body = "## 標題\n\n第一段第一句。第一段第二句。\n\n---\n\n第二段。"
    blocks = parse_body(body)
    assert [b.kind for b in blocks] == ["verbatim", "paragraph", "verbatim", "paragraph"]
    assert [s.id for b in blocks for s in b.sentences] == ["p1s1", "p1s2", "p2s1"]


def test_chunk_spans_short_text_is_single_chunk():
    assert chunk_spans("abc", 10, 2) == [(0, 3)]


def test_chunk_spans_covers_text_with_overlap_and_prefers_spaces():
    text = " ".join(["word"] * 40)  # 199 字元
    spans = chunk_spans(text, 60, 10)
    assert spans[0][0] == 0
    assert spans[-1][1] == len(text)
    for (_, prev_end), (next_start, _) in pairwise(spans):
        assert next_start < prev_end  # 有重疊
    assert all(end - start <= 60 for start, end in spans)
    assert all(text[end] == " " for _, end in spans[:-1])  # 在空白處斷開


def test_chunk_spans_rejects_large_overlap():
    with pytest.raises(ValueError):
        chunk_spans("x" * 100, 20, 10)


def test_locate_quote_ignores_case_punctuation_and_tags():
    source = "So, uh [music] the thing is: we don't control the entry point. It's fine."
    span = locate_quote("The thing is we dont control the entry point", source)
    assert span is not None
    assert source[span[0] : span[1]] == "the thing is: we don't control the entry point"


def test_locate_quote_not_found_and_too_short():
    assert (
        locate_quote("this sentence is not in the source at all", "something else entirely") is None
    )
    assert locate_quote("short", "short text here") is None


def test_means_nothing():
    from factcheck.module.app.text import means_nothing

    assert all(means_nothing(v) for v in ("", " none ", "None.", "N/A", "無", "沒有。"))
    assert not means_nothing("沒有提到品牌")


def test_heading_followed_directly_by_body_text_does_not_swallow_the_body():
    """審查發現：標題後面沒有空行就接正文時，整塊被當成標題而不驗證。"""
    blocks = parse_body("## 營收\n本季營收成長 20%。\n\n另一段。")
    assert [(b.kind, b.text) for b in blocks] == [
        ("verbatim", "## 營收"),
        ("paragraph", "本季營收成長 20%。"),
        ("paragraph", "另一段。"),
    ]
    assert [s.id for b in blocks for s in b.sentences] == ["p1s1", "p2s1"]


def test_hashtag_without_space_is_not_a_heading():
    blocks = parse_body("#hashtag 開頭的句子。")
    assert blocks[0].kind == "paragraph"


def test_paragraph_text_before_a_heading_is_kept_as_paragraph():
    blocks = parse_body("前文一句。\n# 標題\n後文一句。")
    assert [b.kind for b in blocks] == ["paragraph", "verbatim", "paragraph"]


def test_locate_quote_rejects_ambiguous_match():
    source = "the quick brown fox jumps. other words here. the quick brown fox jumps."
    assert locate_quote("the quick brown fox jumps", source) is None


def test_fuzzy_locate_finds_a_quote_with_a_word_changed():
    from factcheck.module.app.text import locate_quote_fuzzy

    source = (
        "intro filler words here. "
        * 20
        + "East Coast money has one rule and the rule is simple, do not lose my money, "
        "that is what the lenders care about most. " + "outro filler text there. " * 20
    )
    quote = (
        "East Coast money has one rule and the rule is simple, never lose my money, "
        "that is what the lenders care about"
    )
    span = locate_quote_fuzzy(quote, source)
    assert span is not None
    assert source[span[0] : span[1]].startswith("East Coast money has one rule")
    assert "lenders care about" in source[span[0] : span[1] + 12]


def test_fuzzy_locate_refuses_paraphrase_and_ambiguity():
    from factcheck.module.app.text import locate_quote_fuzzy

    source = "we came from the capital markets and what mattered to us was structure. " * 1
    assert (
        locate_quote_fuzzy(
            "he thinks about options and alternatives in every decision he makes", source
        )
        is None
    )
    twice = ("one rule only: do not lose the money of the lenders, ever. " + "pad " * 80) * 2
    assert (
        locate_quote_fuzzy("one rule only: do not lose the money of the lenders, never.", twice)
        is None
    )


def test_missing_figures_matches_units_and_flags_different_numbers():
    from factcheck.module.app.text import missing_figures

    # same amount in another unit or notation
    assert missing_figures("已收錄超過 10 億件商品", "over a billion products") == []
    assert missing_figures("約 1,040 億美元", "revenue backlog of $104 billion") == []
    assert missing_figures("成長 246%", "up 246% year-over-year") == []
    # a different figure (1,037 億 is not 104.2 billion) and one that is not there at all
    assert missing_figures("RPO 約 1,037 億美元", "a $104.2 billion revenue backlog") == [
        "103,700,000,000"
    ]
    assert missing_figures("下單比例高約 49%", "that is 2.5 times more than search") == ["49%"]
    # years and small counts are not checked, a statement without figures never fails
    assert missing_figures("2026 年 9 月有 3 家公司", "in the second quarter, three firms") == []
    assert missing_figures("面對同一項技術", "anything") == []


def test_missing_figures_handles_unspaced_chinese_and_percent_word() -> None:
    from factcheck.module.app.text import missing_figures

    assert (
        missing_figures("營收達1,037億元，成長25%", "revenue was $103.7 billion, up 25 percent")
        == []
    )
    assert missing_figures("成長25%", "up 30 percent") == ["25%"]


def test_missing_figures_compound_magnitudes() -> None:
    from factcheck.module.app.text import missing_figures

    assert missing_figures("市值達 1.5 兆美元", "a market cap of $1.5 trillion") == []
    assert missing_figures("約 3 千萬人", "about 30 million people") == []


def test_exact_match_in_a_later_excerpt_beats_a_fuzzy_one_before_it():
    first = (
        "Revenue of the cloud business grew twenty percent in the fiscal year that ended in 2025"
    )
    second = first.replace("twenty", "thirty").replace("2025", "2026")
    text = f"{first}. {'filler words. ' * 20}{second}."
    at = text.index(second)
    excerpts = [(0, len(first) + 1), (at, len(text))]
    assert locate_in_excerpts(second, text, excerpts) == (at, at + len(second))
    # not verbatim anywhere: the one excerpt that is close enough
    assert locate_in_excerpts(second.replace("2026", "2027"), text, excerpts[1:]) is not None


def test_quote_found_in_two_excerpts_cannot_be_located():
    line = "The studio keeps ten percent of every ticket"
    text = f"{line}. {'filler words. ' * 20}{line}."
    second = (text.rindex(line), len(text))
    assert locate_in_excerpts(line, text, [(0, len(line)), second]) is None
    assert locate_in_excerpts(line, text, [second]) == (second[0], second[0] + len(line))
