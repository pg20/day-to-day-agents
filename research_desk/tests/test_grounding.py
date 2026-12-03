from desk.grounding import cited_ids, number_in_quote, quote_on_page, renumber_citations, split_sentences

PAGE = "The model scored 78.5% on the benchmark. Costs fell by $2.4 million in 2025.\nIt’s “fast” — really."


def test_exact_quote_found():
    assert quote_on_page("The model scored 78.5% on the benchmark.", PAGE)


def test_quote_tolerates_whitespace_case_and_smart_quotes():
    assert quote_on_page('the model   scored 78.5% ON the benchmark', PAGE)
    assert quote_on_page("It's \"fast\" - really.", PAGE)


def test_paraphrase_rejected():
    assert not quote_on_page("The model achieved 78.5% on the benchmark.", PAGE)


def test_ellipsis_parts_must_appear_in_order():
    assert quote_on_page("The model scored 78.5% ... fell by $2.4 million", PAGE)
    assert not quote_on_page("fell by $2.4 million ... The model scored 78.5%", PAGE)


def test_tiny_quotes_rejected():
    assert not quote_on_page("The", PAGE)


def test_number_in_quote():
    quote = "Costs fell by $2.4 million in 2025, a 37% drop."
    assert number_in_quote("$2.4M", quote)
    assert number_in_quote("37%", quote)
    assert not number_in_quote("42%", quote)
    assert not number_in_quote("many", quote)


def test_cited_ids():
    assert cited_ids("A [E1]. B [E2, E10].") == ["E1", "E2", "E10"]


def test_split_sentences_keeps_tags_with_both_styles():
    text = "First fact [E1]. Second fact. [E2] Third has none. Fourth [E3, E4]."
    assert split_sentences(text) == ["First fact [E1].", "Second fact. [E2]", "Third has none.", "Fourth [E3, E4]."]


def test_renumber_citations_one_number_per_url():
    texts, urls = renumber_citations(
        ["A [E1]. B [E2, E3]. C [E99]."], {"E1": "https://a", "E2": "https://b", "E3": "https://a"}
    )
    assert texts == ["A [1]. B [1][2]. C ."]
    assert urls == ["https://a", "https://b"]


def test_number_ranges_and_units_from_real_run():
    quote = "Leviathan et al. showed roughly 2–3× speedup on T5-XXL (11 billion parameters); Chen et al. reported 2–2.5× on the Chinchilla model (70 billion parameters)."
    assert number_in_quote("2–3× speedup on T5‑XXL (11B)", quote)
    assert number_in_quote("2–2.5× on Chinchilla (70B)", quote)
    assert not number_in_quote("2–4×", quote)
    assert not number_in_quote("2–3×", "cutting latency by roughly two to three times")  # words don't count


def test_strip_pseudo_tags_keeps_real_tags():
    from desk.grounding import strip_pseudo_tags

    assert strip_pseudo_tags("Batch size matters. [gaps]") == "Batch size matters."
    assert strip_pseudo_tags("A fact [E2]. Ref [3]. Needs work [citation needed].") == "A fact [E2]. Ref [3]. Needs work."


def test_list_markers_are_not_sentences():
    text = "Two phases:\n1. **Drafting** – a draft model proposes 3–12 tokens.\n2. **Verification** – the target checks them [E4].\n- A bullet [E5]."
    assert split_sentences(text) == [
        "Two phases:",
        "**Drafting** – a draft model proposes 3–12 tokens.",
        "**Verification** – the target checks them [E4].",
        "A bullet [E5].",
    ]


def test_has_figure_only_flags_claim_like_numbers():
    from desk.grounding import has_figure

    for text in ["cuts latency 2–3×", "a 37% drop", "costs $2.4M", "on 70B models", "3 to 12 tokens", "about 50 ms", "batch of 64", "in 2023"]:
        assert has_figure(text), text
    assert not has_figure("GPT-4 and Llama 3 both support it.")
    assert not has_figure("See section 2 for details.")
    assert not has_figure("Fact [E12].")  # evidence ids are not figures


def test_strip_evidence_mentions():
    from desk.grounding import strip_evidence_mentions

    reason = "Present in two sources (e.g., the arXiv papers E1–E3 and the NeurIPS proceedings E5–E9). Also E10 and E12."
    assert strip_evidence_mentions(reason) == "Present in two sources (e.g., the arXiv papers and the NeurIPS proceedings). Also."


def test_strip_evidence_mentions_leaves_no_double_spaces():
    from desk.grounding import strip_evidence_mentions

    assert strip_evidence_mentions("Both the Wikipedia entries (E10–E13) and the blog E14 agree.") == "Both the Wikipedia entries and the blog agree."
