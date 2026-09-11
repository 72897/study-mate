from types import SimpleNamespace

import study_tools as tools


def test_long_notes_are_sampled_from_start_to_end():
    text = "".join(chr(97 + i // 5000) for i in range(100_000))
    sample = tools.sample_text(text)
    assert len(sample) < 12_100
    assert sample[0] == text[0] and sample[-1] == text[-1]
    assert tools.sample_text("short") == "short"


def test_sources_are_listed_once_and_in_order():
    pages = [SimpleNamespace(metadata={"file": "a.pdf", "page": page}) for page in (10, 2, 10)]
    assert tools.source_list(pages) == "a.pdf p. 2, a.pdf p. 10"


def test_notes_are_described():
    assert tools.describe_notes("word " * 2000, 2) == "2 files, 2,000 words, about 10 min to read"
    assert tools.describe_notes("one two") == "1 file, 2 words, about 1 min to read"


def test_the_prompt_has_the_choices_of_the_user():
    prompt = tools.study_prompt("Cells divide.", 7.0, "Hard", "Hindi")
    assert "1. 7 detailed" in prompt and "Write in Hindi" in prompt and "new case" in prompt
    assert prompt.endswith("Cells divide.")


def test_a_chat_becomes_markdown():
    history = [{"role": "user", "content": "What is ATP? "}, {"role": "assistant", "content": "Energy."}]
    assert tools.chat_markdown(history) == "# Chat about my notes\n\n## Question\n\nWhat is ATP?\n\n## Answer\n\nEnergy.\n"


def test_pdf_text_is_cleaned():
    assert tools.clean_text("photosyn-\nthesis  is\u00a0a\n \n\n\nprocess ") == "photosynthesis is a\n\nprocess"
    assert tools.clean_text("pages 3-\n4 and X-\nRay") == "pages 3-\n4 and X-\nRay"


def test_key_terms():
    text = "The cell has a membrane. " * 5 + "Which membrane? Mitochondria, mitochondria and Mitochondria. Once."
    assert tools.key_terms(text) == ["membrane", "cell", "mitochondria"]
    assert tools.key_terms(text, 1) == ["membrane"]
    assert tools.key_terms("") == []


def test_exact_words_are_found_with_their_page():
    pages = [("Water is\nH2O.", {"file": "a.pdf", "page": 1}), ("C++ (basics)", {"file": "a.pdf", "page": 2}), ("water IS wet", {"file": "b.pdf", "page": 7})]
    result = tools.find_pages(pages, " water  is ")
    assert "Found on 2 pages" in result and "**a.pdf p. 1**: ...Water is H2O...." in result and "b.pdf p. 7" in result
    assert "Found on 1 page\n" in tools.find_pages(pages, "c++ (")
    assert "Nothing found" in tools.find_pages(pages, "oxygen")
    assert "two letters" in tools.find_pages(pages, " a ")
    assert "3 more pages" in tools.find_pages(pages[:1] * 5, "water", 2)


def test_scanned_pages_are_named():
    page = lambda number, text: (text, {"file": "a.pdf", "page": number})
    assert tools.scanned_pages([page(1, "long enough to be real text")]) == ""
    assert tools.scanned_pages([page(1, " "), page(2, "12")]) == "No text on: a.pdf p. 1, a.pdf p. 2. Scanned pages cannot be read."
    assert "and 2 more" in tools.scanned_pages([page(i, "") for i in range(7)])
