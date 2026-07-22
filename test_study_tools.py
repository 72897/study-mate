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
