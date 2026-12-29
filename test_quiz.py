import json
from datetime import date

import pytest

import quiz

GOOD = {"question": "Q1", "options": ["a", "b", "c", "d"], "answer": 2, "why": "w"}


def test_the_quiz_is_found_between_other_words():
    [card] = quiz.read_quiz("Here you are:\n```json\n" + json.dumps([GOOD]) + "\n```")
    assert card["options"][card["answer"]] == "c" and sorted(card["options"]) == ["a", "b", "c", "d"]


def test_broken_questions_are_left_out():
    bad = [{**GOOD, "answer": 4}, {**GOOD, "answer": "2"}, {**GOOD, "answer": True}, {**GOOD, "options": ["a", "a", "b", "c"]}, {**GOOD, "options": ["a"]}, {**GOOD, "question": " "}, "text", GOOD, GOOD]
    assert len(quiz.read_quiz(json.dumps(bad))) == 1
    for answer in ["", "Sorry", "[", "[]", '{"a": 1}', "[1, 2]"]:
        with pytest.raises(ValueError, match="try again"):
            quiz.read_quiz(answer)


def test_every_question_counts_once():
    state = quiz.start([{**GOOD, "answer": 0}, {**GOOD, "answer": 1}])
    assert quiz.forward(state) == state
    state, right = quiz.check(state, "a")
    assert right
    state, _ = quiz.check(state, "a")
    assert state["correct"] == 1
    state, right = quiz.check(quiz.forward(state), "a")
    assert not right and state["correct"] == 1
    assert not quiz.finished(state) and quiz.finished(quiz.forward(state))


def test_pages_are_joined():
    place = lambda name, page: {"file": name, "page": page}
    assert quiz.join_pages([place("a", 1), place("a", 2), place("a", 4), place("b", 1)]) == "a p. 1-2, a p. 4, b p. 1"


@pytest.mark.parametrize("count,days", [(1, 1), (10, 1), (3, 10), (100, 7), (100, 2)])
def test_the_plan_contains_every_page_once(count, days):
    pages = [("", {"file": "a", "page": i + 1}) for i in range(count)]
    today = date(2026, 3, 1)
    exam = date.fromordinal(today.toordinal() + days)
    lines = quiz.revision_plan(pages, exam.isoformat(), today).splitlines()[2:]
    assert len(lines) == days + 1 and "Exam" in lines[-1]
    read = []
    for line in lines:
        if "Read a p. " in line:
            first, _, last = line.split("Read a p. ")[1].split(",")[0].split(" ")[0].partition("-")
            read += range(int(first), int(last or first) + 1)
    assert read == list(range(1, count + 1))
    assert days == 1 or "Repeat everything" in lines[-2]


@pytest.mark.parametrize("exam,word", [("", "date"), ("25.3.2026", "date"), ("2026-03-01", "after"), ("2030-01-01", "year")])
def test_wrong_exam_dates(exam, word):
    with pytest.raises(ValueError, match=word):
        quiz.revision_plan([("", {"file": "a", "page": 1})], exam, date(2026, 3, 1))
