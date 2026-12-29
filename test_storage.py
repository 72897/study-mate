from datetime import date, timedelta

import pytest

from storage import Problem, Store

PAGES = [("Cells divide", {"file": "a.pdf", "page": 1})]
CARD = {"question": "What divides?", "options": ["Cells", "Rocks", "Air", "Ice"], "answer": 0, "why": "See page 1."}
DAY = date(2026, 3, 1)


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "test.db")


@pytest.fixture
def users(store):
    return [store.register(name, "a long password")["id"] for name in ("Asha", "Ravi")]


def test_accounts(store):
    asha = store.register(" Asha  Rao ", "a long password")
    assert store.login("asha rao", "a long password") == asha
    for name, password in [("Asha Rao", "wrong password"), ("Nobody", "a long password"), ("", ""), (None, None)]:
        with pytest.raises(Problem, match="wrong"):
            store.login(name, password)
    with pytest.raises(Problem, match="taken"):
        store.register("ASHA RAO", "another password")
    with pytest.raises(Problem, match="password"):
        store.register("Ravi", "short")


def test_the_password_is_not_in_the_file(store, users):
    assert b"a long password" not in store.path.read_bytes()


def test_guessing_is_slowed_down(tmp_path):
    now = [0.0]
    store = Store(tmp_path / "test.db", clock=lambda: now[0])
    store.register("Asha", "a long password")
    for _ in range(5):
        with pytest.raises(Problem, match="wrong"):
            store.login("Asha", "guess")
    with pytest.raises(Problem, match="Too many"):
        store.login("Asha", "a long password")
    now[0] = 901
    assert store.login("Asha", "a long password")


def test_notes_come_back_unchanged(store, users):
    notebook = store.save_notebook(users[0], "Biology", PAGES, [{"role": "user", "content": "Hi"}])
    store.save_chat(users[0], notebook, [{"role": "user", "content": "Hello"}])
    opened = store.open_notebook(users[0], notebook)
    assert opened["pages"] == PAGES and opened["chat"][0]["content"] == "Hello"
    assert store.notebooks(users[0]) == [("Biology", notebook)]
    for title, pages in [("", PAGES), ("x", [])]:
        with pytest.raises(Problem):
            store.save_notebook(users[0], title, pages)


def test_nobody_reaches_the_notes_of_others(store, users):
    asha, ravi = users
    notebook = store.save_notebook(asha, "Private", PAGES)
    [card] = store.add_cards(asha, notebook, [CARD], DAY)
    assert store.notebooks(ravi) == [] and store.due_cards(ravi, DAY) == []
    with pytest.raises(Problem):
        store.open_notebook(ravi, notebook)
    with pytest.raises(Problem):
        store.delete_notebook(ravi, notebook)
    store.save_chat(ravi, notebook, ["changed"])
    assert store.open_notebook(asha, notebook)["chat"] == []
    assert store.answer(ravi, card["id"], True) is None


def test_right_answers_come_back_later_and_later(store, users):
    [card] = store.add_cards(users[0], None, [CARD], DAY)
    assert card["id"] == store.due_cards(users[0], DAY)[0]["id"]
    assert [store.answer(users[0], card["id"], True, DAY) for _ in range(7)] == [1, 2, 4, 8, 16, 32, 32]
    assert store.due_cards(users[0], DAY + timedelta(days=31)) == []
    assert store.answer(users[0], card["id"], False, DAY) == 1
    assert len(store.due_cards(users[0], DAY + timedelta(days=1))) == 1


def test_a_known_question_keeps_its_progress(store, users):
    [card] = store.add_cards(users[0], None, [CARD], DAY)
    store.answer(users[0], card["id"], True, DAY)
    assert store.add_cards(users[0], None, [CARD], DAY)[0]["id"] == card["id"]
    assert store.due_cards(users[0], DAY) == []


def test_deleting_notes_deletes_their_questions(store, users):
    notebook = store.save_notebook(users[0], "Old", PAGES)
    store.add_cards(users[0], notebook, [CARD], DAY)
    store.delete_notebook(users[0], notebook)
    assert store.progress(users[0], DAY)["cards"]["total"] == 0


def test_progress(store, users):
    store.add_cards(users[0], None, [CARD], DAY)
    store.add_result(users[0], 3, 5)
    report = store.progress(users[0], DAY)
    assert report["cards"] == {"total": 1, "firm": 0, "due": 1}
    assert report["results"][0][1:] == (3, 5)
