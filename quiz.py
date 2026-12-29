"""Questions with a score, and a plan until the exam. No AI in here, so all of it can be tested."""
import json
import random
from datetime import date, timedelta

from study_tools import LEVELS, sample_text


def quiz_prompt(text, count, level="Exam", language="English"):
    return (
        f"Write {int(count)} multiple-choice questions about the lecture text below. {LEVELS.get(level, LEVELS['Exam'])} "
        f"Write in {language}. Only use facts from the text. "
        'Answer with a JSON array and nothing else. Every item looks like this: '
        '{"question": "...", "options": ["...", "...", "...", "..."], "answer": 0, "why": "..."}. '
        '"answer" is the position of the right option, starting at 0. "why" is one short sentence. '
        "The four options must be different, and only one may be right.\n\n"
        f"Lecture text:\n{sample_text(text)}"
    )


def read_quiz(answer, rng=random):
    """Models sometimes add words around the JSON or write a broken question. Only good questions are kept."""
    start, end = answer.find("["), answer.rfind("]")
    try:
        items = json.loads(answer[start : end + 1]) if start >= 0 else None
    except json.JSONDecodeError:
        items = None
    cards, seen = [], set()
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        question, options, right = item.get("question"), item.get("options"), item.get("answer")
        if not isinstance(question, str) or not question.strip() or question.strip() in seen or not isinstance(options, list):
            continue
        options = [str(option).strip() for option in options]
        if len(options) != 4 or len(set(options)) != 4 or not all(options) or type(right) is not int or not 0 <= right < 4:
            continue
        seen.add(question.strip())
        # Models like to put the right answer first
        mixed = rng.sample(options, 4)
        cards.append({"question": question.strip(), "options": mixed, "answer": mixed.index(options[right]), "why": str(item.get("why") or "").strip()})
    if not cards:
        raise ValueError("The model did not write a usable quiz. Please try again.")
    return cards


def start(cards):
    return {"cards": cards, "at": 0, "correct": 0, "checked": False}


def check(state, choice):
    """Return the new state and whether the choice was right. A second click does not count again."""
    card = state["cards"][state["at"]]
    right = choice == card["options"][card["answer"]]
    if state["checked"]:
        return state, right
    return {**state, "checked": True, "correct": state["correct"] + right}, right


def forward(state):
    """Go on only after an answer."""
    return {**state, "at": state["at"] + 1, "checked": False} if state["checked"] else state


def finished(state):
    return state["at"] >= len(state["cards"])


def join_pages(places):
    """[a p. 1, a p. 2, b p. 1] -> "a p. 1-2, b p. 1"."""
    groups = []
    for place in places:
        if groups and groups[-1][0] == place["file"] and groups[-1][2] == place["page"] - 1:
            groups[-1][2] = place["page"]
        else:
            groups.append([place["file"], place["page"], place["page"]])
    return ", ".join(f"{name} p. {first}" + (f"-{last}" if last > first else "") for name, first, last in groups)


def revision_plan(pages, exam, today=None):
    """Spread all pages over the days before the exam. The last fifth of the time is only for repeating."""
    today = today or date.today()
    try:
        exam = date.fromisoformat((exam or "").strip())
    except ValueError:
        raise ValueError("Write the exam date like this: 2027-03-25") from None
    days = (exam - today).days
    if days < 1:
        raise ValueError("The exam has to be after today.")
    if days > 365:
        raise ValueError("Plan at most one year ahead.")
    # Scanned pages have no text, but they still have to be read
    places = [place for _, place in pages]
    if not places:
        raise ValueError("Upload or open notes first.")
    repeat = 0 if days == 1 else max(1, round(days / 5))
    reading = min(days - repeat, len(places))
    lines = ["| Day | What to do |", "| --- | --- |"]
    for i in range(days):
        day = f"{today + timedelta(days=i):%a, %d %b}"
        if i < reading:
            part = places[len(places) * i // reading : len(places) * (i + 1) // reading]
            task = f"Read {join_pages(part)}" + (", then repeat the due questions" if i else "")
        elif i < days - repeat:
            task = "Repeat the due questions"
        else:
            task = "Repeat everything: due questions and the pages you found hard"
        lines.append(f"| {day} | {task} |")
    lines.append(f"| **{exam:%a, %d %b}** | **Exam** |")
    return "\n".join(lines)
