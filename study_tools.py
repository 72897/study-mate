"""Helpers without any AI in them, so they can be tested without a key or a model."""
import re
from collections import Counter


def sample_text(text, limit=12000, parts=6):
    """Take pieces from the whole document, so questions do not cover only the first pages."""
    if len(text) <= limit:
        return text
    size = limit // parts
    step = (len(text) - size) // (parts - 1)
    return "\n...\n".join(text[i * step : i * step + size] for i in range(parts - 1)) + "\n...\n" + text[-size:]


def source_list(documents):
    places = sorted({(doc.metadata["file"], doc.metadata["page"]) for doc in documents})
    return ", ".join(f"{file} p. {page}" for file, page in places)


def describe_notes(text, files=1):
    words = len(text.split())
    minutes = max(1, round(words / 200))  # a common reading speed
    return f"{files} {'file' if files == 1 else 'files'}, {words:,} words, about {minutes} min to read"


LEVELS = {
    "Basic": "Ask for definitions and simple facts.",
    "Exam": "Ask what a normal university exam would ask.",
    "Hard": "Ask questions that connect several ideas or apply them to a new case.",
}


def study_prompt(text, count, level="Exam", language="English"):
    return (
        "You are an expert study assistant. Based on the following lecture text, create:\n"
        f"1. {int(count)} detailed Flashcards (Question & Answer format).\n"
        f"2. {int(count)} Multiple-Choice Quiz questions with options (A, B, C, D) and specify the correct answer with a short explanation.\n\n"
        f"{LEVELS[level]} Write in {language}.\n"
        "Format the entire output as clean, beautiful Markdown. Use headers, bold text, blockquotes, or lists to make it highly readable and visually polished.\n\n"
        f"Lecture Text:\n{sample_text(text)}"
    )


def chat_markdown(history, read=str):
    """history is a list of {"role", "content"}. "read" turns the content into text."""
    names = {"user": "Question", "assistant": "Answer"}
    parts = [f"## {names.get(message['role'], message['role'])}\n\n{read(message['content']).strip()}" for message in history]
    return "\n\n".join(["# Chat about my notes", *parts]) + "\n"


def clean_text(text):
    """PDFs often contain "photosyn-\\nthesis" and many empty lines, which makes answers worse."""
    text = text.replace("\u00ad", "").replace("\r\n", "\n")
    text = re.sub(r"([a-z])-\n([a-z])", r"\1\2", text)
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    return re.sub(r" ?\n ?(\n ?)+", "\n\n", text).strip()


COMMON = set(
    "about above after again against also although among another because been before being below between both cannot could does "
    "doing down during each example figure first following from have having here into itself just later like made make many more "
    "most much must only other over page part same second several shall should show shown since some such than that their them "
    "then there therefore these they this those through thus time under until used using very well were what when where whether "
    "which while will with within without would your".split()
)


def key_terms(text, most=8):
    """Words that come at least three times. Plain counting, so it is instant and costs nothing."""
    words = [word for word in re.findall(r"[^\W\d_]{4,}", text.lower()) if word not in COMMON]
    return [word for word, count in Counter(words).most_common(most) if count >= 3]


def find_pages(pages, query, most=20):
    """pages is a list of (text, {"file", "page"}). Returns Markdown with a piece of text around each hit."""
    query = " ".join(query.split())
    if len(query) < 2:
        return "Write at least two letters."
    pattern = re.compile(r"\s+".join(re.escape(word) for word in query.split(" ")), re.I)
    lines = []
    for text, place in pages:
        match = pattern.search(text)
        if match:
            piece = " ".join(text[max(0, match.start() - 80) : match.end() + 80].split())
            lines.append(f"- **{place['file']} p. {place['page']}**: ...{piece}...")
    if not lines:
        return "Nothing found. Try another word, or ask in the chat."
    more = f"\n\n{len(lines) - most} more pages" if len(lines) > most else ""
    return f"Found on {len(lines)} {'page' if len(lines) == 1 else 'pages'}\n\n" + "\n".join(lines[:most]) + more


def scanned_pages(pages):
    """Scanned pages are pictures, so nothing on them can be found or asked."""
    places = [f"{place['file']} p. {place['page']}" for text, place in pages if len(text.strip()) < 20]
    if not places:
        return ""
    shown = ", ".join(places[:5]) + (f" and {len(places) - 5} more" if len(places) > 5 else "")
    return f"No text on: {shown}. Scanned pages cannot be read."
