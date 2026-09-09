"""Helpers without any AI in them, so they can be tested without a key or a model."""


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
