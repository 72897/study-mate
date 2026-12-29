# Study assistant

Upload lecture PDFs, ask questions about them, take quizzes with a score and follow a plan until the exam.

## The problem it solves

Before an exam there are hundreds of pages of slides and little time. Making flashcards by hand takes longer than learning them.

**What users run into**

- It is hard to find where a topic is explained
- Reading again feels like learning but is hard to remember
- A general chatbot answers from the internet, not from the lecture

## Features

- Accounts with saved notes and chats
- Quizzes with a score. Questions come back after 1, 2, 4, 8, 16 and 32 days, and sooner after a mistake
- Plan until the exam that spreads all pages over the days and leaves time to repeat
- Several PDFs at once
- Chat about the notes, with the file and page of each answer
- Search for exact words on every page, without the AI
- Main terms and reading time after the upload, and a warning about scanned pages
- Flashcards and multiple-choice questions, 3 to 15 of each
- Three levels, and cards in English, Hindi or Marathi
- Download the cards and the chat as Markdown
- Choice of model and temperature

## Built with

- Python, Gradio and LangChain 1
- Groq
- ChromaDB and Hugging Face embeddings
- SQLite
- pytest

## Run it locally

You need Python 3.10 or newer.

```bash
git clone https://github.com/72897/study-mate.git
cd study-mate
python -m venv venv
venv\Scripts\activate        # Linux and Mac: source venv/bin/activate
pip install -r requirements.txt
```

```bash
set GROQ_API_KEY=your_key        # Linux and Mac: export GROQ_API_KEY=your_key
python app.py
```

Open http://localhost:7860. Tests: `pytest`

## Settings

| Name | Meaning |
| --- | --- |
| `GROQ_API_KEY` | Key for the AI |
| `STUDY_DB` | File with accounts and notes, `study.db` by default |

## Good to know

Passwords are stored as salted scrypt hashes. The notes themselves are not encrypted, so protect the file `study.db` and make copies of it. There are no emails, so a lost password cannot be reset. After reloading the page you have to sign in again.

The key can also be typed on the page. Get one at [console.groq.com](https://console.groq.com). Parts of your PDFs are sent to Groq to write the answers. Check important facts in the lecture itself.

## Author

Kunal Singh, [github.com/72897](https://github.com/72897)
