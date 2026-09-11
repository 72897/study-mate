# Study assistant

Upload lecture PDFs, ask questions about them and make flashcards and quizzes.

## The problem it solves

Before an exam there are hundreds of pages of slides and little time. Making flashcards by hand takes longer than learning them.

**What users run into**

- It is hard to find where a topic is explained
- Reading again feels like learning but is hard to remember
- A general chatbot answers from the internet, not from the lecture

## Features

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

Open http://localhost:7860.

## Good to know

The key can also be typed on the page. Get one at [console.groq.com](https://console.groq.com). Parts of your PDFs are sent to Groq to write the answers. Check important facts in the lecture itself.

## Author

Kunal Singh, [github.com/72897](https://github.com/72897)
