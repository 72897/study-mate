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

## How to run it

1. Install [Python](https://www.python.org/downloads/) 3.10 or newer. On Windows, tick "Add python.exe to PATH" in the installer.

2. On this page, click the green **Code** button, then **Download ZIP**. Extract the ZIP file.

3. Open the extracted folder. On Windows, click the address bar, type `cmd` and press Enter. A black window opens in this folder.

4. Install the libraries. They are about 1 GB, which takes 10 to 30 minutes on most connections.

   Windows:

   ```bat
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```

   Linux and Mac:

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

5. Get a free key at https://console.groq.com/keys. Start the app with your key in place of `your_key`.

   Windows:

   ```bat
   set GROQ_API_KEY=your_key
   python app.py
   ```

   Linux and Mac:

   ```bash
   export GROQ_API_KEY=your_key
   python app.py
   ```

6. Open http://localhost:7860 in your browser. The first start downloads a small language model and can take two minutes.

To stop the app, press Ctrl + C in the black window. Next time, open the black window in the folder again and only run `venv\Scripts\activate` (Linux and Mac: `source venv/bin/activate`) and the start command.

You can also start without a key. Then the notes can be searched, but the chat and the quizzes do not work. Tests: `pip install pytest`, then `pytest`.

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
