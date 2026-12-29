import os
import tempfile
import uuid
import gradio as gr
import pypdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
import quiz
from storage import Problem, Store
from study_tools import LEVELS, chat_markdown, clean_text, describe_notes, find_pages, key_terms, scanned_pages, source_list, study_prompt
store = Store()
# HuggingFace Embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
def get_llm(api_key, model_name, temperature):
    # Fallback order: user key -> env variable
    key = (api_key or "").strip() or os.environ.get("GROQ_API_KEY")
    if not key:
        raise ValueError("Enter a Groq API key or set the GROQ_API_KEY environment variable.")
    return ChatGroq(
        temperature=temperature,
        groq_api_key=key,
        model=model_name
    )
def read_pdf(file):
    """Return the text of each page together with where it came from."""
    path = getattr(file, "name", file)
    name = os.path.basename(path)
    return [
        (clean_text(page.extract_text() or ""), {"file": name, "page": number})
        for number, page in enumerate(pypdf.PdfReader(path).pages, start=1)
    ]

def build_vectorstore(files):
    pages = [page for file in files for page in read_pdf(file)]
    return index_pages(pages), "\n".join(text for text, _ in pages), pages


def index_pages(pages):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.create_documents([text for text, _ in pages], [meta for _, meta in pages])
    if not chunks:
        raise ValueError("No readable text was found in the uploaded PDFs.")
    # A new in-memory collection per upload keeps users and uploads separate
    vectorstore = Chroma.from_documents(
        chunks, embedding=embeddings, collection_name=f"notes-{uuid.uuid4().hex}"
    )
    return vectorstore


def create_qa_chain(vectorstore, llm):
    # 1. Define prompt for history-aware retriever
    contextualize_q_system_prompt = (
        "Given a chat history and the latest user question "
        "which might reference context in the chat history, "
        "formulate a standalone question which can be understood "
        "without the chat history. Do NOT answer the question, "
        "just reformulate it if needed and otherwise return it as is."
    )
    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system", contextualize_q_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    
    # 2. Create history-aware retriever
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_q_prompt
    )
    
    # 3. Define QA prompt with system prompt context and history placeholder
    qa_system_prompt = (
        "You are an expert study assistant. Answer the user's question using the provided context. "
        "If you do not know the answer based on the context, say that you don't know.\n\n"
        "Context:\n{context}"
    )
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", qa_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    
    # 4. Create document combination chain
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    
    # 5. Create final retrieval chain
    qa_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)
    return qa_chain
def upload_pdfs_handler(files, api_key, model_name, temp_val):
    if not files:
        return "⚠️ No files uploaded.", None, "", [], []
    
    try:
        # Build vector store
        vectorstore, all_text, pages = build_vectorstore(files)
        
        # The search needs no AI, so it stays usable without a key
        qa_chain, problem = None, ""
        try:
            qa_chain = create_qa_chain(vectorstore, get_llm(api_key, model_name, temp_val))
        except Exception as e:
            problem = f"\n⚠️ Only the search is ready, the chat is not: {e}"
        
        terms = ", ".join(key_terms(all_text))
        status = f"✅ Notes are ready: {describe_notes(all_text, len(files))}"
        if terms:
            status += f"\nMain terms: {terms}"
        status += problem
        if warning := scanned_pages(pages):
            status += f"\n⚠️ {warning}"
        return status, qa_chain, all_text, [], pages
    except Exception as e:
        return f"❌ Processing failed: {str(e)}", None, "", [], []
def user_msg(user_message, history):
    if not user_message:
        return "", history
    new_history = history + [{"role": "user", "content": user_message}]
    return "", new_history
def extract_text_from_gradio_content(content):
    if isinstance(content, str):
        return content
    elif isinstance(content, list):
        text_parts = []
        for item in content:
            if isinstance(item, str):
                text_parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                text_parts.append(item["text"])
        return "\n".join(text_parts)
    elif isinstance(content, dict) and "text" in content:
        return content["text"]
    return str(content)
def bot_msg(history, qa_chain):
    if not history:
        return history
    
    raw_user_message = history[-1]["content"]
    user_message = extract_text_from_gradio_content(raw_user_message)
    
    if qa_chain is None:
        new_history = history + [{"role": "assistant", "content": "⚠️ Please upload and process lecture notes in the sidebar first!"}]
        return new_history
    # Convert history (excluding the current user message) to message format
    langchain_history = []
    for msg in history[:-1]:
        role = msg["role"]
        content = msg["content"]
        text_content = extract_text_from_gradio_content(content)
        if role == "user":
            langchain_history.append(HumanMessage(content=text_content))
        elif role == "assistant":
            langchain_history.append(AIMessage(content=text_content))
    try:
        result = qa_chain.invoke({
            "input": user_message,
            "chat_history": langchain_history
        })
        answer = result["answer"]
        if result.get("context"):
            answer += f"\n\n*Found in: {source_list(result['context'])}*"
        new_history = history + [{"role": "assistant", "content": answer}]
    except Exception as e:
        import traceback
        traceback.print_exc()
        new_history = history + [{"role": "assistant", "content": f"❌ Error: {str(e)}"}]
        
    return new_history
def generate_flashcards_handler(lecture_text, api_key, model_name, temp_val, count=5, level="Exam", language="English"):
    if not lecture_text:
        return "⚠️ Please upload and process PDFs first!", None
        
    try:
        llm = get_llm(api_key, model_name, temp_val)
        
        response = llm.invoke(study_prompt(lecture_text, count, level, language)).content
        with tempfile.NamedTemporaryFile("w", suffix=".md", prefix="study-", delete=False, encoding="utf-8") as file:
            file.write(response)
        return response, file.name
    except Exception as e:
        return f"❌ Generation failed: {str(e)}", None
def save_chat(history):
    if not history:
        raise gr.Error("There is no chat to save yet.")
    with tempfile.NamedTemporaryFile("w", suffix=".md", prefix="chat-", delete=False, encoding="utf-8") as file:
        file.write(chat_markdown(history, extract_text_from_gradio_content))
    return file.name
def plain_chat(history):
    return [{"role": msg["role"], "content": extract_text_from_gradio_content(msg["content"])} for msg in history or []]


def need(user):
    if not user:
        raise gr.Error("Sign in first.")
    return user["id"]


def notebook_list(user, chosen=None):
    return gr.Dropdown(choices=store.notebooks(user["id"]) if user else [], value=chosen)


def sign_in(name, password, new):
    try:
        user = store.register(name, password) if new else store.login(name, password)
    except Problem as problem:
        raise gr.Error(str(problem)) from None
    # The password field is emptied, so it does not stay on the screen
    return user, f"Signed in as **{user['name']}**", "", notebook_list(user), None, show_progress(user)


def sign_out():
    return None, "Not signed in. Everything works, but nothing is kept.", "", notebook_list(None), None, show_progress(None), [], None, "", [], None, "Signed out.", *quiz_view(None)


def save_notes(user, title, pages, history):
    try:
        notebook = store.save_notebook(need(user), title, pages, plain_chat(history))
    except Problem as problem:
        raise gr.Error(str(problem)) from None
    gr.Info("Saved. The chat is kept from now on.")
    return notebook_list(user, notebook), notebook


def open_notes(user, chosen, api_key, model_name, temp_val):
    try:
        saved = store.open_notebook(need(user), chosen)
    except Problem as problem:
        raise gr.Error(str(problem)) from None
    text = "\n".join(page for page, _ in saved["pages"])
    status = f"✅ Opened {saved['title']}"
    chain = None
    try:
        chain = create_qa_chain(index_pages(saved["pages"]), get_llm(api_key, model_name, temp_val))
    except Exception as e:
        status += f"\n⚠️ Only the search is ready, the chat is not: {e}"
    return status, chain, text, saved["chat"], saved["pages"], saved["id"]


def delete_notes(user, chosen, sure):
    if not sure:
        raise gr.Error("Tick the box first. Deleted notes cannot be brought back.")
    try:
        store.delete_notebook(need(user), chosen)
    except Problem as problem:
        raise gr.Error(str(problem)) from None
    return notebook_list(user), None, False


def keep_chat(user, notebook, history):
    if user and notebook:
        store.save_chat(user["id"], notebook, plain_chat(history))


def show_progress(user):
    if not user:
        return "*Sign in to repeat questions on the right day and to see your results.*"
    report = store.progress(user["id"])
    cards = report["cards"]
    lines = [f"**{cards['due']}** of {cards['total']} questions are due today. You know **{cards['firm']}** well."]
    if report["results"]:
        lines += ["", "| Day | Right answers |", "| --- | --- |"]
        lines += [f"| {day} | {right} of {total} ({right * 100 // total}%) |" for day, right, total in report["results"]]
    return "\n".join(lines)


def quiz_view(state, note=""):
    """Values for: state, question, options, feedback, check button, next button."""
    if not state:
        return None, note, gr.Radio(choices=[], value=None, visible=False), "", gr.Button(visible=False), gr.Button(visible=False)
    if quiz.finished(state):
        total = len(state["cards"])
        return None, f"### {state['correct']} of {total} right", gr.Radio(choices=[], value=None, visible=False), "", gr.Button(visible=False), gr.Button(visible=False)
    card = state["cards"][state["at"]]
    return (
        state,
        f"**Question {state['at'] + 1} of {len(state['cards'])}**\n\n{card['question']}",
        gr.Radio(choices=card["options"], value=None, visible=True, interactive=True),
        "",
        gr.Button(visible=True),
        gr.Button(visible=False),
    )


def make_quiz(user, notebook, lecture_text, api_key, model_name, temp_val, count, level, language):
    if not lecture_text:
        return quiz_view(None, "⚠️ Upload or open notes first.")
    try:
        answer = get_llm(api_key, model_name, temp_val).invoke(quiz.quiz_prompt(lecture_text, count, level, language)).content
        cards = quiz.read_quiz(answer)
    except Exception as e:
        return quiz_view(None, f"❌ {e}")
    if user:
        cards = store.add_cards(user["id"], notebook, cards)
    return quiz_view(quiz.start(cards))


def repeat_quiz(user):
    cards = store.due_cards(need(user))
    return quiz_view(quiz.start(cards)) if cards else quiz_view(None, "Nothing is due today. Well done!")


def check_answer(user, state, choice):
    if not state:
        raise gr.Error("Start a quiz first.")
    if choice is None:
        raise gr.Error("Choose an answer first.")
    card, first = state["cards"][state["at"]], not state["checked"]
    state, right = quiz.check(state, choice)
    feedback = "✅ Right." if right else f"❌ The right answer is: **{card['options'][card['answer']]}**"
    if card["why"]:
        feedback += f" {card['why']}"
    if user and first and card.get("id"):
        wait = store.answer(user["id"], card["id"], right)
        if wait:
            feedback += f"\n\nThis question comes back in {wait} {'day' if wait == 1 else 'days'}."
    return state, feedback, gr.Radio(interactive=False), gr.Button(visible=False), gr.Button(visible=True)


def next_question(user, state):
    if not state:
        return *quiz_view(None), show_progress(user)
    state = quiz.forward(state)
    if quiz.finished(state) and user:
        store.add_result(user["id"], state["correct"], len(state["cards"]))
    return *quiz_view(state), show_progress(user)


def make_plan(pages, exam):
    try:
        return quiz.revision_plan(pages, exam)
    except ValueError as problem:
        raise gr.Error(str(problem)) from None


# Custom CSS for modern dark-themed look
custom_css = """
body {
    background-color: #0f172a !important;
}
.gradio-container {
    max-width: 1300px !important;
}
h1 {
    font-size: 2.2rem !important;
    background: linear-gradient(to right, #38bdf8, #818cf8) !important;
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    font-weight: 800 !important;
    margin-bottom: 0.2rem !important;
}
.subtitle {
    color: #94a3b8;
    font-size: 1.0rem;
    margin-bottom: 1.5rem;
}
"""
# Gradio 6 ignores this in Blocks(), so it is given to launch()
dark_head = """
<script>
document.documentElement.classList.add('dark');
document.addEventListener("DOMContentLoaded", function() {
    document.documentElement.classList.add('dark');
});
</script>
"""
with gr.Blocks() as demo:
    gr.HTML("<div style='text-align: center;'><h1>📘 GenAI Study Assistant</h1><p class='subtitle'>Your premium AI study companion for lecture notes and exam prep.</p></div>")
    # Stateful session variables
    qa_chain_state = gr.State(None)
    lecture_text_state = gr.State("")
    pages_state = gr.State([])
    user_state = gr.State(None)
    notebook_state = gr.State(None)
    quiz_state = gr.State(None)
    with gr.Row():
        # Sidebar config
        with gr.Column(scale=1, min_width=320):
            with gr.Accordion("👤 Account and saved notes", open=True):
                account_text = gr.Markdown("Not signed in. Everything works, but nothing is kept.")
                name_input = gr.Textbox(label="Name", max_length=40)
                password_input = gr.Textbox(label="Password (at least 10 characters)", type="password", max_length=200)
                with gr.Row():
                    login_btn = gr.Button("Sign in", variant="primary", min_width=80)
                    register_btn = gr.Button("Create account", min_width=80)
                    logout_btn = gr.Button("Sign out", min_width=80)
                notebook_choice = gr.Dropdown(choices=[], label="My notes")
                with gr.Row():
                    open_btn = gr.Button("Open", min_width=80)
                    delete_btn = gr.Button("Delete", variant="stop", min_width=80)
                delete_sure = gr.Checkbox(label="Yes, delete these notes and their questions")
                title_input = gr.Textbox(label="Title for the uploaded notes", max_length=80)
                save_notes_btn = gr.Button("Save notes")
            with gr.Group():
                gr.Markdown("### ⚙️ Settings")
                api_key_input = gr.Textbox(
                    label="Groq API Key (Optional)",
                    placeholder="Enter your key or leave blank for default",
                    type="password"
                )
                model_dropdown = gr.Dropdown(
                    choices=["openai/gpt-oss-120b", "openai/gpt-oss-20b"],
                    value="openai/gpt-oss-120b",
                    label="Groq Model"
                )
                temp_slider = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.0,
                    step=0.1,
                    label="Temperature"
                )
            
            with gr.Group():
                gr.Markdown("### 📂 Upload Notes")
                pdf_input = gr.File(
                    file_types=[".pdf"],
                    label="Select PDF files",
                    file_count="multiple"
                )
                upload_btn = gr.Button("🚀 Process PDFs", variant="primary")
                status_output = gr.Textbox(
                    label="Status",
                    interactive=False,
                    value="Ready. Please upload notes."
                )
        # Main tabs
        with gr.Column(scale=3):
            with gr.Tabs():
                with gr.Tab("💬 Interactive Chat"):
                    chatbot = gr.Chatbot(label="Chat History", height=550)
                    with gr.Row():
                        query_input = gr.Textbox(
                            show_label=False,
                            placeholder="Ask a question about your uploaded lecture notes...",
                            scale=4
                        )
                        submit_btn = gr.Button("Send", variant="primary", scale=1)
                    
                    clear_btn = gr.ClearButton([query_input, chatbot], value="🗑️ Clear Chat")
                    save_btn = gr.Button("Save chat")
                    chat_file = gr.File(label="Chat as Markdown", interactive=False)
                with gr.Tab("🔎 Find"):
                    find_input = gr.Textbox(label="Exact words", placeholder="Press Enter to search all pages")
                    find_output = gr.Markdown()
                with gr.Tab("✅ Quiz"):
                    progress_text = gr.Markdown(show_progress(None))
                    with gr.Row():
                        quiz_count = gr.Slider(3, 15, value=5, step=1, label="Questions")
                        quiz_level = gr.Radio(list(LEVELS), value="Exam", label="Level")
                        quiz_language = gr.Dropdown(["English", "Hindi", "Marathi"], value="English", label="Language")
                    with gr.Row():
                        quiz_btn = gr.Button("New quiz from my notes", variant="primary")
                        repeat_btn = gr.Button("Repeat the due questions")
                    quiz_question = gr.Markdown()
                    quiz_options = gr.Radio(choices=[], label="Your answer", visible=False)
                    quiz_feedback = gr.Markdown()
                    check_btn = gr.Button("Check my answer", variant="primary", visible=False)
                    next_btn = gr.Button("Next", variant="primary", visible=False)
                with gr.Tab("📅 Plan"):
                    exam_input = gr.Textbox(label="Exam date", placeholder="2027-03-25", max_length=10)
                    plan_btn = gr.Button("Make a plan", variant="primary")
                    plan_output = gr.Markdown()
                with gr.Tab("🃏 Study Center"):
                    flash_count = gr.Slider(3, 15, value=5, step=1, label="How many of each")
                    flash_level = gr.Radio(list(LEVELS), value="Exam", label="Level")
                    flash_language = gr.Dropdown(["English", "Hindi", "Marathi"], value="English", label="Language")
                    flash_btn = gr.Button("✨ Generate Flashcards & Quiz", variant="primary")
                    flash_output = gr.Markdown(
                        value="*Upload PDFs in the sidebar and click the button above to generate your study material.*"
                    )
                    flash_file = gr.File(label="Download as Markdown", interactive=False)
    # Event handlers
    upload_btn.click(
        fn=upload_pdfs_handler,
        inputs=[pdf_input, api_key_input, model_dropdown, temp_slider],
        outputs=[status_output, qa_chain_state, lecture_text_state, chatbot, pages_state]
    ).then(fn=lambda: None, outputs=[notebook_state])
    account = [user_state, account_text, password_input, notebook_choice, notebook_state, progress_text]
    quiz_parts = [quiz_state, quiz_question, quiz_options, quiz_feedback, check_btn, next_btn]
    login_btn.click(fn=lambda name, password: sign_in(name, password, False), inputs=[name_input, password_input], outputs=account, api_name=False)
    register_btn.click(fn=lambda name, password: sign_in(name, password, True), inputs=[name_input, password_input], outputs=account, api_name=False)
    logout_btn.click(
        fn=sign_out,
        outputs=[*account, chatbot, qa_chain_state, lecture_text_state, pages_state, pdf_input, status_output, *quiz_parts]
    )
    save_notes_btn.click(fn=save_notes, inputs=[user_state, title_input, pages_state, chatbot], outputs=[notebook_choice, notebook_state])
    open_btn.click(
        fn=open_notes,
        inputs=[user_state, notebook_choice, api_key_input, model_dropdown, temp_slider],
        outputs=[status_output, qa_chain_state, lecture_text_state, chatbot, pages_state, notebook_state]
    )
    delete_btn.click(
        fn=delete_notes, inputs=[user_state, notebook_choice, delete_sure], outputs=[notebook_choice, notebook_state, delete_sure]
    ).success(fn=show_progress, inputs=[user_state], outputs=[progress_text])
    quiz_btn.click(
        fn=make_quiz,
        inputs=[user_state, notebook_state, lecture_text_state, api_key_input, model_dropdown, temp_slider, quiz_count, quiz_level, quiz_language],
        outputs=quiz_parts
    ).then(fn=show_progress, inputs=[user_state], outputs=[progress_text])
    repeat_btn.click(fn=repeat_quiz, inputs=[user_state], outputs=quiz_parts)
    check_btn.click(fn=check_answer, inputs=[user_state, quiz_state, quiz_options], outputs=[quiz_state, quiz_feedback, quiz_options, check_btn, next_btn])
    next_btn.click(fn=next_question, inputs=[user_state, quiz_state], outputs=[*quiz_parts, progress_text])
    plan_btn.click(fn=make_plan, inputs=[pages_state, exam_input], outputs=[plan_output])
    find_input.submit(fn=find_pages, inputs=[pages_state, find_input], outputs=[find_output])
    submit_event = query_input.submit(
        fn=user_msg,
        inputs=[query_input, chatbot],
        outputs=[query_input, chatbot],
        queue=False
    ).then(
        fn=bot_msg,
        inputs=[chatbot, qa_chain_state],
        outputs=[chatbot]
    ).then(fn=keep_chat, inputs=[user_state, notebook_state, chatbot])
    click_event = submit_btn.click(
        fn=user_msg,
        inputs=[query_input, chatbot],
        outputs=[query_input, chatbot],
        queue=False
    ).then(
        fn=bot_msg,
        inputs=[chatbot, qa_chain_state],
        outputs=[chatbot]
    ).then(fn=keep_chat, inputs=[user_state, notebook_state, chatbot])
    save_btn.click(fn=save_chat, inputs=[chatbot], outputs=[chat_file])
    flash_btn.click(
        fn=generate_flashcards_handler,
        inputs=[lecture_text_state, api_key_input, model_dropdown, temp_slider, flash_count, flash_level, flash_language],
        outputs=[flash_output, flash_file]
    )
if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="blue", secondary_hue="indigo"), css=custom_css, head=dark_head)
