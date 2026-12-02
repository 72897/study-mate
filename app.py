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
from study_tools import LEVELS, chat_markdown, clean_text, describe_notes, find_pages, key_terms, scanned_pages, source_list, study_prompt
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
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.create_documents([text for text, _ in pages], [meta for _, meta in pages])
    if not chunks:
        raise ValueError("No readable text was found in the uploaded PDFs.")
    # A new in-memory collection per upload keeps users and uploads separate
    vectorstore = Chroma.from_documents(
        chunks, embedding=embeddings, collection_name=f"notes-{uuid.uuid4().hex}"
    )
    return vectorstore, "\n".join(text for text, _ in pages), pages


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
    with gr.Row():
        # Sidebar config
        with gr.Column(scale=1, min_width=320):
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
    )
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
    )
    click_event = submit_btn.click(
        fn=user_msg,
        inputs=[query_input, chatbot],
        outputs=[query_input, chatbot],
        queue=False
    ).then(
        fn=bot_msg,
        inputs=[chatbot, qa_chain_state],
        outputs=[chatbot]
    )
    save_btn.click(fn=save_chat, inputs=[chatbot], outputs=[chat_file])
    flash_btn.click(
        fn=generate_flashcards_handler,
        inputs=[lecture_text_state, api_key_input, model_dropdown, temp_slider, flash_count, flash_level, flash_language],
        outputs=[flash_output, flash_file]
    )
if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="blue", secondary_hue="indigo"), css=custom_css, head=dark_head)
