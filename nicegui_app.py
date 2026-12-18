
import os
import shutil
from pathlib import Path

from nicegui import ui, run
from dotenv import load_dotenv
from langchain_groq import ChatGroq

from pdf_loader import load_pdf
from ocr_engine import extract_text_with_ocr
from vector_database import (
    create_vector_database,
    search_documents
)
from rag_pipeline import build_rag_graph

ui.page_title("AI PDF ASSISTANT")
ui.add_head_html("""
<link rel="icon" href="https://cdn.jsdelivr.net/npm/twemoji@14.0.2/assets/72x72/1f4da.png">
""",shared=True)

# =====================================
# 1. CONFIGURATION
# =====================================

load_dotenv(".env", override=True)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

llm = (
    ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0
    )
    if GROQ_API_KEY else None
)

vectorstore = None
graph_app = None
uploaded_files = []


# =====================================
# 2. PDF PROCESSING
# =====================================

def process_multiple_pdfs(files):

    global vectorstore

    all_documents = []
    errors = []

    for file_path in files:

        try:

            documents = load_pdf(file_path)

            for document in documents:

                document.metadata["source"] = Path(
                    file_path
                ).name

            # OCR fallback if no readable text
            if not documents:

                ocr_pages = extract_text_with_ocr(
                    file_path
                )

                for page in ocr_pages:

                    from langchain_core.documents import Document

                    documents.append(
                        Document(
                            page_content=page["text"],
                            metadata={
                                "source": Path(file_path).name,
                                "page": page["page"] - 1
                            }
                        )
                    )

            all_documents.extend(documents)

        except Exception as error:

            errors.append(
                f"{Path(file_path).name}: {error}"
            )

    if not all_documents:

        raise ValueError(
            "No readable PDF content found.\n"
            + "\n".join(errors)
        )

    # Create fresh database for this upload batch
    vectorstore = create_vector_database(
        all_documents
    )

    return len(all_documents), len(all_documents), errors


# =====================================
# 3. USER INTERFACE
# =====================================

ui.label(
    "👌AI MULTI-PDF ASSISTANT"
).classes("text-3xl font-bold")

ui.label(
    "Upload multiple PDFs and ask questions across documents."
).classes("text-gray-500")

ui.separator()

status = ui.label(
    "Please upload your PDFs."
)

page_info = ui.label("")
document_info = ui.label("")

with ui.card().classes("w-full max-w-4xl"):

    ui.label(
        "Upload Multiple PDFs"
    ).classes("text-xl font-bold")

    upload_component = ui.upload(
        label="Select PDF files",
        multiple=True,
        auto_upload=True,
        on_upload=lambda e: handle_upload(e)
    ).props("accept=.pdf").classes("w-full")

with ui.card().classes("w-full max-w-4xl"):

    ui.label(
        "Ask Your Question"
    ).classes("text-xl font-bold")

    language_select = ui.select(
        ["English", "Hindi", "Gujarati"],
        value="English",
        label="Answer Language"
    ).classes("w-full")

    question_input = ui.input(
        placeholder="Ask anything about your PDFs..."
    ).classes("w-full")

    question_input.disable()

    ask_button = ui.button(
        "Get Answer",
        on_click=lambda: ask_question()
    )

    ask_button.disable()

    clear_button = ui.button(
        "Clear Uploaded PDFs",
        on_click=lambda: clear_documents()
    ).props("outline")

answer_box = ui.card().classes("w-full max-w-4xl")

answer_box.set_visibility(False)

with answer_box:

    ui.label(
        "AI Answer"
    ).classes("text-xl font-bold")

    answer_markdown = ui.markdown("")


# =====================================
# 4. UPLOAD HANDLER
# =====================================

async def handle_upload(e):

    global graph_app, uploaded_files

    try:

        upload_component.disable()
        ask_button.disable()

        filename = Path(e.file.name).name

        if not filename.lower().endswith(".pdf"):
            raise ValueError("Only PDF files are allowed.")

        file_path = UPLOAD_DIR / filename

        content = await e.file.read()

        file_path.write_bytes(content)

        if str(file_path) not in uploaded_files:
            uploaded_files.append(str(file_path))

        status.set_text(
            "Processing PDFs. Please wait..."
        )

        page_info.set_text("")
        document_info.set_text("")

        _, chunks, errors = await run.io_bound(
            process_multiple_pdfs,
            uploaded_files
        )

        if llm is None:
            raise ValueError(
                "Groq API key missing in .env"
            )

        graph_app = build_rag_graph(
            vectorstore,
            llm
        )

        question_input.enable()
        ask_button.enable()

        document_info.set_text(
            f"Uploaded PDFs: {len(uploaded_files)}"
        )

        page_info.set_text(
            f"Extracted document pages: {chunks}"
        )

        status.set_text(
            "PDFs processed successfully!"
        )

        if errors:
            ui.notify(
                "Some PDFs could not be processed. Check terminal.",
                type="warning"
            )
            for error in errors:
                print(error)

        else:
            ui.notify(
                "All PDFs processed successfully!"
            )

    except Exception as error:

        status.set_text(
            f"Error: {error}"
        )

        ui.notify(
            str(error),
            type="negative"
        )

    finally:

        upload_component.enable()


# =====================================
# 5. ASK QUESTION
# =====================================

async def ask_question():

    if graph_app is None:

        ui.notify("Please upload PDFs first.")
        return

    question = (
        question_input.value or ""
    ).strip()

    selected_language = language_select.value

    if not question:

        ui.notify("Please enter a question.")
        return

    try:

        ask_button.disable()

        status.set_text(
            "Generating answer..."
        )

        answer_box.set_visibility(True)

        answer_markdown.set_content(
            "Generating answer, please wait..."
        )

        result = await run.io_bound(
            graph_app.invoke,
            {
                "question": question,
                "context": "",
                "answer": "",
                "language": selected_language
            }
        )

        answer_markdown.set_content(
            result["answer"]
        )

        status.set_text(
            "Answer generated successfully!"
        )

    except Exception as error:

        status.set_text(
            f"Error: {error}"
        )

        answer_markdown.set_content(
            f"**Error:** {error}"
        )

    finally:

        ask_button.enable()


# =====================================
# 6. CLEAR DOCUMENTS
# =====================================


def clear_documents():

    global vectorstore, graph_app, uploaded_files

    try:

        vectorstore = None
        graph_app = None
        uploaded_files = []

        if UPLOAD_DIR.exists():
            shutil.rmtree(UPLOAD_DIR)

        UPLOAD_DIR.mkdir(exist_ok=True)

        # Do not delete chroma_db while it may be locked.
        # Old database folders can remain safely.

        question_input.disable()
        ask_button.disable()

        document_info.set_text("")
        page_info.set_text("")

        answer_box.set_visibility(False)

        status.set_text(
            "All uploaded PDFs cleared."
        )

        ui.notify("PDFs cleared successfully!")

    except Exception as error:

        ui.notify(
            str(error),
            type="negative"
        )

# =====================================
# 7. START APPLICATION
# =====================================

if not GROQ_API_KEY:

    status.set_text(
        "Groq API key missing. Check your .env file."
    )

ui.run(
    title="AI Multi-PDF Assistant",
    reload=False
)
