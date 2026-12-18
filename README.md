## 📸 Application Preview

![AI Multi-PDF Assistant](screenshots/Screenshot%202026-12-18%20170315.png)

# AI Multi-PDF Assistant

An AI-powered application that allows users to upload multiple PDF documents and ask questions about their content using Retrieval-Augmented Generation (RAG).

The application retrieves relevant information from uploaded documents and generates context-aware answers using Large Language Models (LLMs).

## 🚀 Features

- **Multiple PDF Upload:** Upload multiple PDF documents in one session.
- **AI-Powered Question Answering:** Ask questions about uploaded PDF content in natural language.
- **Combined Document Search:** Retrieve information from multiple uploaded PDFs.
- **Semantic Search:** Find relevant document content using vector embeddings.
- **Multilingual Responses:** Generate answers in English, Hindi, and Gujarati.
- **Source References:** Display source PDF filenames and page numbers with answers.
- **Context-Based Responses:** Generate answers based on retrieved document information.
- **Fallback Handling:** Return a fallback response when the answer is not available in the uploaded documents.
- **LangSmith Tracing:** Monitor application traces, retrieval steps, LLM calls, latency, and token usage.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| NiceGUI | Web application interface |
| LangChain | LLM integration and document processing |
| LangGraph | Retrieval and answer-generation workflow |
| Groq | LLM inference |
| ChromaDB | Vector database |
| HuggingFace Embeddings | Text embeddings |
| RAG | Retrieval-Augmented Generation |
| LangSmith | Tracing and evaluation |

## ⚙️ How It Works

1. User uploads multiple PDF documents.
2. The application extracts text from the PDFs.
3. Text is divided into smaller chunks.
4. HuggingFace embeddings convert text into vector representations.
5. ChromaDB stores the vectors for semantic retrieval.
6. LangGraph manages the retrieval and answer-generation workflow.
7. Groq generates answers using the retrieved document context.
8. The application displays the answer with source information.

## 💻 Installation & Setup

**Prerequisites**
- Python
- UV package manager
- Groq API Key

**1. Clone the repository**

```bash
git clone https://github.com/Gauravnoir/ai-multi-pdf-assistant.git
```

**2. Navigate to the project directory**

```bash
cd ai-multi-pdf-assistant
```

**3. Install dependencies**

```bash
uv sync
```

**4. Configure environment variables**

Create a `.env` file in the project directory and add the API keys and configuration required by the application.

**5. Run the application**

```bash
uv run python nicegui_app.py
```

Open the local URL displayed in the terminal.

## 🧪 Testing & Monitoring

LangSmith tracing is configured to monitor application execution.

Initial Answer Relevance evaluator checks have also been performed using sample questions.

## 👨‍💻 Developer

**Gaurav Sharma**

- GitHub: [Gauravnoir](https://github.com/Gauravnoir)
- Project: [AI Multi-PDF Assistant](https://github.com/Gauravnoir/ai-multi-pdf-assistant)

---

*Built with Python, LangChain, LangGraph, and RAG.*