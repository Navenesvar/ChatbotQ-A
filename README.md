# PDF Q&A Chatbot (RAG)

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about any PDF you upload. Built entirely with free tools — great for a resume project.
Link : https://chatbotq-a-tottph7optf2waoopsargv.streamlit.app/
## Tech Stack
- **Embeddings**: `sentence-transformers` (`all-MiniLM-L6-v2`) — runs locally, free
- **Vector Search**: FAISS — local similarity search
- **LLM**: Groq API (free tier, `openai/gpt-oss-20b`) — no credit card required
- **PDF Parsing**: pypdf
- **UI**: Streamlit

## How RAG Works Here
1. PDF text is extracted and split into overlapping chunks (~500 chars).
2. Each chunk is converted into a vector embedding using a sentence-transformer model.
3. The embeddings are stored in a FAISS index for fast similarity search.
4. When you ask a question, it's also embedded, and FAISS finds the top-3 most similar chunks.
5. Those chunks are inserted into a prompt as "context" and sent to the LLM (Groq).
6. The LLM answers based only on that retrieved context, reducing hallucination.

## Setup Instructions

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Get a free Groq API key
- Go to https://console.groq.com/keys
- Sign up (free, no credit card needed)
- Create an API key

### 3. Run the app
```bash
streamlit run app.py
```

### 4. Use it
- Paste your Groq API key in the sidebar
- Upload a PDF
- Click "Process PDF"
- Ask questions!

## Resume Line (suggested)
> Built a PDF Q&A chatbot using Retrieval-Augmented Generation (RAG) — implemented text chunking, semantic embeddings (sentence-transformers), FAISS vector search, and LLM-based answer generation via Groq API, with a Streamlit interface.

<<<<<<< HEAD
=======
## Possible Extensions (talk about these in interviews)
- Support multiple PDFs / persistent vector store (e.g., ChromaDB)
- Add source citations (which chunk/page the answer came from)
- Conversation memory for follow-up questions
- Swap embedding model or LLM provider easily (modular design)
- Add evaluation: precision@k for retrieval quality

## Evaluation Pipeline (`evals/`)

Automated quality checks for the chatbot. Every run: **Fill** each test question into the prompt → **Ask** the model → **Answer** → **Check** (exact rules + LLM judge) → **Report** (HTML + JSON) → **Gate** (non-zero exit if quality drops).

```bash
pip install -r requirements.txt -r evals/requirements-eval.txt
export GROQ_API_KEY=your_key
python evals/run_evals.py                    # run; open evals/reports/latest.html
python evals/run_evals.py --update-baseline  # accept this run as the reference
python evals/run_evals.py --mock             # offline plumbing test (not a quality score)
```

| Check | What it tests |
|---|---|
| `retrieval_contains` | FAISS retrieved the right passage (retrieval hit rate) |
| `contains` / `not_contains` / `regex` / `not_regex` | Exact facts: fast, free, deterministic |
| `judge` | Plain-English rubric graded by a second model (`openai/gpt-oss-120b`) |

**Gate fails if:** pass rate < `--threshold` (default 85%), any test errors, or a test that passed in `baseline.json` now fails.
Add tests in `evals/test_cases.yaml` (use single-quoted YAML strings for regexes). Point `pdf:` at your own PDF to test real documents.
`evals/rag_core.py` mirrors `app.py`'s chunking, retrieval and prompt, so keep the two in sync. CI is in `.github/workflows/eval.yml`.
>>>>>>> 2b26ebb (Add LLM eval pipeline and improved prompt)
