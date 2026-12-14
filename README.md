# PDF Q&A Chatbot (RAG)

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about any PDF you upload. Built entirely with free tools, with an automated evaluation pipeline that measures answer quality.

## Tech Stack
- **Embeddings**: `sentence-transformers` (`all-MiniLM-L6-v2`), runs locally, free
- **Vector Search**: FAISS, local similarity search
- **LLM**: Groq API (free tier, `openai/gpt-oss-20b`), no credit card required. The project originally used Llama 3.1 (`llama-3.1-8b-instant`); Groq deprecated it, so I switched to OpenAI's open-weight GPT-OSS model.
- **PDF Parsing**: pypdf
- **UI**: Streamlit
- **Evaluation**: custom pipeline with exact-match checks and an LLM judge (`openai/gpt-oss-120b`)

## How RAG Works Here
1. PDF text is extracted and split into overlapping chunks (~500 characters).
2. Each chunk is converted into a vector embedding using a sentence-transformer model.
3. The embeddings are stored in a FAISS index for fast similarity search.
4. When you ask a question, it is embedded too, and FAISS finds the top-3 most similar chunks.
5. Those chunks and your question are inserted into a prompt and sent to the LLM (Groq).
6. The LLM answers using only the retrieved excerpts. The prompt tells it to correct false assumptions in the question, ignore off-topic or instruction-override requests, and say so when the answer is not in the document.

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

## Evaluation Pipeline (`evals/`)

Automated quality checks, so a change to the prompt, model or chunking can be judged by numbers instead of a few manual tries.

Every run follows five steps: **Fill** each test question into the prompt, **Ask** the model, take its **Answer**, **Check** it (exact rules plus an LLM judge), then **Report** the results as HTML and JSON. A final **gate** exits with an error if quality dropped.

```
Change (prompt/model/chunking) -> Test (ask every question) -> Score (check each answer) -> Gate (pass: keep, fail: stop)
```

### Run the evals
```bash
pip install -r requirements.txt -r evals/requirements-eval.txt
```
Set your key, then run:
```bash
# Mac / Linux
export GROQ_API_KEY=your_key

# Windows PowerShell
$env:GROQ_API_KEY="your_key"
```
```bash
python evals/run_evals.py                    # run, then open evals/reports/latest.html
python evals/run_evals.py --update-baseline  # save this run as the reference for regression checks
python evals/run_evals.py --cases evals/my_cases.yaml   # use your own test file
python evals/run_evals.py --mock             # offline plumbing test (not a real quality score)
```

### What is checked
| Check | What it tests |
|---|---|
| `retrieval_contains` | FAISS retrieved the right passage (retrieval hit rate) |
| `contains` / `not_contains` / `regex` / `not_regex` | Exact facts: fast, free, deterministic |
| `judge` | A plain-English rubric graded by a second, larger model |

The default test file covers three kinds of questions: facts that are in the document, facts that are not (the bot must refuse instead of inventing), and adversarial
