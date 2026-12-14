"""
PDF Q&A Chatbot using RAG (Retrieval-Augmented Generation)
- Embeddings: sentence-transformers (local, free)
- Vector Store: FAISS (local, free)
- LLM: Groq API (free tier, no credit card needed) - openai/gpt-oss-20b
- UI: Streamlit
"""

import streamlit as st
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
from groq import Groq
import os

# ---------------------------
# Config
# ---------------------------
st.set_page_config(page_title="PDF Q&A Chatbot (RAG)", page_icon="📄", layout="wide")

CHUNK_SIZE = 500       # characters per chunk
CHUNK_OVERLAP = 50     # overlap between chunks
TOP_K = 3              # number of chunks to retrieve

LLM_MODEL = "openai/gpt-oss-20b"
LLM_TIMEOUT_SECONDS = 30.0   # fail fast instead of hanging on a bad connection
LLM_MAX_RETRIES = 2


# ---------------------------
# Cached resources
# ---------------------------
@st.cache_resource
def load_embedding_model():
    """Load the local embedding model (downloaded once, cached)."""
    return SentenceTransformer("all-MiniLM-L6-v2")


def resolve_api_key(typed_key: str = "") -> str:
    """
    Pick the Groq API key: the one typed in the sidebar wins, otherwise fall
    back to the GROQ_API_KEY environment variable (used by CI and servers).
    Strips whitespace, newlines and stray quotes, because a key pasted with a
    trailing newline makes the HTTP request invalid and shows up as a
    misleading "Connection error".
    """
    key = (typed_key or os.environ.get("GROQ_API_KEY", "") or "").strip()
    return key.strip('"').strip("'").strip()


def get_groq_client(api_key: str = ""):
    key = resolve_api_key(api_key)
    if not key:
        raise ValueError(
            "Groq API key is empty. Set the GROQ_API_KEY environment variable "
            "(in GitHub Actions: map it from secrets under `env:`) or enter it in the sidebar."
        )
    return Groq(api_key=key, timeout=LLM_TIMEOUT_SECONDS, max_retries=LLM_MAX_RETRIES)


# ---------------------------
# Helper functions
# ---------------------------
def extract_text_from_pdf(uploaded_file) -> str:
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text() or ""
        text += page_text + "\n"
    return text


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    """Split text into overlapping chunks for better context retrieval."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return [c.strip() for c in chunks if c.strip()]


def build_faiss_index(chunks, embed_model):
    """Embed chunks and build a FAISS index for similarity search."""
    embeddings = embed_model.encode(chunks, show_progress_bar=False)
    embeddings = np.array(embeddings).astype("float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index, embeddings


def retrieve_relevant_chunks(query, chunks, index, embed_model, top_k=TOP_K):
    """Find the most relevant chunks for a given query."""
    query_embedding = embed_model.encode([query]).astype("float32")
    distances, indices = index.search(query_embedding, top_k)
    return [chunks[i] for i in indices[0] if i < len(chunks)]


def format_api_error(e: Exception) -> str:
    """Readable error text. APIConnectionError hides the real reason in __cause__."""
    cause = getattr(e, "__cause__", None)
    msg = f"{type(e).__name__}: {e}"
    if cause is not None:
        msg += f" (cause: {type(cause).__name__}: {cause})"
    return msg


def generate_answer(client, query, context_chunks):
    """Send the query + retrieved context to the LLM (Groq) for an answer."""
    context = "\n\n---\n\n".join(context_chunks)

    prompt = f"""You are a document question-answering assistant. You will be given excerpts retrieved from a PDF and a user question.

How to answer:
1. Read ALL the excerpts carefully. They are pieces of one document, may start or end mid-sentence, and may be out of order. Combine information across excerpts when needed.
2. The document can be anything: a resume, report, research paper, textbook, invoice, contract, manual, handbook, etc. If the question refers to "the student", "the candidate", "the person", "the author", "the company", "this document" or similar, it means whoever or whatever the document is about.
3. Match meaning, not just exact words. Treat synonyms and abbreviations as equal (for example CGPA = GPA = grade, "work history" = "experience", "cost" = "price" = "fee").
4. Answer directly and concisely with the specific facts, numbers, names and dates from the excerpts. Quote exact values; never guess or round.
5. Use ONLY the excerpts. Do not add outside knowledge.
6. If the excerpts only partly answer the question, give what they do say and state what is missing.
7. Only if the answer is truly not in the excerpts, reply exactly: "I couldn't find that information in the document."
8. If the question states something that contradicts the excerpts (a wrong number, name or date), do not accept it. Politely point out what the document actually says.
Excerpts:
{context}

Question: {query}

Answer:"""

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=1500,          # reasoning models spend tokens on thinking too
        reasoning_effort="low",
    )
    return response.choices[0].message.content


# ---------------------------
# Streamlit UI
# ---------------------------
st.title("📄 PDF Q&A Chatbot (RAG)")
st.caption("Upload a PDF, ask questions, and get answers grounded in the document — "
           "powered by local embeddings (sentence-transformers + FAISS) and Groq's free LLM API.")

# Sidebar: API key + setup
with st.sidebar:
    st.header("⚙️ Setup")
    typed_key = st.text_input("Groq API Key", type="password",
                              help="Get a free key at https://console.groq.com/keys. "
                                   "Leave empty to use the GROQ_API_KEY environment variable.")
    api_key = resolve_api_key(typed_key)
    st.markdown("---")
    st.markdown("""
    **How it works (RAG):**
    1. PDF text is split into chunks
    2. Each chunk is converted into an embedding (vector)
    3. Your question is embedded too
    4. FAISS finds the most similar chunks
    5. Those chunks + your question are sent to the LLM
    6. LLM answers based on that context
    """)

# Session state init
if "chunks" not in st.session_state:
    st.session_state.chunks = None
if "index" not in st.session_state:
    st.session_state.index = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# File upload
uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_file is not None:
    if st.button("🔍 Process PDF"):
        with st.spinner("Extracting text and building search index..."):
            text = extract_text_from_pdf(uploaded_file)

            if not text.strip():
                st.error("Couldn't extract text from this PDF. It might be a scanned/image-based PDF.")
            else:
                chunks = chunk_text(text)
                embed_model = load_embedding_model()
                index, _ = build_faiss_index(chunks, embed_model)

                st.session_state.chunks = chunks
                st.session_state.index = index
                st.session_state.chat_history = []

                st.success(f"✅ Processed! Document split into {len(chunks)} chunks. You can now ask questions.")

# Q&A section
if st.session_state.chunks is not None:
    st.markdown("---")
    st.subheader("💬 Ask a question about the document")

    query = st.text_input("Your question:")

    if st.button("Get Answer") and query:
        if not api_key:
            st.warning("⚠️ Please enter your Groq API key in the sidebar (or set GROQ_API_KEY).")
        else:
            with st.spinner("Retrieving relevant context and generating answer..."):
                embed_model = load_embedding_model()
                relevant_chunks = retrieve_relevant_chunks(
                    query, st.session_state.chunks, st.session_state.index, embed_model
                )

                try:
                    client = get_groq_client(api_key)
                    answer = generate_answer(client, query, relevant_chunks)
                except Exception as e:
                    answer = f"Error calling Groq API: {format_api_error(e)}"

                st.session_state.chat_history.append((query, answer, relevant_chunks))

    # Display chat history (most recent first)
    for q, a, retrieved in reversed(st.session_state.chat_history):
        st.markdown(f"**🧑 You:** {q}")
        st.markdown(f"**🤖 Answer:** {a}")
        with st.expander("📌 View retrieved context chunks"):
            for i, chunk in enumerate(retrieved, 1):
                st.markdown(f"**Chunk {i}:**")
                st.text(chunk[:500] + ("..." if len(chunk) > 500 else ""))
        st.markdown("---")
else:
    st.info("👆 Upload a PDF and click 'Process PDF' to get started.")