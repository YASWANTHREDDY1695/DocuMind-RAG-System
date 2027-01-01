# DocuMind

Ask questions about your PDFs and get answers with page citations. DocuMind then checks every citation against the text it retrieved.

## Why check citations?

A language model can cite a page that does not exist or does not say what the answer claims. DocuMind marks each citation:

| Mark | Meaning |
|---|---|
| Green ✓ | The cited page was retrieved, shares at least half of the claim's words, and contains all its numbers |
| Orange "check this" | The page was retrieved, but the wording or a number does not match |
| Red "not in sources" | The cited page was never retrieved |

The check compares words and numbers, so it runs without another model call. It does not understand meaning: a reworded claim can be marked orange, and a sentence that reverses the source's meaning can still pass.

## How it works

```mermaid
graph TD
    A[PDF] --> B[Split into 1,000-character chunks with file and page]
    B --> C[(Chroma index)]
    Q[Question] --> R[Rewrite using chat history]
    R --> E[Search by meaning: embeddings]
    R --> K[Search by wording: BM25]
    C --> E
    C --> K
    E --> F[Merge rankings, keep the top 6]
    K --> F
    F --> L[Groq model answers and cites]
    L --> V[Check each citation]
    V --> U[Streamlit interface]
```

## Search quality

`evals/retrieval.py` asks 24 questions about "Attention Is All You Need" and checks whether the passage containing the answer is found. A second, unrelated PDF was indexed alongside it.

| Search | Passages used | Answer found |
|---|---|---|
| Two passages from every document (previous) | 4 | 19 of 24 |
| Embeddings only | 4 | 20 of 24 |
| Embeddings only | 6 | 21 of 24 |
| Embeddings and BM25 | 4 | 23 of 24 |
| **Embeddings and BM25 (in use)** | 6 | **23 of 24** |

This is a small test on one paper, so treat it as a regression check, not a general benchmark.

## Run it

You need Python 3.11 and a free [Groq API key](https://console.groq.com/).

```bash
git clone https://github.com/YASWANTHREDDY1695/DocuMind-RAG-System.git
cd DocuMind-RAG-System
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-backend.txt
cp .env.example .env               # then add your GROQ_API_KEY
python main.py
```

In a second terminal:

```bash
streamlit run app.py
```

Or with Docker, after creating `.env`: `docker compose up --build`, then open http://localhost:8501.

`requirements.txt` holds only what the interface needs on Streamlit Cloud.

## Test it

```bash
python -m pytest tests                # no API key needed
python scripts/download_sample.py
python -m evals.retrieval             # downloads the embedding model on first use
```

## Before you put it online

- Set `DOCUMIND_API_KEY`. Without it, anyone who can reach the API can read and delete documents.
- The key is shared. There are no user accounts, so everyone using one deployment sees the same documents.
- The interface itself has no login. Put it behind one if the documents are private.
- Questions and the retrieved passages are sent to Groq. Embeddings are computed on your machine.
- Scanned PDFs need OCR first.

`deployment/` has systemd and Nginx files for a single server.
