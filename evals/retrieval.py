"""Does search find the passage that holds the answer?

Each question has a phrase that only a correct passage contains. Run from the project root:
    python -m evals.retrieval
It indexes the PDFs in data/ into a temporary folder, so your own index is not touched.
"""
import glob
import os
import re
import sys
import tempfile

import config

QUESTIONS = [
    ("How many identical layers are in the encoder?", "stack of N = 6 identical layers"),
    ("What is the dimension of the model's outputs?", "produce outputs of dimension dmodel = 512"),
    ("Why are dot products scaled by the square root of dk?", "extremely small gradients"),
    ("How many attention heads run in parallel?", "h = 8 parallel attention layers"),
    ("What is the inner-layer dimensionality of the feed-forward network?", "dff = 2048"),
    ("How does the model know word order without recurrence?", "inject some information about the relative or absolute position"),
    ("Which functions are used for positional encoding?", "sine and cosine functions"),
    ("How many sentence pairs are in the English-German training data?", "4.5 million sentence pairs"),
    ("What vocabulary size was used for English-French?", "32000"),
    ("What hardware was the model trained on?", "8 NVIDIA P100 GPUs"),
    ("How long did the big models take to train?", "3.5 days"),
    ("Which optimizer was used?", "Adam optimizer"),
    ("How many warmup steps were used?", "warmup_steps = 4000"),
    ("What dropout rate did the base model use?", "Pdrop = 0.1"),
    ("What value of label smoothing was employed?", "label smoothing of value"),
    ("What BLEU score did the model reach on English-to-German?", "28.4 BLEU"),
    ("What BLEU score did it get on English-to-French?", "41.8"),
    ("What beam size was used for inference?", "beam size of 4"),
    ("What stops the decoder from looking at future words?", "prevent positions from attending to subsequent positions"),
    ("What is self-attention?", "relating different positions of a single sequence"),
    ("Does the Transformer work on tasks other than translation?", "constituency parsing"),
    ("How large was the WSJ training set for parsing?", "40K training sentences"),
    ("Where can I find the code?", "github.com/tensorflow/tensor2tensor"),
    ("What are the limits of recurrent models?", "precludes parallelization"),
]


def squash(text: str) -> str:
    return re.sub(r"[\s\-]+", "", text).lower()


def score(search, k):
    """Returns (share of questions answered within k passages, mean reciprocal rank)."""
    hits, reciprocal, missed = 0, 0.0, []
    for question, phrase in QUESTIONS:
        ranks = [i for i, d in enumerate(search(question)[:k], 1) if squash(phrase) in squash(d.page_content)]
        hits += bool(ranks)
        reciprocal += 1 / ranks[0] if ranks else 0
        if not ranks:
            missed.append(question)
    return hits, reciprocal / len(QUESTIONS), missed


def main():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        config.CHROMA_DB_PATH = folder
        from core.ingest import ingest_pdf
        from core.retriever import HybridRetriever, get_vector_store

        for path in sorted(glob.glob(os.path.join(config.DATA_DIR, "*.pdf"))):
            ingest_pdf(path)
        store = get_vector_store()
        stored = store.get(include=["documents", "metadatas"])
        sources = sorted({m["source"] for m in stored["metadatas"]})
        text = squash(" ".join(stored["documents"]))
        absent = [p for _, p in QUESTIONS if squash(p) not in text]
        if absent:
            sys.exit(f"These phrases are not in the indexed PDFs: {absent}. Run scripts/download_sample.py first.")

        def per_document(q):  # the earlier approach: two passages from every document
            return [d for s in sources for d in store.similarity_search(q, k=2, filter={"source": s})]

        print(f"\n{len(QUESTIONS)} questions, {len(stored['documents'])} chunks, documents: {len(sources)}")
        for name, search, k in [
            ("2 per document", per_document, 2 * len(sources)),
            ("embeddings, top 4", lambda q: store.similarity_search(q, k=4), 4),
            (f"embeddings, top {config.TOP_K}", lambda q: store.similarity_search(q, k=config.TOP_K), config.TOP_K),
            ("hybrid, top 4", HybridRetriever(k=4).invoke, 4),
            (f"hybrid, top {config.TOP_K} (in use)", HybridRetriever(k=config.TOP_K).invoke, config.TOP_K),
        ]:
            hits, mrr, missed = score(search, k)
            print(f"{name:28} found {hits}/{len(QUESTIONS)}   MRR {mrr:.2f}   missed: {'; '.join(missed) or 'none'}")


if __name__ == "__main__":
    main()
