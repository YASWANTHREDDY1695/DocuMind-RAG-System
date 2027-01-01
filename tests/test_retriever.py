import pytest
from langchain_community.embeddings import DeterministicFakeEmbedding
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

import config
from core import retriever


@pytest.fixture
def index(monkeypatch):
    fake = DeterministicFakeEmbedding(size=32)
    monkeypatch.setattr(retriever, "get_embeddings", lambda: fake)
    docs = [Document(page_content=f"Filler paragraph number {i} about gardens.", metadata={"source": "a.pdf", "page": i, "chunk_id": f"a{i}"}) for i in range(30)]
    docs.append(Document(page_content="Invoice code ZX-4471 was approved.", metadata={"source": "a.pdf", "page": 30, "chunk_id": "a30"}))
    docs.append(Document(page_content="A second file about rivers.", metadata={"source": "b.pdf", "page": 0, "chunk_id": "b0"}))
    Chroma.from_documents(docs, fake, persist_directory=config.CHROMA_DB_PATH)


def test_exact_codes_are_found_even_when_embeddings_miss_them(index):
    found = retriever.get_retriever(k=6).invoke("What happened to ZX-4471?")
    assert len(found) == 6
    hit = next(d for d in found if "ZX-4471" in d.page_content)
    assert hit.metadata["page_number"] == 31


def test_questions_about_every_document_cover_every_document(index):
    assert {d.metadata["source"] for d in retriever.get_retriever(k=2).invoke("Summarise all the documents about gardens")} == {"a.pdf", "b.pdf"}


def test_an_empty_index_is_an_error_not_an_empty_answer():
    with pytest.raises(FileNotFoundError):
        retriever.get_retriever().invoke("anything")
