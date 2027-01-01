from unittest.mock import patch

import pytest
from langchain_community.embeddings import DeterministicFakeEmbedding
from langchain_community.vectorstores import Chroma

import config
from core.ingest import ingest_pdf

PAGES = 2
LINES_PER_PAGE = 30


def build_pdf(pages: int, lines_per_page: int) -> bytes:
    """Builds a small text PDF, so the tests need no downloaded sample file."""
    page_ids = [4 + 2 * i for i in range(pages)]
    kids = " ".join(f"{n} 0 R" for n in page_ids)
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {pages} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, page_id in enumerate(page_ids):
        lines = " ".join(
            f"(Page {i + 1} line {n}: sample text for the ingestion tests.) Tj T*"
            for n in range(lines_per_page)
        )
        stream = f"BT /F1 11 Tf 14 TL 50 780 Td {lines} ET"
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 842] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {page_id + 1} 0 R >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")

    pdf = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += f"{number} 0 obj\n{body}\nendobj\n".encode("ascii")
    xref = len(pdf)
    size = len(objects) + 1
    pdf += f"xref\n0 {size}\n0000000000 65535 f \n".encode("ascii")
    pdf += b"".join(f"{offset:010d} 00000 n \n".encode("ascii") for offset in offsets)
    pdf += f"trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii")
    return pdf


@pytest.fixture
def sample_pdf(tmp_path):
    path = tmp_path / "sample.pdf"
    path.write_bytes(build_pdf(PAGES, LINES_PER_PAGE))
    return str(path)


@patch('core.ingest.get_embeddings')
@patch('core.ingest.Chroma')
def test_chunk_count(mock_chroma, mock_embeddings, sample_pdf):
    chunks = ingest_pdf(sample_pdf)

    # Each page holds more than 1000 characters, so it must be split further
    assert len(chunks) > PAGES
    assert all(len(chunk.page_content) <= 1000 for chunk in chunks)

    # The same chunks are what gets indexed
    mock_chroma.from_documents.assert_called_once()
    assert mock_chroma.from_documents.call_args.kwargs["documents"] == chunks


@patch('core.ingest.get_embeddings')
@patch('core.ingest.Chroma')
def test_metadata_present(mock_chroma, mock_embeddings, sample_pdf):
    chunks = ingest_pdf(sample_pdf)

    # Citations depend on every chunk knowing its file and page
    assert chunks
    for chunk in chunks:
        assert chunk.metadata["source"] == "sample.pdf"
        page = chunk.metadata["page"]
        assert isinstance(page, int)
        assert f"Page {page + 1} line" in chunk.page_content
        assert chunk.metadata["chunk_id"].startswith(f"sample.pdf_p{page}_c")

    assert {chunk.metadata["page"] for chunk in chunks} == set(range(PAGES))
    chunk_ids = [chunk.metadata["chunk_id"] for chunk in chunks]
    assert len(chunk_ids) == len(set(chunk_ids))


@patch('core.ingest.get_embeddings', return_value=DeterministicFakeEmbedding(size=32))
def test_uploading_again_replaces_the_old_version(_, tmp_path):
    path = tmp_path / "sample.pdf"
    path.write_bytes(build_pdf(3, LINES_PER_PAGE))
    ingest_pdf(str(path))
    path.write_bytes(build_pdf(1, LINES_PER_PAGE))
    chunks = ingest_pdf(str(path))

    store = Chroma(persist_directory=config.CHROMA_DB_PATH, embedding_function=DeterministicFakeEmbedding(size=32))
    assert sorted(store.get()["ids"]) == sorted(c.metadata["chunk_id"] for c in chunks)
