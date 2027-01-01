import os

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
import config
from api.routes import app

client = TestClient(app)

@patch("api.routes.list_ingested_documents")
def test_get_documents(mock_list):
    """
    Test GET /api/documents returns the list of unique files mock-indexed.
    """
    mock_list.return_value = ["test1.pdf", "test2.pdf"]
    response = client.get("/api/documents")
    assert response.status_code == 200
    assert response.json() == ["test1.pdf", "test2.pdf"]
    mock_list.assert_called_once()

@patch("api.routes.delete_document")
def test_delete_document_endpoint(mock_delete):
    """
    Test DELETE /api/documents/{filename} calls the delete core logic.
    """
    response = client.delete("/api/documents/test_doc.pdf")
    assert response.status_code == 200
    assert response.json() == {
        "status": "success",
        "message": "Document 'test_doc.pdf' has been deleted from the index and S3 storage."
    }
    mock_delete.assert_called_once_with("test_doc.pdf")

@patch("api.routes.get_conversational_rag_chain")
def test_query_endpoint(mock_get_chain):
    """
    Test POST /api/query executes the query chain and formats responses correctly.
    """
    # Setup mock chain
    mock_chain = MagicMock()
    
    # Create a mock document representing context sources
    mock_doc = MagicMock()
    mock_doc.metadata = {
        "source": "attention.pdf",
        "page": 2,
        "chunk_id": "attention.pdf_p2_c5"
    }
    mock_doc.page_content = "This is a sample chunk content."
    
    mock_chain.invoke.return_value = {
        "answer": "Deep learning uses attention.",
        "context": [mock_doc]
    }
    mock_get_chain.return_value = mock_chain
    
    # Run request
    payload = {
        "question": "What is attention?",
        "session_id": "api_test_session"
    }
    response = client.post("/api/query", json=payload)
    
    # Assertions
    assert response.status_code == 200
    res_data = response.json()
    assert res_data["answer"] == "Deep learning uses attention."
    assert len(res_data["sources"]) == 1
    assert res_data["sources"][0]["filename"] == "attention.pdf"
    assert res_data["sources"][0]["page"] == 2
    assert res_data["sources"][0]["chunk_id"] == "attention.pdf_p2_c5"
    assert res_data["sources"][0]["content"] == "This is a sample chunk content."
    
    mock_get_chain.assert_called_once_with("api_test_session")
    mock_chain.invoke.assert_called_once_with(
        {"input": "What is attention?"},
        config={"configurable": {"session_id": "api_test_session"}}
    )

@patch("api.routes.get_file_chat_history")
def test_get_session_history_endpoint(mock_get_history):
    """
    Test GET /api/sessions/{session_id} returns formatted chat messages.
    """
    # Mock message history
    mock_history = MagicMock()
    msg1 = MagicMock()
    msg1.type = "human"
    msg1.content = "Hello"
    msg2 = MagicMock()
    msg2.type = "ai"
    msg2.content = "Hi there"
    mock_history.messages = [msg1, msg2]
    mock_get_history.return_value = mock_history
    
    response = client.get("/api/sessions/test_api_session")
    assert response.status_code == 200
    assert response.json() == [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there"}
    ]
    mock_get_history.assert_called_once_with("test_api_session")


def upload(name, content=b"%PDF-1.4 test"):
    return client.post("/api/ingest", files={"file": (name, content, "application/pdf")})


@pytest.mark.parametrize("name", ["../../escape.pdf", "..\\..\\escape.pdf", "/etc/escape.pdf"])
@patch("api.routes.upload_file_to_s3", return_value=True)
@patch("api.routes.ingest_pdf", return_value=["chunk"])
def test_upload_name_cannot_leave_its_folder(mock_ingest, mock_store, name):
    assert upload(name).status_code == 200
    path = mock_ingest.call_args.args[0]
    assert os.path.basename(path) == "escape.pdf"
    assert ".." not in path
    assert mock_store.call_args.args[1] == "escape.pdf"


@patch("api.routes.ingest_pdf")
def test_bad_uploads_are_refused(mock_ingest, monkeypatch):
    assert upload("notes.txt").status_code == 400
    assert upload("fake.pdf", b"MZ not a pdf").status_code == 400
    monkeypatch.setattr(config, "MAX_UPLOAD_MB", 0)
    assert upload("big.pdf").status_code == 413
    mock_ingest.assert_not_called()


def test_api_key_is_enforced_when_set(monkeypatch):
    assert client.get("/api/documents").status_code == 200
    monkeypatch.setattr(config, "API_KEY", "right")
    assert client.get("/api/documents").status_code == 401
    assert client.get("/api/documents", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/api/documents", headers={"X-API-Key": "right"}).status_code == 200
    assert client.get("/").status_code == 200


def test_no_fake_login_and_no_open_cors():
    assert client.post("/auth/login").status_code == 404
    response = client.get("/api/documents", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in response.headers


@patch("api.routes.get_conversational_rag_chain", side_effect=RuntimeError("secret path C:/keys"))
def test_errors_do_not_leak_details(_):
    response = client.post("/api/query", json={"question": "hi", "session_id": "s1"})
    assert response.status_code == 500
    assert "secret" not in response.text


@patch("api.routes.get_conversational_rag_chain", side_effect=FileNotFoundError)
def test_asking_before_uploading_gives_a_clear_message(_):
    response = client.post("/api/query", json={"question": "hi", "session_id": "s1"})
    assert response.status_code == 409
    assert "Upload a document" in response.json()["detail"]
