import pytest

import config


@pytest.fixture(autouse=True)
def isolated_storage(tmp_path, monkeypatch):
    """Tests never touch the real index, files, chat history, API key or S3 bucket."""
    for name in ("CHROMA_DB_PATH", "DATA_DIR", "HISTORY_DIR"):
        folder = tmp_path / name.lower()
        folder.mkdir()
        monkeypatch.setattr(config, name, str(folder))
    for name in ("API_KEY", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_S3_BUCKET_NAME"):
        monkeypatch.setattr(config, name, "")
