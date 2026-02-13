from fastapi.testclient import TestClient
from backend.app import app
import io

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}

def test_index_document():
    content = b"This is a test document for RAG system."
    files = {"file": ("test.txt", io.BytesIO(content), "text/plain")}
    response = client.post("/index", files=files)
    assert response.status_code == 200
    assert "chunks_indexed" in response.json()

def test_chat():
    payload = {"query": "What is RAG?", "top_k": 3}
    response = client.post("/chat", json=payload)
    assert response.status_code == 200
    assert "answer" in response.json()
    assert "sources" in response.json()
