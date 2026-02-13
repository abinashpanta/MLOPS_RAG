#!/bin/bash
set -e

echo "=== EC2 Instance Setup for RAG System ==="

sudo apt-get update
sudo apt-get install -y python3-pip python3-venv docker.io docker-compose git

sudo systemctl start docker
sudo systemctl enable docker
sudo usermod -aG docker $USER

echo "=== Installing Qdrant ==="
docker run -d -p 6333:6333 -p 6334:6334 \
    -v $(pwd)/qdrant_storage:/qdrant/storage:z \
    qdrant/qdrant

echo "=== Setting up Python environment ==="
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

echo "=== Downloading models ==="
python3 -c "
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
print('Downloading embedding model...')
SentenceTransformer('BAAI/bge-small-en-v1.5')
print('Downloading LLM...')
AutoTokenizer.from_pretrained('Qwen/Qwen2-0.5B')
AutoModelForCausalLM.from_pretrained('Qwen/Qwen2-0.5B')
print('Models downloaded successfully!')
"

echo "=== Setup complete ==="
echo "Run 'source venv/bin/activate' to activate the environment"
echo "Start backend: uvicorn backend.app:app --host 0.0.0.0 --port 8000"
echo "Start frontend: streamlit run frontend/app.py --server.port 8501"
