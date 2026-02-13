# RAG Microservices Deployment

Production-grade RAG (Retrieval-Augmented Generation) system with automated deployment.

## Architecture

- **LLM**: Qwen-0.5B
- **Embedding**: BAAI/bge-small-en-v1.5
- **Vector DB**: Qdrant (self-hosted)
- **Backend**: FastAPI
- **Frontend**: Streamlit
- **CI/CD**: GitHub Actions

## Quick Start

### Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Start Qdrant
docker run -d -p 6333:6333 qdrant/qdrant

# Start backend
uvicorn backend.app:app --reload --port 8000

# Start frontend (new terminal)
streamlit run frontend/app.py
```

### Docker Compose

```bash
docker-compose up -d
```

Access:
- Frontend: http://localhost:8501
- Backend API: http://localhost:8000
- Qdrant: http://localhost:6333

## EC2 Deployment

### 1. Launch EC2 Instance
- AMI: Ubuntu 22.04
- Instance Type: t3.large (minimum)
- Security Groups: Open ports 22, 6333, 8000, 8501

### 2. Setup Infrastructure

```bash
# SSH into EC2
ssh -i your-key.pem ubuntu@your-ec2-ip

# Clone repository
git clone https://github.com/your-repo/mlops_rag.git
cd mlops_rag

# Run setup script
chmod +x infrastructure/ec2_setup.sh
./infrastructure/ec2_setup.sh
```

### 3. Configure CloudWatch Logs

```bash
# Install CloudWatch agent
wget https://s3.amazonaws.com/amazoncloudwatch-agent/ubuntu/amd64/latest/amazon-cloudwatch-agent.deb
sudo dpkg -i amazon-cloudwatch-agent.deb

# Configure agent
sudo /opt/aws/amazon-cloudwatch-agent/bin/amazon-cloudwatch-agent-ctl \
    -a fetch-config \
    -m ec2 \
    -s \
    -c file:infrastructure/cloudwatch_config.json
```

## API Endpoints

### POST /index
Index a document (PDF/TXT)

```bash
curl -X POST "http://localhost:8000/index" \
  -F "file=@document.pdf"
```

### POST /chat
Query the RAG system

```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the main topic?", "top_k": 3}'
```

## CI/CD Setup

### GitHub Secrets Required

```
AWS_ACCESS_KEY_ID
AWS_SECRET_ACCESS_KEY
EC2_HOST
EC2_USER
EC2_SSH_KEY
APPRUNNER_SERVICE_ARN (optional)
AMPLIFY_APP_ID (optional)
```

### Deployment Flow

1. Push to `main` branch
2. Run tests
3. Deploy backend to App Runner (optional)
4. Deploy frontend to Amplify (optional)
5. Deploy to EC2 via SSH

## Environment Variables

Copy `.env.example` to `.env` and configure:

```bash
QDRANT_HOST=localhost
QDRANT_PORT=6333
QDRANT_COLLECTION=rag_documents
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
LLM_MODEL=Qwen/Qwen-0.5B
CHUNK_SIZE=500
CHUNK_OVERLAP=50
API_PORT=8000
```

## Monitoring

- CloudWatch Logs: `/aws/rag/backend` and `/aws/rag/frontend`
- Metrics: CPU, Memory, Disk usage
- Health Check: `GET /health`

## Testing

```bash
pytest tests/ -v
```

## Production Considerations

1. **Security**: Use HTTPS, API keys, rate limiting
2. **Scaling**: Use load balancers, auto-scaling groups
3. **Monitoring**: Set up alerts for errors and performance
4. **Backup**: Regular Qdrant data backups
5. **Model Optimization**: Use quantization for faster inference
