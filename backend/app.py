# from fastapi import FastAPI, UploadFile, File, HTTPException
# from fastapi.middleware.cors import CORSMiddleware
# from pydantic import BaseModel
# from qdrant_client import QdrantClient
# from qdrant_client.models import Distance, VectorParams, PointStruct
# from sentence_transformers import SentenceTransformer
# from transformers import AutoTokenizer, AutoModelForCausalLM
# import torch
# import PyPDF2
# import io
# import os
# from typing import List
# import uuid

# app = FastAPI(title="RAG API")

# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
# QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
# COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "rag_documents")
# EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
# LLM_MODEL_NAME = os.getenv("LLM_MODEL", "Qwen/Qwen2-0.5B")
# CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
# CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))

# qdrant_client = None
# embedding_model = None
# tokenizer = None
# llm_model = None

# def get_qdrant():
#     global qdrant_client
#     if qdrant_client is None:
#         qdrant_client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
#         collections = qdrant_client.get_collections().collections
#         if not any(c.name == COLLECTION_NAME for c in collections):
#             qdrant_client.create_collection(
#                 collection_name=COLLECTION_NAME,
#                 vectors_config=VectorParams(size=384, distance=Distance.COSINE)
#             )
#     return qdrant_client

# def get_embedding_model():
#     global embedding_model
#     if embedding_model is None:
#         embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
#     return embedding_model

# def get_llm():
#     global tokenizer, llm_model
#     if tokenizer is None:
#         tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME, trust_remote_code=True)
#         llm_model = AutoModelForCausalLM.from_pretrained(LLM_MODEL_NAME, trust_remote_code=True, torch_dtype=torch.float32, device_map="cpu")
#     return tokenizer, llm_model

# def extract_text(file_content: bytes, filename: str) -> str:
#     if filename.endswith('.pdf'):
#         pdf_reader = PyPDF2.PdfReader(io.BytesIO(file_content))
#         return " ".join(page.extract_text() for page in pdf_reader.pages)
#     return file_content.decode('utf-8')

# def chunk_text(text: str) -> List[str]:
#     words = text.split()
#     chunks = []
#     for i in range(0, len(words), CHUNK_SIZE - CHUNK_OVERLAP):
#         chunk = " ".join(words[i:i + CHUNK_SIZE])
#         if chunk:
#             chunks.append(chunk)
#     return chunks

# class ChatRequest(BaseModel):
#     query: str
#     top_k: int = 3

# @app.post("/index")
# async def index_document(file: UploadFile = File(...)):
#     try:
#         content = await file.read()
#         text = extract_text(content, file.filename)
#         chunks = chunk_text(text)
        
#         model = get_embedding_model()
#         embeddings = model.encode(chunks)
        
#         points = [
#             PointStruct(
#                 id=str(uuid.uuid4()),
#                 vector=embedding.tolist(),
#                 payload={"text": chunk, "filename": file.filename}
#             )
#             for chunk, embedding in zip(chunks, embeddings)
#         ]
        
#         client = get_qdrant()
#         client.upsert(collection_name=COLLECTION_NAME, points=points)
        
#         return {"status": "success", "chunks_indexed": len(chunks), "filename": file.filename}
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))

# @app.post("/chat")
# async def chat(request: ChatRequest):
#     try:
#         model = get_embedding_model()
#         query_embedding = model.encode(request.query)
        
#         client = get_qdrant()
#         search_results = client.search(
#             collection_name=COLLECTION_NAME,
#             query_vector=query_embedding.tolist(),
#             limit=request.top_k
#         )
        
#         context = "\n\n".join([hit.payload["text"] for hit in search_results])
        
#         prompt = f"Context:\n{context}\n\nQuestion: {request.query}\n\nAnswer:"
        
#         tok, model = get_llm()
#         inputs = tok(prompt, return_tensors="pt", max_length=512, truncation=True)
#         outputs = model.generate(**inputs, max_new_tokens=150, temperature=0.7)
#         response = tok.decode(outputs[0], skip_special_tokens=True)
        
#         answer = response.split("Answer:")[-1].strip()
        
#         return {
#             "answer": answer,
#             "sources": [{"text": hit.payload["text"][:200], "score": hit.score} for hit in search_results]
#         }
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))

# @app.get("/health")
# async def health():
#     return {"status": "Its working"}
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import PyPDF2
import io
import os
from typing import List
import uuid

app = FastAPI(title="RAG QA API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "rag_documents")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
LLM_MODEL_NAME = os.getenv("LLM_MODEL", "Qwen/Qwen2-0.5B")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))

qdrant_client = None
embedding_model = None
tokenizer = None
llm_model = None


def get_qdrant():
    global qdrant_client
    if qdrant_client is None:
        qdrant_client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        collections = qdrant_client.get_collections().collections
        if not any(c.name == COLLECTION_NAME for c in collections):
            qdrant_client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=384, distance=Distance.COSINE),
            )
    return qdrant_client


def get_embedding_model():
    global embedding_model
    if embedding_model is None:
        embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return embedding_model


def get_llm():
    global tokenizer, llm_model
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME, trust_remote_code=True)
        llm_model = AutoModelForCausalLM.from_pretrained(
            LLM_MODEL_NAME,
            trust_remote_code=True,
            torch_dtype=torch.float32,
            device_map="cpu",
        )
    return tokenizer, llm_model


def extract_text(file_content: bytes, filename: str) -> str:
    if filename.endswith(".pdf"):
        pdf_reader = PyPDF2.PdfReader(io.BytesIO(file_content))
        return " ".join(page.extract_text() or "" for page in pdf_reader.pages)
    return file_content.decode("utf-8")


def chunk_text(text: str) -> List[str]:
    words = text.split()
    chunks = []
    for i in range(0, len(words), CHUNK_SIZE - CHUNK_OVERLAP):
        chunk = " ".join(words[i : i + CHUNK_SIZE])
        if chunk:
            chunks.append(chunk)
    return chunks


class ChatRequest(BaseModel):
    query: str
    top_k: int = 3


@app.post("/index")
async def index_document(file: UploadFile = File(...)):
    try:
        content = await file.read()
        text = extract_text(content, file.filename)
        chunks = chunk_text(text)

        embed_model = get_embedding_model()
        embeddings = embed_model.encode(chunks)

        points = [
            PointStruct(
                id=str(uuid.uuid4()),
                vector=embedding.tolist(),
                payload={"text": chunk, "filename": file.filename},
            )
            for chunk, embedding in zip(chunks, embeddings)
        ]

        client = get_qdrant()
        client.upsert(collection_name=COLLECTION_NAME, points=points)

        return {
            "status": "success",
            "chunks_indexed": len(chunks),
            "filename": file.filename,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat")
async def chat(request: ChatRequest):
    try:
        # Embed the query
        embed_model = get_embedding_model()
        query_embedding = embed_model.encode(request.query)

        # Retrieve relevant chunks from Qdrant
        client = get_qdrant()
        search_results = client.search(
            collection_name=COLLECTION_NAME,
            query_vector=query_embedding.tolist(),
            limit=request.top_k,
        )

        context = "\n\n".join(hit.payload["text"] for hit in search_results)

        # Strong QA system prompt
        tok, llm = get_llm()

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a question-answering AI that must answer ONLY using the provided context. "
                    "If the answer is not contained in the context, reply with: "
                    "'I don't know based on the provided documents.' "
                    "Be concise and factual."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {request.query}",
            },
        ]

        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt")

        outputs = llm.generate(**inputs, max_new_tokens=150, temperature=0.3)
        response = tok.decode(outputs[0], skip_special_tokens=True)

        answer = response.split("assistant")[-1].strip()

        return {
            "answer": answer,
            "sources": [
                {"text": hit.payload["text"][:200], "score": hit.score}
                for hit in search_results
            ],
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/default")
async def default_message():
    return {
        "message": "RAG QA API is running.",
        "usage": {
            "index": "POST /index → upload a PDF or text file to index",
            "chat": "POST /chat → ask questions from indexed documents",
            "health": "GET /health → check server status"
        }
    }


@app.get("/health")
async def health():
    return {"status": "Its working"}
