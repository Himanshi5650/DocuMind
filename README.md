# DocuMind — Multi-Modal AI Document Intelligence Platform

A production-grade AI backend platform that lets users upload documents (PDFs/images) and ask natural language questions about them using a Retrieval-Augmented Generation (RAG) pipeline.

---

## Features

- Upload PDF and image documents
- Ask questions in plain English and receive AI-powered answers
- RAG pipeline with semantic vector search using pgvector
- Local LLM inference via Ollama (Mistral / Phi3) for zero API cost
- JWT authentication with secure multi-user support
- Async document processing using Celery + Redis
- Self-hosted S3-compatible object storage via MinIO
- Full Docker Compose setup for one-command local deployment

---

## Tech Stack

| Layer | Technology |
|--------|------------|
| Backend | FastAPI, Python 3.11 |
| Database | PostgreSQL + pgvector |
| Vector Search | pgvector (Cosine Similarity) |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| LLM | Ollama + Mistral 7B / Phi3 Mini |
| Task Queue | Celery + Redis |
| Storage | MinIO (S3-Compatible) |
| Auth | JWT (`python-jose`, `bcrypt`) |
| ORM | SQLAlchemy 2.0 Async |
| Containerization | Docker Compose |

---

## Project Structure

```text
DocuMind/
│
├── app/
│   ├── api/
│   ├── core/
│   ├── db/
│   ├── models/
│   ├── schemas/
│   ├── services/
│   ├── workers/
│   └── main.py
│
├── uploads/
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Quick Start

### Prerequisites

- Docker Desktop
- Python 3.11+
- Ollama installed locally

---

### Setup

#### 1. Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/DocuMind.git
cd DocuMind
```

#### 2. Create Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate
```

#### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

#### 4. Setup Environment Variables

```bash
copy .env.example .env
```

Generate a secure secret key:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

Paste generated key into `.env`.

---

#### 5. Start Infrastructure Services

```bash
docker-compose up -d
```

---

#### 6. Pull Ollama Model

```bash
ollama pull phi3:mini
```

---

#### 7. Run FastAPI Server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

---

#### 8. Run Celery Worker

```bash
celery -A app.workers.celery_app worker --loglevel=info --pool=solo -Q documind
```

---

#### 9. (Optional) Run Flower Monitoring

```bash
celery -A app.workers.celery_app flower --port=5555
```

---

## API Workflow

1. **Register User**  
   `POST /api/v1/auth/register`

2. **Login User**  
   `POST /api/v1/auth/login`

3. **Upload Document**  
   `POST /api/v1/documents/upload`

4. **Check Processing Status**  
   `GET /api/v1/documents/{id}/status`

5. **Ask Questions**  
   `POST /api/v1/chat/ask`

---

## Architecture Overview

```text
User Uploads Document
        ↓
Stored in MinIO
        ↓
Celery Worker Processes Document
        ↓
Text Extraction + Chunking
        ↓
Generate Embeddings
        ↓
Store in PostgreSQL + pgvector
        ↓
User Asks Question
        ↓
Semantic Retrieval
        ↓
Prompt Construction
        ↓
Ollama Generates Answer
```

---

## Future Improvements

- OCR support for scanned PDFs/images
- Multi-document chat sessions
- Streaming LLM responses
- Role-based access control
- Kubernetes deployment
- Production CI/CD pipeline

---

## Author

**Your Name Here**  
Machine Learning / AI Engineer

---

## License

This project is licensed under the MIT License.