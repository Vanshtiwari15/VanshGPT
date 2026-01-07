import sys
import json
from pathlib import Path

import torch
import numpy as np
import faiss
from fastapi import FastAPI
from pydantic import BaseModel

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(project_root))

from src.model.transformer import GPT
from src.utils.config_loader import load_config
from src.rag.rag_pipeline import RAGPipeline
from src.rag.chunker import chunk_text
from src.rag.embedder import Embedder
from src.rag.index_faiss import build_faiss_index


app = FastAPI(title="VanshGPT Stage-1 RAG API")


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 60


class GenerateResponse(BaseModel):
    output: str


device = "cuda" if torch.cuda.is_available() else "cpu"

config_path = project_root / "configs" / "model.yaml"
checkpoint_path = project_root / "checkpoints" / "stage1_final.pt"
book_path = project_root / "data" / "raw" / "book.txt"

cache_dir = project_root / "cache"
cache_dir.mkdir(exist_ok=True)

emb_path = cache_dir / "embeddings.npy"
index_path = cache_dir / "index.faiss"
chunks_path = cache_dir / "chunks.json"


cfg = load_config(str(config_path))
model = GPT(cfg)

checkpoint = torch.load(checkpoint_path, map_location="cpu")
if isinstance(checkpoint, dict):
    if "model" in checkpoint:
        state_dict = checkpoint["model"]
    elif "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
else:
    state_dict = checkpoint

model.load_state_dict(state_dict)
model.to(device)
model.eval()


embedder = Embedder()

if emb_path.exists() and index_path.exists() and chunks_path.exists():
    embeddings = np.load(emb_path)
    index = faiss.read_index(str(index_path))
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
else:
    with open(book_path, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = chunk_text(text, max_tokens=600, overlap=100)
    embeddings = embedder.encode(chunks)

    np.save(emb_path, embeddings)
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f)

    index = build_faiss_index(embeddings)
    faiss.write_index(index, str(index_path))


rag = RAGPipeline(
    model=model,
    index=index,
    chunks=chunks,
    device=device,
    embedder=embedder
)


@app.post("/generate", response_model=GenerateResponse)
def generate_text(req: GenerateRequest):
    output = rag.answer(
        question=req.prompt,
        max_new_tokens=req.max_new_tokens
    )
    return GenerateResponse(output=output)