import torch

from src.model.transformer import GPT
from src.utils.config_loader import load_config

from src.rag.chunker import chunk_text
from src.rag.embedder import Embedder
from src.rag.index_faiss import build_faiss_index
from src.rag.rag_pipeline import RAGPipeline


# --------------------------------------------------
# Device
# --------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] Using device: {device}")


# --------------------------------------------------
# Load Stage-1 GPT model
# --------------------------------------------------
print("[INFO] Loading model config...")
cfg = load_config("configs/model.yaml")

print("[INFO] Initializing model...")
model = GPT(cfg)

print("[INFO] Loading checkpoint...")
checkpoint = torch.load("checkpoints/stage1_final.pt", map_location="cpu")

# robust loading
if isinstance(checkpoint, dict):
    if "model" in checkpoint:
        state_dict = checkpoint["model"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint
else:
    state_dict = checkpoint

model.load_state_dict(state_dict)
model.to(device)
model.eval()

print("[INFO] Model loaded successfully.")


# --------------------------------------------------
# Load book text
# --------------------------------------------------
print("[INFO] Loading book text...")
with open("data/raw/book.txt", "r", encoding="utf-8") as f:
    text = f.read()


# --------------------------------------------------
# Chunk book (token-aware)
# --------------------------------------------------
print("[INFO] Chunking book...")
chunks = chunk_text(text, max_tokens=600, overlap=100)
print(f"[INFO] Created {len(chunks)} chunks.")


# --------------------------------------------------
# Embed chunks
# --------------------------------------------------
print("[INFO] Embedding chunks...")
embedder = Embedder()
embeddings = embedder.encode(chunks)


# --------------------------------------------------
# Build FAISS index
# --------------------------------------------------
print("[INFO] Building FAISS index...")
index = build_faiss_index(embeddings)
print("[INFO] FAISS index ready.")


# --------------------------------------------------
# Create RAG pipeline
# --------------------------------------------------
rag = RAGPipeline(
    model=model,
    index=index,
    chunks=chunks,
    device=device
)


# --------------------------------------------------
# CONTINUATION-STYLE PROMPT (IMPORTANT)
# --------------------------------------------------
prompt = (
    "The narrator reflects on Jack Gisburn’s early reputation and feels that"
)

print("\n[PROMPT]")
print(prompt)

print("\n[MODEL CONTINUATION]\n")

output = rag.answer(
    question=prompt,
    max_new_tokens=180,
    top_k=3
)

print(output)