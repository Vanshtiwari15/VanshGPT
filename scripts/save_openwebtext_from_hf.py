import os
from datasets import load_dataset

print("Loading OpenWebText...")
ds = load_dataset(
    "Skylion007/openwebtext",
    split="train",
    streaming=True  # IMPORTANT: do not download everything
)

out_dir = "data/raw/openwebtext"
os.makedirs(out_dir, exist_ok=True)

out_path = os.path.join(out_dir, "train.raw")

MAX_DOCS = 200_000   # 👈 laptop-friendly
count = 0

with open(out_path, "w", encoding="utf-8") as f:
    for sample in ds:
        text = sample.get("text", "").strip()
        if text:
            f.write(text + "\n")
            count += 1
        if count >= MAX_DOCS:
            break

print(f"Saved {count} documents to {out_path}")