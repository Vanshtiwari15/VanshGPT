import os
from datasets import load_dataset

print("Loading dataset...")
ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")

out_dir = "data/raw/wikitext"
os.makedirs(out_dir, exist_ok=True)

splits = {
    "train": "wiki.train.raw",
    "validation": "wiki.valid.raw",
    "test": "wiki.test.raw",
}

for split, fname in splits.items():
    print(f"Saving {split} split...")
    path = os.path.join(out_dir, fname)

    with open(path, "w", encoding="utf-8") as f:
        for row in ds[split]:
            text = row["text"].strip()
            if text:
                f.write(text + "\n")

print("DONE: Files saved to data/raw/wikitext/")