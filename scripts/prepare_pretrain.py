import os
import numpy as np

from src.tokenizer.tiktoken_utils import TikTokenTokenizer

# -----------------------
# Paths
# -----------------------
INPUT_FILE = "data/raw/book.txt"
OUTPUT_FILE = "data/processed/train.npy"

os.makedirs("data/processed", exist_ok=True)

# -----------------------
# Load tokenizer
# -----------------------
tokenizer = TikTokenTokenizer()

# -----------------------
# Read book
# -----------------------
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    text = f.read()

print("Book characters:", len(text))


# Tokenize
token_ids = tokenizer.encode(text)

print("Total tokens:", len(token_ids))

# -----------------------
# Save
# -----------------------
np.save(OUTPUT_FILE, np.array(token_ids, dtype=np.int32))

print(f"Saved tokenized data to {OUTPUT_FILE}")
