import numpy as np
from src.tokenizer.tokenizer import GPT2Tokenizer

tokenizer = GPT2Tokenizer()
MAX_LEN = 512

def build_sft(txt_path, out_path):
    X, Y, MASK = [], [], []

    with open(txt_path, "r", encoding="utf-8") as f:
        blocks = f.read().strip().split("\n\n")

    for block in blocks:
        if "Assistant:" not in block:
            continue

        prompt, response = block.split("Assistant:", 1)
        full_text = prompt + "Assistant:" + response.strip()

        tokens = tokenizer.encode(full_text)[:MAX_LEN]
        x = tokens[:-1]
        y = tokens[1:]

        mask = [0] * len(x)
        prompt_tokens = tokenizer.encode(prompt)

        for i in range(len(prompt_tokens), len(mask)):
            mask[i] = 1

        X.append(x)
        Y.append(y)
        MASK.append(mask)

    np.save(out_path, {"x": X, "y": Y, "mask": MASK})

build_sft(
    "data/instruct/raw.txt",
    "data/processed/instruct_chat.npy"
)