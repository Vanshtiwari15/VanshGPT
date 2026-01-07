import os
import numpy as np
import torch
import torch.nn as nn

from src.model.transformer import GPT
from src.utils.config_loader import load_config
from src.utils.checkpoint import save_checkpoint, load_checkpoint

# --------------------------------------------------
# Setup
# --------------------------------------------------
cfg = load_config("configs/model.yaml")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", DEVICE)

BATCH_SIZE = 8
SEQ_LEN = cfg["context_length"]

MAX_STEPS = 2500        # safe for small book
LR = 3e-4
WARMUP_STEPS = 200
SAVE_EVERY = 500

CHECKPOINT_DIR = "checkpoints"
RESUME_FROM = None      # set path if you want to resume

# --------------------------------------------------
# Load tokenized data (tiktoken output)
# --------------------------------------------------
tokens = np.load("data/processed/train.npy")
print("Total tokens:", len(tokens))


def get_batch():
    idx = torch.randint(
        0,
        len(tokens) - SEQ_LEN - 1,
        (BATCH_SIZE,)
    )

    x = torch.stack([
        torch.from_numpy(tokens[i:i + SEQ_LEN]).long()
        for i in idx
    ])

    y = torch.stack([
        torch.from_numpy(tokens[i + 1:i + SEQ_LEN + 1]).long()
        for i in idx
    ])

    return x.to(DEVICE), y.to(DEVICE)


# --------------------------------------------------
# Model
# --------------------------------------------------
model = GPT(cfg).to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    betas=(0.9, 0.95),
    weight_decay=0.1
)

loss_fn = nn.CrossEntropyLoss()

# --------------------------------------------------
# Resume (optional)
# --------------------------------------------------
start_step = 0
if RESUME_FROM is not None and os.path.exists(RESUME_FROM):
    start_step = load_checkpoint(
        model,
        optimizer,
        RESUME_FROM,
        DEVICE
    )
    print(f"Resumed from step {start_step}")

# --------------------------------------------------
# Training loop (STEP-BASED)
# --------------------------------------------------
model.train()

for step in range(start_step + 1, MAX_STEPS + 1):
    x, y = get_batch()

    logits = model(x)
    loss = loss_fn(
        logits.view(-1, logits.size(-1)),
        y.view(-1)
    )

    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    # Learning-rate warmup
    if step < WARMUP_STEPS:
        lr = LR * step / WARMUP_STEPS
        for g in optimizer.param_groups:
            g["lr"] = lr

    if step % 100 == 0:
        print(f"step {step:04d} | loss {loss.item():.4f}")

    if step % SAVE_EVERY == 0:
        save_checkpoint(
            model,
            optimizer,
            step,
            f"{CHECKPOINT_DIR}/stage1_step{step}.pt"
        )
        print(f"Saved checkpoint at step {step}")

# --------------------------------------------------
# Final save (weights only)
# --------------------------------------------------
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
torch.save(
    model.state_dict(),
    f"{CHECKPOINT_DIR}/stage1_final.pt"
)

print("✅ Stage-1 pretraining complete")