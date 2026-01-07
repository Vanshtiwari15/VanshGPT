import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.model.transformer import GPT
from src.utils.config_loader import load_config
from src.training.optimizer import build_optimizer
from src.tokenizer.tiktoken_utils import TikTokenTokenizer
from src.training.datasets import SFTDataset

# --------------------------------------------------
# Setup
# --------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

model_cfg = load_config("configs/model.yaml")
sft_cfg = load_config("configs/finetune.yaml")

tokenizer = TikTokenTokenizer("gpt2")

# IMPORTANT: always trust model block size
block_size = model_cfg["context_length"]

# --------------------------------------------------
# Datasets
# --------------------------------------------------
train_dataset = SFTDataset(
    sft_cfg["train_file"],
    tokenizer,
    block_size
)

val_dataset = SFTDataset(
    sft_cfg["val_file"],
    tokenizer,
    block_size
)

train_loader = DataLoader(
    train_dataset,
    batch_size=sft_cfg["batch_size"],
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=sft_cfg["batch_size"],
    shuffle=False
)

# --------------------------------------------------
# Model
# --------------------------------------------------
model = GPT(model_cfg).to(device)
model.load_state_dict(
    torch.load("checkpoints/stage1_final.pt", map_location=device)
)

optimizer = build_optimizer(
    model,
    lr=float(sft_cfg["learning_rate"]),
    weight_decay=sft_cfg["weight_decay"]
)

# --------------------------------------------------
# Training
# --------------------------------------------------
for epoch in range(sft_cfg["epochs"]):
    model.train()
    total_train_loss = 0.0

    for step, (x, y, mask) in enumerate(train_loader):
        x = x.to(device)
        y = y.to(device)
        mask = mask.to(device)

        logits = model(x)
        logits = logits.view(-1, logits.size(-1))
        y = y.view(-1)
        mask = mask.view(-1)

        loss = F.cross_entropy(
            logits,
            y,
            reduction="none"
        )

        loss = (loss * mask).sum() / mask.sum()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_train_loss += loss.item()

        if step % sft_cfg["log_every"] == 0:
            print(f"Epoch {epoch+1} | Step {step} | Loss {loss.item():.4f}")

    avg_train = total_train_loss / len(train_loader)

    # ---------------- Validation ----------------
    model.eval()
    total_val_loss = 0.0

    with torch.no_grad():
        for x, y, mask in val_loader:
            x = x.to(device)
            y = y.to(device)
            mask = mask.to(device)

            logits = model(x)
            logits = logits.view(-1, logits.size(-1))
            y = y.view(-1)
            mask = mask.view(-1)

            loss = F.cross_entropy(
                logits,
                y,
                reduction="none"
            )

            loss = (loss * mask).sum() / mask.sum()
            total_val_loss += loss.item()

    avg_val = total_val_loss / len(val_loader)

    print(
        f"Epoch {epoch+1} DONE | "
        f"Train Loss: {avg_train:.4f} | "
        f"Val Loss: {avg_val:.4f}"
    )

# --------------------------------------------------
# Save
# --------------------------------------------------
save_path = f"{sft_cfg['save_dir']}/{sft_cfg['save_name']}"
torch.save(model.state_dict(), save_path)
print(f"✅ SFT model saved to {save_path}")