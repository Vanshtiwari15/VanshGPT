import torch
from src.utils.config_loader import load_config
from src.model.layers import TransformerBlock, LayerNorm
from src.model.transformer import GPT

cfg = load_config("configs/model.yaml")

model = GPT(cfg)

# fake token ids
idx = torch.randint(0, cfg["vocab_size"], (2, cfg["context_length"]))

logits = model(idx)

print("Input shape :", idx.shape)
print("Output shape:", logits.shape)


# ---- Loss test ----
targets = torch.randint(
    0, cfg["vocab_size"],
    (2, cfg["context_length"])
)

loss_fn = torch.nn.CrossEntropyLoss()

loss = loss_fn(
    logits.view(-1, cfg["vocab_size"]),
    targets.view(-1)
)

print("Loss:", loss.item())

# ---- Backward test ----
loss.backward()
print("Backward pass OK")