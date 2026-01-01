import torch
from torch.utils.data import DataLoader
from src.model.transformer import GPT
from src.training.datasets import GPTDataset
from src.utils.config_loader import load_config

cfg = load_config("configs/model.yaml")

device="cpu"
model = GPT(cfg).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
loss_fn = torch.nn.CrossEntropyLoss()

dataset = GPTDataset(
    wiki_path="data/processed/wiki_train.npy", 
    web_path="data/processed/web_train.npy",  # dummy
    block_size=cfg["context_length"],
    wiki_ratio=1.0
    )
loader = DataLoader(dataset, batch_size = 2, shuffle=False) ## True in training

x, y = next(iter(loader))
x = x.to(device)
y = y.to(device)

model.train()


## For one batch
for step in range(50):
    logits = model(x)

    loss = loss_fn(
        logits.view(-1, cfg["vocab_size"]),
        y.view(-1)
    )

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"step {step:02d} | loss {loss.item():.4f}")