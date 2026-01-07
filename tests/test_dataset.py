import numpy as np
np.save("data/processed/web_train.npy", np.load("data/processed/wiki_train.npy")) ## Fake placeholder hai ye
from src.training.datasets import GPTDataset

ds = GPTDataset(
    wiki_path="data/processed/wiki_train.npy",
    web_path="data/processed/web_train.npy",
    block_size=8,
    wiki_ratio=1.0   # sirf wiki use hoga test ke liye
)

x, y = ds[0]

print("x:", x)
print("y:", y)
print("x shape:", x.shape)
print("y shape:", y.shape)