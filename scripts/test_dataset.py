from src.training.datasets import GPTDataset

ds = GPTDataset(
    wiki_path="data/processed/wiki_train.npy",
    web_path="data/processed/openweb_train.npy",
    block_size=128
)

x, y = ds[0]
print(x.shape, y.shape)