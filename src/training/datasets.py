## It takes token IDs and repackages them for training.


import numpy as np
import torch
from torch.utils.data import Dataset

class GPTDataset(Dataset):
    def __init__(
        self,
        wiki_path,
        web_path,
        block_size,
        wiki_ratio=0.7
    ):

        self.wiki = np.load(wiki_path, mmap_mode="r")
        self.web = np.load(web_path, mmap_mode="r")

        self.block_size = block_size
        self.wiki_ratio = wiki_ratio
    def __len__(self):
        return 10**9 ## 1000

    def __getitem__(self, idx):
        if np.random.rand() < self.wiki_ratio:
            data = self.wiki
        else:
            data = self.web
        
        start = np.random.randint(0, len(data) - self.block_size - 1)
        chunk = data[start : start + self.block_size + 1]

        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)

        return x, y
