import json
import torch
from torch.utils.data import Dataset

class SFTDataset(Dataset):
    """
    Instruction-following dataset with LOSS MASKING.
    Loss is applied ONLY on the Response tokens.
    """

    def __init__(self, json_path, tokenizer, block_size):
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.tokenizer = tokenizer
        self.block_size = block_size
        self.samples = []

        response_ids = tokenizer.encode("### Response:")

        for ex in data:
            text = (
                f"### Instruction:\n{ex['instruction']}\n\n"
                f"### Input:\n{ex['input']}\n\n"
                f"### Response:\n{ex['output']}\n"
            )

            tokens = tokenizer.encode(text)

            # safe chunking
            for i in range(0, len(tokens) - block_size - 1, block_size):
                chunk = tokens[i:i + block_size + 1]
                if len(chunk) != block_size + 1:
                    continue

                # build loss mask
                mask = torch.zeros(block_size, dtype=torch.float)

                for j in range(len(chunk) - len(response_ids)):
                    if chunk[j:j + len(response_ids)] == response_ids:
                        mask[j + len(response_ids) - 1:] = 1.0
                        break
                else:
                    mask[:] = 1.0  # fallback

                self.samples.append((chunk, mask))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        tokens, mask = self.samples[idx]

        x = torch.tensor(tokens[:-1], dtype=torch.long)
        y = torch.tensor(tokens[1:], dtype=torch.long)

        return x, y, mask