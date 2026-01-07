import torch
import torch.nn.functional as F

def greedy_sampler(logits):
    return torch.argmax(logits, dim=-1, keepdim=True)

def top_k_sampler(k):
    def sample(logits):
        values, indices = torch.topk(logits, k)
        probs = F.softmax(values, dim=-1)
        idx = torch.multinomial(probs, 1)
        return indices.gather(-1, idx)
    return sample

def nucleus_sampler(p=0.9):
    def sample(logits):
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = probs.cumsum(dim=-1)

        mask = cum_probs <= p
        probs = probs * mask
        probs = probs / probs.sum(dim=-1, keepdim=True)

        idx = torch.multinomial(probs, 1)
        return sorted_idx.gather(-1, idx)
    return sample