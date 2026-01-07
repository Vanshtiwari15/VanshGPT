import torch
import torch.nn.functional as F
import math

@torch.no_grad()
def evaluate_perplexity(model, tokens, ctx, batch_size, steps, device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for _ in range(steps):
        idx = torch.randint(0, len(tokens) - ctx - 1, (batch_size,))

        x = torch.stack([
            torch.from_numpy(tokens[i:i+ctx]).long()
            for i in idx
        ]).to(device)

        y = torch.stack([
            torch.from_numpy(tokens[i+1:i+ctx+1]).long()
            for i in idx
        ]).to(device)

        logits = model(x)

        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            y.view(-1),
            reduction="sum"
        )

        total_loss += loss.item()
        total_tokens += y.numel()

    avg_loss = total_loss / total_tokens
    perplexity = math.exp(avg_loss)

    return avg_loss, perplexity