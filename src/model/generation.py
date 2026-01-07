import torch
import torch.nn.functional as F
import tiktoken

# GPT-2 tokenizer (needed for stop condition)
enc = tiktoken.get_encoding("gpt2")


@torch.no_grad()
def generate(
    model,
    idx,
    max_new_tokens,
    context_length,
    temperature=1.0,
    sampler=None,
    repetition_penalty=1.3
):
    """
    Autoregressive text generation for Stage-1 GPT.

    This is designed for:
    - book continuation
    - NOT instruction answering
    """

    model.eval()
    sentence_count = 0

    for _ in range(max_new_tokens):

        # 1️⃣ Crop context to model's block size
        idx_cond = idx[:, -context_length:]

        # 2️⃣ Forward pass
        logits = model(idx_cond)
        logits = logits[:, -1, :]  # last token logits

        # 3️⃣ Repetition penalty (VERY IMPORTANT)
        for token_id in idx[0].tolist():
            logits[:, token_id] /= repetition_penalty

        # 4️⃣ Temperature
        logits = logits / temperature

        # 5️⃣ Sampling strategy
        if sampler is None:
            probs = F.softmax(logits, dim=-1)
            next_token = torch.argmax(probs, dim=-1, keepdim=True)
        else:
            next_token = sampler(logits)

        # 6️⃣ Append token
        idx = torch.cat([idx, next_token], dim=1)

        # 7️⃣ Stop after ~3 sentences (.)
        token_id = next_token.item()
        if token_id == enc.encode(".")[0]:
            sentence_count += 1
            if sentence_count >= 3:
                break

    return idx