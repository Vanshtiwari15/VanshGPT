import torch
from src.model.transformer import GPT
from src.model.generation import generate
from src.model.sampling import top_k_sampler
from src.tokenizer.tiktoken_utils import TikTokenTokenizer
from src.utils.config_loader import load_config

# -------------------------
# Setup
# -------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

cfg = load_config("configs/model.yaml")

model = GPT(cfg).to(device)
model.load_state_dict(
    torch.load("checkpoints/stage1_final.pt", map_location=device)
)
model.eval()

tokenizer = TikTokenTokenizer("gpt2")

# -------------------------
# Prompt
# -------------------------
prompt = "I HAD always thought"
input_ids = torch.tensor(
    [tokenizer.encode(prompt)],
    device=device
)

# -------------------------
# 1️⃣ GREEDY TEST
# -------------------------
print("\n===== GREEDY =====\n")

out_greedy = generate(
    model=model,
    idx=input_ids.clone(),
    max_new_tokens=100,
    context_length=cfg["context_length"],
    temperature=1.0,
    sampler=None
)

print(tokenizer.decode(out_greedy[0].tolist()))

# -------------------------
# 2️⃣ TOP-K TEST
# -------------------------
print("\n===== TOP-K (k=40) =====\n")

sampler = top_k_sampler(40)

topk_out = generate(
    model=model,
    idx=input_ids.clone(),
    max_new_tokens=100,
    context_length=cfg["context_length"],
    temperature=0.8,
    sampler=top_k_sampler(40)
)

print(tokenizer.decode(topk_out[0].tolist()))