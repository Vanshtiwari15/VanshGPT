import torch
import tiktoken

from .retriever import retrieve
from .embedder import Embedder
from src.model.generation import generate

enc = tiktoken.get_encoding("gpt2")


def build_prompt(contexts, continuation_prompt):
    context = contexts[0].strip()
    return context + "\n\n" + continuation_prompt.strip() + " "


class RAGPipeline:
    def __init__(self, model, index, chunks, device, embedder=None):
        self.model = model
        self.index = index
        self.chunks = chunks
        self.device = device

        # ✅ reuse embedder if provided
        self.embedder = embedder if embedder is not None else Embedder()

        self.model.eval()

    @torch.no_grad()
    def answer(self, question, max_new_tokens=60, top_k=4):
        contexts = retrieve(
            query=question,
            embedder=self.embedder,
            index=self.index,
            chunks=self.chunks,
            k=top_k
        )

        prompt = build_prompt(contexts, question)

        input_ids = enc.encode(prompt)
        input_ids = torch.tensor([input_ids], device=self.device)

        output_ids = generate(
            model=self.model,
            idx=input_ids,
            max_new_tokens=max_new_tokens,
            context_length=self.model.block_size,
            temperature=1.0,
            sampler=None
        )

        return enc.decode(output_ids[0].tolist())