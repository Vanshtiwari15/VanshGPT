import tiktoken

# GPT-2 tokenizer (same family as your model)
enc = tiktoken.get_encoding("gpt2")

def chunk_text(text, max_tokens=800, overlap=100):
    """
    Split text into overlapping chunks using GPT-2 tokens.

    Why token-based?
    Because LLM context limits are token-based, not character-based.
    """

    tokens = enc.encode(text)
    chunks = []

    start = 0
    while start < len(tokens):
        end = start + max_tokens
        chunk_tokens = tokens[start:end]
        chunk_text = enc.decode(chunk_tokens)
        chunks.append(chunk_text)

        # move window with overlap
        start += max_tokens - overlap

    return chunks