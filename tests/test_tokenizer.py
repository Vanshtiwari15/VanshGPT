from src.tokenizer.tokenizer import GPT2Tokenizer

tok = GPT2Tokenizer("gpt2")

text = "Hello world"
ids = tok.encode(text)
out = tok.decode(ids)

print("IDS:", ids)
print("DECODE:", out)