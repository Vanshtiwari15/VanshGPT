import tiktoken
import numpy as np
import os

class GPT2Tokenizer:
  def __init__(self, model_name="gpt2"):
    self.enc = tiktoken.get_encoding(model_name)

  def encode(self, text):
    return self.enc.encode(text)

  def decode(self, token_ids):
    return self.enc.decode(token_ids)

  def encode_file(self, in_path, out_path):
    tokens=[]
    with open(in_path, "r", encoding="utf-8") as f:
      for line in f:
        tokens.extend(self.encode(line))

    os.makedirs(os.path.dirname(out_path), exist_ok = True)
    np.save(out_path, np.array(tokens, dtype=np.int32))