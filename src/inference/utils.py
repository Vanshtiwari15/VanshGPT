# src/inference/utils.py

STOP_STRINGS = [
    "### Instruction:",
    "### Response:",
    "User:",
    "\n\n\n"
]

def decode_generated(tokenizer, out_idx, input_len):
    gen_ids = out_idx[0][input_len:].tolist()
    return tokenizer.decode(gen_ids)

def apply_stop_strings(text):
    for s in STOP_STRINGS:
        if s in text:
            return text.split(s)[0]
    return text