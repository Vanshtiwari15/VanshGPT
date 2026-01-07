from src.tokenizer.tokenizer import GPT2Tokenizer

tokenizer = GPT2Tokenizer()

## WikiText
tokenizer.encode_file(
    "data/raw/wikitext/wiki.train.small.raw",
    "data/processed/wiki_train.npy"
)

tokenizer.encode_file(
    "data/raw/wikitext/wiki.valid.raw",
    "data/processed/wiki_valid.npy"
)

tokenizer.encode_file(
    "data/raw/wikitext/wiki.test.raw",
    "data/processed/wiki_test.npy"
)

## OpenWebText
tokenizer.encode_file(
    "data/raw/openwebtext/train.raw",
    "data/processed/openweb_train.npy"
)

print("Tokenization complete")