import tiktoken

class TikTokenTokenizer:
    def __init__(self, model_name="gpt2"):
        # GPT-2 compatible tokenizer
        self.enc = tiktoken.get_encoding(model_name)

    def encode(self, text):
        """
        Convert text -> token ids
        """
        return self.enc.encode(text)

    def decode(self, token_ids):
        """
        Convert token ids -> text
        """
        return self.enc.decode(token_ids)