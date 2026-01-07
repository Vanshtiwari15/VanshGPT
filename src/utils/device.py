import torch

def get_device():
    if torch.cuda.is_available():
        print("Using GPU:", torch.cuda.get_device_name(0))
        return "cuda"
    else:
        print("Using CPU")
        return "cpu"