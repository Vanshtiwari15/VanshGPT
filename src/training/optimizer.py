import torch

def build_optimizer(model, lr, weight_decay=0.1):
    """
    AdamW optimizer used for GPT pretraining and SFT
    """
    return torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=weight_decay
    )