import torch

def softmax(logits: torch.Tensor) -> torch.Tensor:
    """
    Returns a float32 probability tensor with the same shape as logits.
    """
    exp =   torch.max(logits,dim=1,keepdim=True).values
    return torch.exp(logits-exp) /  torch.sum(torch.exp(logits-exp),1,keepdim=True)
