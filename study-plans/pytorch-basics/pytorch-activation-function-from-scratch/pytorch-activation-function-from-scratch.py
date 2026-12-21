import torch

def activate(x: torch.Tensor, method: str = "relu") -> torch.Tensor:
    """
    Returns a float32 tensor with the same shape as x.
    """
    if method == "relu":
        return torch.clamp(x, min=0)
    elif method == "sigmoid":
        decay = torch.exp(torch.where(x >= 0, -x, x))
        return torch.where(x >= 0, 1.0, decay) / (1.0 + decay)
    elif method == "tanh":
        magnitude = torch.where(x >= 0, x, -x)
        decay = torch.exp(-2 * magnitude)
        positive = (1 - decay) / (1 + decay)
        return torch.where(x >= 0, positive, -positive)
    elif method == "leaky_relu":
        return torch.where(x > 0, x, 0.01 * x)