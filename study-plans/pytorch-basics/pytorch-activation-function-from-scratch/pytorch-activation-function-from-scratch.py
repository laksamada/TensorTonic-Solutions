import torch

def activate(x: torch.Tensor, method: str = "relu") -> torch.Tensor:
    """
    Returns a float32 tensor with the same shape as x.
    """
    match method:
        case "relu":
            return torch.maximum(x,torch.zeros(1))
        case "sigmoid":
            return 1/(1 + torch.exp(-x))
        case "tanh":
            t = torch.exp(-2 * torch.abs(x))
            res = (1 - t)/(1 + t)
            return torch.sign(x) * res
        case "leaky_relu":
            return torch.where(x > 0, x,0.01*x)
