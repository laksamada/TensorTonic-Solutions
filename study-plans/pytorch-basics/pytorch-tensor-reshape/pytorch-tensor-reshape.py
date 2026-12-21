import torch

def reshape_tensor(x: torch.Tensor, op: str) -> torch.Tensor:
    """
    Returns the reshaped float32 tensor, including a scalar tensor after a complete squeeze.
    """
    return torch.flatten(x) if op == "flatten" else torch.squeeze(x) if op == "squeeze" else torch.transpose(x,0,1)
