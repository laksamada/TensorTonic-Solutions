import torch

def create_tensor(method: str, shape: list, value: float = 0.0) -> torch.Tensor:
    """
    Returns a float32 tensor with the requested shape.
    """
    return torch.zeros(shape,dtype=torch.float32) if method == "zeros" else torch.ones(shape,dtype=torch.float32) if method == "ones" else torch.full(shape,value,dtype=torch.float32)
