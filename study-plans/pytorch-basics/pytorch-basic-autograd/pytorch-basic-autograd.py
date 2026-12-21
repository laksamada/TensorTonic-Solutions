import torch

def compute_gradient(values: torch.Tensor) -> torch.Tensor:
    """
    Returns a float32 gradient tensor with the same shape as values.
    """
    values.requires_grad_()
    z = torch.autograd.grad(torch.sum(torch.pow(values,3) + torch.mul(values,2)),values)
    return z[0]
