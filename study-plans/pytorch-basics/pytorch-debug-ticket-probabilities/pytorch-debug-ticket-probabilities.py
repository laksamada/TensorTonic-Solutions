import torch

def ticket_probabilities(logits: torch.Tensor) -> torch.Tensor:
    """
    Returns department probabilities for each ticket.
    """
    max = torch.max(logits,dim=1).values.unsqueeze(1)
    weights = torch.exp(logits-max)
    totals = weights.sum(dim=1, keepdim=True)
    return weights / totals
