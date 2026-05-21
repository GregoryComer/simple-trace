import simple_trace
import torch

def forward(x: torch.Tensor):
    if x[0][0] > 0:
        return x + x
    else:
        return x + 1

simple_trace.trace(forward, (torch.randn(1, 10),))
