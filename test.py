import simple_trace
import torch

def forward(x: torch.Tensor):
    return x + x

simple_trace.trace(forward, (torch.randn(1, 10),))
