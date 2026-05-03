import simple_trace
import torch

class Model(torch.nn.Module):
    def forward(self, x):
        return x + x

simple_trace.trace(Model(), torch.randn(1, 10))
