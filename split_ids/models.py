
import torch
from torch import nn


def initialise(module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        nn.init.zeros_(module.bias)


class ClientModel(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(input_dim, 64), nn.ReLU(),
                                    nn.Linear(64, 32), nn.ReLU(),
                                    nn.Linear(32, 16), nn.ReLU())
        self.apply(initialise)

    def forward(self, x):
        return self.layers(x.to(dtype=torch.float32))


class ServerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(16, 8), nn.ReLU(),
                                    nn.Linear(8, 4), nn.ReLU(),
                                    nn.Linear(4, 1), nn.Sigmoid())
        self.apply(initialise)

    def forward(self, activation):
        return self.layers(activation).reshape(-1)
