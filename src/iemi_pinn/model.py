import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, input_dim=10, output_dim=4, hidden_width=64,
                 hidden_layers=5):
        super().__init__()
        layers = [nn.Linear(input_dim, hidden_width), nn.Tanh()]
        for _ in range(hidden_layers - 1):
            layers += [nn.Linear(hidden_width, hidden_width), nn.Tanh()]
        layers += [nn.Linear(hidden_width, output_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CablePINN(nn.Module):
    """Predicts real(V), imag(V), real(I), imag(I).

    Inputs: s=z/L, omega/omega_max, L, h, theta, phi, eta, ZL, ZR,
    and shield flag.
    """
    def __init__(self, hidden_width=64, hidden_layers=5):
        super().__init__()
        self.network = MLP(10, 4, hidden_width, hidden_layers)

    def forward(self, x):
        return self.network(x)
