import torch

from iemi_pinn.model import CablePINN


def test_model_output_shape():
    model = CablePINN(hidden_width=16, hidden_layers=2)
    x = torch.rand(8, 10)
    y = model(x)
    assert y.shape == (8, 4)
