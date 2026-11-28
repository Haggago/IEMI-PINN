import numpy as np
import torch

from .losses import complex_pde_loss


def relative_l2(prediction, reference):
    prediction = np.asarray(prediction)
    reference = np.asarray(reference)
    return float(np.linalg.norm(prediction - reference) / max(
        np.linalg.norm(reference), np.finfo(float).eps
    ))


def sample_prediction(model, z=0.5, omega=0.7, length=1.0, height=0.02,
                      theta=0.5, phi=0.5, eta=0.5, zl=0.1, zr=0.1,
                      shield=0):
    x = torch.tensor([[
        z, omega, length, height, theta, phi, eta, zl, zr, shield
    ]], dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        y = model(x).numpy()[0]
    return y
