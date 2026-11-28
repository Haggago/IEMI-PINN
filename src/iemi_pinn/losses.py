import torch


def complex_pde_loss(model, x):
    """Differentiable loss for the normalized lossless telegrapher equations."""
    x = x.clone().detach().requires_grad_(True)
    y = model(x)
    vr, vi, ir, ii = y[:, 0], y[:, 1], y[:, 2], y[:, 3]
    vrz = torch.autograd.grad(vr, x, torch.ones_like(vr), create_graph=True)[0][:, 0]
    viz = torch.autograd.grad(vi, x, torch.ones_like(vi), create_graph=True)[0][:, 0]
    irz = torch.autograd.grad(ir, x, torch.ones_like(ir), create_graph=True)[0][:, 0]
    iiz = torch.autograd.grad(ii, x, torch.ones_like(ii), create_graph=True)[0][:, 0]

    omega = x[:, 1] * 2.0
    zc = torch.clamp(179.0 - 20.0 * x[:, 9], 50.0, 250.0)
    r1r = vrz - omega * zc * ii
    r1i = viz + omega * zc * ir
    r2r = irz - omega / zc * vi
    r2i = iiz + omega / zc * vr
    return sum(q.square().mean() for q in (r1r, r1i, r2r, r2i))
