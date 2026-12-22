"""Native binary focal loss and a gradient equivalence check."""

import torch


def gpu_focal(logits, labels):
    """CRISP's binary FocalLoss defaults, with one-hot construction on the logits' device."""
    probs = logits.softmax(1).permute(0, 2, 3, 1).reshape(-1, 2)
    binary = labels.reshape(-1).bool()
    onehot = torch.stack((~binary, binary), dim=1).float().clamp_(1.0e-5, 1.0 - 1.0e-5)
    pt = (onehot * probs).sum(1) + 1.0e-5
    return (-(1.0 - pt).pow(2) * pt.log()).mean()


def check_loss(device):
    from unet_utils.loss import FocalLoss

    rng = torch.Generator().manual_seed(2026)
    logits = torch.randn(8, 2, 64, 64, generator=rng).to(device).requires_grad_()
    target = torch.randint(2, (8, 1, 64, 64), generator=rng).to(device)
    fast = gpu_focal(logits, target)
    ref = FocalLoss()(logits.softmax(1), target.float())
    g, h = (torch.autograd.grad(loss, logits)[0] for loss in (fast, ref))
    torch.testing.assert_close(fast, ref, atol=1.0e-7, rtol=1.0e-6)
    torch.testing.assert_close(g, h, atol=1.0e-8, rtol=1.0e-6)
    return dict(loss_error=float((fast - ref).detach().abs()), gradient_error=float((g - h).abs().max()))
