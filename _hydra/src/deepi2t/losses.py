from __future__ import annotations

import torch


def deepi2t_multitask_mape(pred: torch.Tensor, target: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Weighted multitask MAPE from DeepI2T Eq. (4)-(5).

    For each trip of L grids, tasks l=2..L use
      w_l = 2*l / (L^2 + L - 2)
    and the paper's outer factor 1/(L-1) is preserved literally.
    """
    losses = []
    for i in range(pred.shape[0]):
        L = int(lengths[i].item())
        if L < 2:
            continue
        p = pred[i, 1:L]
        t = target[i, 1:L]
        if torch.any(t <= 0):
            raise ValueError("DeepI2T MAPE target must be >0 for tasks l>=2")
        l = torch.arange(2, L + 1, dtype=p.dtype, device=p.device)
        w = (2.0 * l) / float(L * L + L - 2)
        sample = (w * torch.abs(p - t) / t).sum() / float(L - 1)
        losses.append(sample)
    if not losses:
        raise ValueError("No valid sequences for DeepI2T loss")
    return torch.stack(losses).mean()
