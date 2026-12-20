"""Optional First-Order MAML (FOMAML) local adaptation utilities.

Inspired by Chang (2026), arXiv:2603.15651, these helpers allow each hospital
to perform fast few-step local adaptation from the shared global initialization:
  - During federated TRAINING (`--maml`), clients run a support inner loop and
    apply the query-set outer gradient (FOMAML), encouraging a global model
    that adapts quickly to each hospital's distribution.
  - During EVALUATION, each hospital can adapt a copy of the global model on a
    small local calibration/support slice before scoring its held-out test set.
"""

from __future__ import annotations

import copy
from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def _split_batch_support_query(
    x: torch.Tensor,
    mask: torch.Tensor,
    y: torch.Tensor,
    support_frac: float = 0.5,
) -> Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]:
    """Split a mini-batch into support and query halves for inner/outer updates."""
    n = x.size(0)
    if n < 2:
        return (x, mask, y), (x, mask, y)
    split = max(1, min(n - 1, int(round(n * support_frac))))
    return (x[:split], mask[:split], y[:split]), (x[split:], mask[split:], y[split:])


def fomaml_local_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    outer_optimizer: torch.optim.Optimizer,
    inner_lr: float = 1e-2,
    inner_steps: int = 1,
    device: torch.device = torch.device("cpu"),
    grad_clip: float = 1.0,
) -> float:
    """Run one epoch of First-Order MAML updates on a single hospital's data.

    For each mini-batch:
      1. Clone current weights into a fast model `phi`.
      2. Take `inner_steps` SGD steps on the support subset to adapt `phi`.
      3. Evaluate query loss at adapted weights `phi`, compute gradients wrt `phi`,
         and copy those first-order meta-gradients onto the base model `theta`.
      4. Step `outer_optimizer` to update `theta`.
    """
    model.train()
    total_loss = 0.0
    num_batches = 0

    for x, mask, y in loader:
        x = x.to(device)
        mask = mask.to(device)
        y = y.to(device).float()

        (sx, sm, sy), (qx, qm, qy) = _split_batch_support_query(x, mask, y)

        fast_model = copy.deepcopy(model).to(device)
        fast_model.train()
        inner_opt = torch.optim.SGD(fast_model.parameters(), lr=inner_lr)

        for _ in range(inner_steps):
            inner_opt.zero_grad(set_to_none=True)
            s_logits = fast_model(sx, padding_mask=sm)
            s_loss = criterion(s_logits, sy)
            s_loss.backward()
            torch.nn.utils.clip_grad_norm_(fast_model.parameters(), grad_clip)
            inner_opt.step()

        # First-order meta-gradient evaluated at the adapted parameters
        fast_model.zero_grad(set_to_none=True)
        q_logits = fast_model(qx, padding_mask=qm)
        q_loss = criterion(q_logits, qy)
        q_loss.backward()

        outer_optimizer.zero_grad(set_to_none=True)
        for p_base, p_fast in zip(model.parameters(), fast_model.parameters()):
            if p_fast.grad is not None:
                p_base.grad = p_fast.grad.detach().clone()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        outer_optimizer.step()

        total_loss += float(q_loss.detach().item())
        num_batches += 1

    return total_loss / max(num_batches, 1)


def adapt_model_local(
    global_model: nn.Module,
    support_loader: DataLoader,
    criterion: nn.Module,
    inner_lr: float = 5e-3,
    inner_steps: int = 3,
    device: torch.device = torch.device("cpu"),
    grad_clip: float = 1.0,
) -> nn.Module:
    """Return a locally adapted copy of `global_model` for one hospital."""
    adapted = copy.deepcopy(global_model).to(device)
    adapted.train()
    optimizer = torch.optim.SGD(adapted.parameters(), lr=inner_lr)

    steps_done = 0
    while steps_done < inner_steps:
        for x, mask, y in support_loader:
            x = x.to(device)
            mask = mask.to(device)
            y = y.to(device).float()
            optimizer.zero_grad(set_to_none=True)
            logits = adapted(x, padding_mask=mask)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapted.parameters(), grad_clip)
            optimizer.step()
            steps_done += 1
            if steps_done >= inner_steps:
                break
        if len(support_loader) == 0:
            break

    adapted.eval()
    return adapted
