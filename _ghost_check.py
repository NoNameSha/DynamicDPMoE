"""Numerical check of the per-sample DP stack on the num_options row layout.

For BOTH grad-sample modes (ghost + hooks) and for a model whose trainable
params are LoRALinear / plain nn.Linear / nn.Embedding / LayerNorm, compares
    - per-example gradient norms, and
    - the clipped-and-summed gradient that lands in p.grad
against a brute-force per-example autograd reference.

Run:  python _ghost_check.py
"""
import sys
import torch, torch.nn as nn, torch.nn.functional as F

import src.dp_trainer_aggzo as D              # installs all the patches
from src.lora import LoRALinear
from opacus.grad_sample.grad_sample_module_fast_gradient_clipping import (
    GradSampleModuleFastGradientClipping,
)
from opacus.grad_sample import GradSampleModule
from opacus.optimizers.optimizer import DPOptimizer
from opacus.optimizers.optimizer_fast_gradient_clipping import DPOptimizerFastGradientClipping
from opacus.utils.fast_gradient_clipping_utils import DPTensorFastGradientClipping

import os
E, OPTS, T, Din, V, R = 3, int(os.environ.get("OPTS", 2)), 4, 5, 7, 2
ROWS = E * OPTS
failures = []


class Toy(nn.Module):
    """Exercises every code path: LoRA (custom sampler), plain Linear +
    Embedding (opacus samplers, wrapped), LayerNorm (functorch fallback)."""

    def __init__(self, trainable):
        super().__init__()
        self.emb = nn.Embedding(V, Din)
        self.ln = nn.LayerNorm(Din)
        self.l1 = LoRALinear(Din, Din, r=R, lora_alpha=R, bias=False)     # scaling 1
        self.l2 = LoRALinear(Din, Din, r=R, lora_alpha=2 * R, bias=False)  # scaling 2
        self.mid = nn.Linear(Din, Din, bias=True)
        self.head = nn.Linear(Din, V, bias=False)
        self.pool = nn.Linear(Din, V, bias=True)   # sees 2-D [rows, D] input
        for n, p in self.named_parameters():
            p.requires_grad_(any(n.startswith(t) for t in trainable))

    def forward(self, ids):
        h = self.ln(self.emb(ids))
        h = torch.tanh(self.l2(torch.tanh(self.l1(h))))
        return self.head(torch.tanh(self.mid(h))) + self.pool(h.mean(1)).unsqueeze(1)


LM = bool(int(os.environ.get("LM", 0)))   # generation-style loss (num_options=None)


def per_sample_loss(model, ids, tok_labels, cls_labels):
    """Mirrors utils.forward_wrap_with_option_len_dpfo's two loss branches."""
    if LM:
        # dpfo generation branch: per-row token-mean CE, one loss per row.
        return F.cross_entropy(
            model(ids).transpose(1, 2), tok_labels, reduction="none"
        ).mean(dim=1)
    logp = F.log_softmax(model(ids), dim=-1)
    sel = torch.gather(logp, -1, tok_labels.unsqueeze(-1)).squeeze(-1)  # [rows, T]
    sel = sel.mean(-1).view(-1, OPTS)                                   # [E, OPTS]
    return F.cross_entropy(sel, cls_labels, reduction="none")           # [E]


def brute_force(trainable, ids, tok_labels, cls_labels, seed):
    torch.manual_seed(seed)
    m = Toy(trainable)
    names = [n for n, p in m.named_parameters() if p.requires_grad]
    ps = [p for p in m.parameters() if p.requires_grad]
    norms, grads = [], []
    for i in range(E):
        sl = slice(i * OPTS, (i + 1) * OPTS)
        li = per_sample_loss(m, ids[sl], tok_labels[sl], cls_labels[i:i + 1])
        g = torch.autograd.grad(li.sum(), ps)
        grads.append([t.clone() for t in g])
        norms.append(torch.cat([t.flatten() for t in g]).norm())
    return names, torch.stack(norms), grads


def run(mode, trainable, max_norm, seed=0):
    ids = torch.randint(0, V, (ROWS, T))
    tok_labels = torch.randint(0, V, (ROWS, T))
    cls_labels = torch.randint(0, OPTS, (E,))

    names, ref_norms, ref_grads = brute_force(trainable, ids, tok_labels, cls_labels, seed)
    ref_coeff = (max_norm / (ref_norms + 1e-6)).clamp(max=1.0)

    torch.manual_seed(seed)
    model = Toy(trainable)
    if mode == "ghost":
        gsm = GradSampleModuleFastGradientClipping(
            model, batch_first=True, loss_reduction="mean",
            max_grad_norm=max_norm, use_ghost_clipping=True, strict=False,
        )
        opt = DPOptimizerFastGradientClipping(
            torch.optim.SGD([p for p in gsm.parameters() if p.requires_grad], lr=0.0),
            noise_multiplier=0.0, max_grad_norm=max_norm,
            expected_batch_size=E, loss_reduction="mean",
        )
    else:
        gsm = GradSampleModule(model, batch_first=True, loss_reduction="mean", strict=False)
        opt = DPOptimizer(
            torch.optim.SGD([p for p in gsm.parameters() if p.requires_grad], lr=0.0),
            noise_multiplier=0.0, max_grad_norm=max_norm,
            expected_batch_size=E, loss_reduction="mean",
        )
    gsm.train()
    D._DP_BATCH_GROUPING["options_per_example"] = OPTS
    D._DP_BATCH_GROUPING["logical_batch_size"] = E

    loss = per_sample_loss(gsm, ids, tok_labels, cls_labels)
    assert loss.shape == (E,)

    if mode == "ghost":
        DPTensorFastGradientClipping(gsm, opt, loss, loss_reduction="mean").backward()
        got_norms = gsm.per_sample_gradient_norms.flatten()
        got_grads = {n: p.grad for n, p in gsm.named_parameters() if p.requires_grad}
    else:
        loss.mean().backward()
        got_norms = torch.stack(
            [g.reshape(len(g), -1).norm(2, dim=-1) for g in opt.grad_samples], dim=1
        ).norm(2, dim=1)
        opt.pre_step()                      # clip + accumulate (+ 0 noise) -> p.grad
        got_grads = {n: p.grad for n, p in gsm.named_parameters() if p.requires_grad}

    tag = f"[{mode:5s} clip={max_norm:<5g} {','.join(trainable)}]"
    nerr = ((got_norms - ref_norms).abs() / ref_norms).max().item()
    clipped = int((ref_coeff < 1.0).sum())
    print(f"{tag} per-example norms: max rel err {nerr:.2e}  ({clipped}/{E} clipped)")
    if nerr > 1e-4:
        failures.append(f"{tag} norms rel err {nerr:.2e}")
        print(f"   ref={ref_norms.tolist()}\n   got={got_norms.tolist()}")

    scale = 1.0 / E if mode == "hooks" else 1.0   # DPOptimizer.scale_grad divides by B
    gerr = 0.0
    for j, n in enumerate(names):
        want = sum(ref_coeff[i] * ref_grads[i][j] for i in range(E)) * scale
        got = got_grads["_module." + n]
        gerr = max(gerr, (got - want).abs().max().item() / max(want.abs().max().item(), 1e-12))
    print(f"{tag} clipped summed grads: max rel err {gerr:.2e}")
    if gerr > 1e-4:
        failures.append(f"{tag} grads rel err {gerr:.2e}")


PARAM_SETS = {
    "lora": ("l1.lora", "l2.lora"),
    "all": ("l1.lora", "l2.lora", "mid", "head", "pool", "emb", "ln"),
}

for mode in os.environ.get("MODES", "ghost,hooks").split(","):
    for key in os.environ.get("SETS", "lora,all").split(","):
        for clip in (10.0, 0.05):      # 10.0 -> nothing clipped, 0.05 -> all clipped
            run(mode, PARAM_SETS[key], clip)

print()
if failures:
    print("FAILURES:")
    for f in failures:
        print(" -", f)
    sys.exit(1)
print("all checks passed")
