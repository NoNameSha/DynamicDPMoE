"""Generic DP per-sample-gradient accounting for Opacus "hooks" mode.

This project used to offer a second grad_sample_mode, Opacus's
"ghost"/FastGradientClipping, which avoids materializing per-sample
gradients by computing their norms analytically per layer type. That
required hand-written norm formulas for every layer shape a routed MoE
expert (or its LoRA adapter) could present, and the formulas only ever got
finished for 2 of the 6 supported MoE families -- the other 4 (and
shared-expert LoRA on every family) silently hit hard-coded 2D/3D shape
assertions. Ghost clipping has been removed entirely; "hooks" mode
(materialized per-sample gradients) is now the only supported path. It
costs more activation memory for full fine-tuning, but the fold logic below
is layer-type-agnostic, so it is correct for ANY trainable module inside a
routed expert (LoRA or full-parameter) without per-family norm math.

Everything here is family-agnostic. Each MoE family's own DP-safe forward
(src/dp_moe_qwen2.py, src/dp_moe_qwen3.py, src/dp_moe_olmoe.py) imports
``_dp_tag_moe_token_row_ids`` / ``_dp_options_per_example`` from this module;
``OurTrainer`` (src/dp_trainer_aggzo.py) imports ``_DP_BATCH_GROUPING`` /
``_dp_logical_batch_size``. Importing this module is also what activates the
Opacus monkey-patches below (``GradSampleModule.capture_activations_hook``
etc.) -- that happens at import time regardless of which names a caller
actually uses.
"""

import torch
from torch import nn

from opacus import GradSampleModule
from opacus.utils.module_utils import requires_grad, trainable_parameters as _trainable_parameters
from opacus.optimizers.optimizer import DPOptimizer
from opacus.grad_sample.grad_sample_module import (
    GradSampleHooks,
    promote_current_grad_sample as _promote_current_grad_sample,
)

# Privacy-unit grouping for the batch currently being processed, set by
# OurTrainer.train() before each forward pass.
#
# Classification-style tasks (num_options is not None in
# forward_wrap_with_option_len_dpfo) expand each *example* into
# ``options_per_example`` consecutive physical rows -- one per candidate
# label -- and the loss is a cross-entropy *across* those rows, yielding
# ONE loss value per example. The DP privacy unit is therefore the example,
# not the physical row: an example's gradient is the sum of contributions
# from all of its rows. Opacus's hooks only ever see the physical row count
# as "the batch", so every fold below has to map rows back onto examples
# (physical row r belongs to example r // options_per_example).
_DP_BATCH_GROUPING = {"options_per_example": 1, "logical_batch_size": None}


def _dp_logical_batch_size() -> int:
    n = _DP_BATCH_GROUPING["logical_batch_size"]
    if n is None:
        raise RuntimeError(
            "[MoE-DP] _DP_BATCH_GROUPING was never populated for this batch; "
            "OurTrainer.train() must set it before the forward pass."
        )
    return n


def _dp_options_per_example() -> int:
    return int(_DP_BATCH_GROUPING["options_per_example"])


# Hint appended to every row->example mismatch error: the dense-batch fold
# below assumes a module's leading dim is "one row per physical batch row"
# (attention Linears, embeddings, shared-expert MLPs, full generation
# batches). A routed MoE expert breaks that assumption instead by only
# seeing the tokens dispatched to it -- that module must tag its parameters
# with an explicit token->row mapping (see `_dp_moe_token_row_ids` /
# `_dp_tag_moe_token_row_ids` below) rather than rely on this dense fold,
# which is why this error names "not yet wired up for DP" families as the
# likely cause.
_DP_ROW_DIM_HINT = (
    "This means the layer's leading dimension is not the physical batch row "
    "(most likely a routed MoE expert that received `hidden_states` already "
    "flattened to [batch*seq_len, hidden] without row-id tagging). Per-sample "
    "gradients would then be grouped per *token*, which is not the privacy "
    "unit, so this is refused rather than silently mis-accounted. This model "
    "family's MoE block forward has not been re-implemented for DP per-sample "
    "gradients yet (see OurTrainer._DP_MOE_FORWARD_FAMILIES) -- only "
    "attention-only LoRA / non-expert full fine-tuning is DP-safe for it "
    "today."
)


def _dp_check_row_dim(n_rows: int, what: str) -> None:
    """Assert a captured tensor's leading dim is one entry per physical row."""
    if _DP_BATCH_GROUPING["logical_batch_size"] is None:
        # Not inside a DP step (grouping unset) -- nothing to check against.
        return
    expected = _dp_logical_batch_size() * _dp_options_per_example()
    if n_rows != expected:
        raise RuntimeError(
            f"[MoE-DP] {what}: leading dimension {n_rows} != "
            f"logical_batch_size {_dp_logical_batch_size()} * "
            f"options_per_example {_dp_options_per_example()} = {expected}. "
            + _DP_ROW_DIM_HINT
        )


def _dp_fold_rows_to_examples(t: torch.Tensor, what: str) -> torch.Tensor:
    """Sum a per-physical-row tensor ``[rows, ...]`` into ``[examples, ...]``.

    Classification-style batches hold ``options_per_example`` consecutive rows
    per example (see ``_DP_BATCH_GROUPING``) and an example's gradient is the
    sum of its rows' contributions, so folding the privacy unit back in is a
    plain group-sum over the leading dimension. ``options_per_example == 1``
    (generation-style batches) is the identity. Used for every "dense" module
    (attention, embeddings, shared-expert MLPs) whose leading dim is a real
    physical row, never a routed-expert's token subset.
    """
    opts = _dp_options_per_example()
    if opts <= 1:
        return t
    _dp_check_row_dim(t.shape[0], what)
    n = _dp_logical_batch_size()
    return t.reshape(n, opts, *t.shape[1:]).sum(dim=1)


def _dp_fold_tokens_to_examples(grad_sample: torch.Tensor, row_ids: torch.Tensor, what: str) -> torch.Tensor:
    """Scatter a routed-expert per-token grad sample ``[n_tokens, ...]`` into
    ``[num_examples, ...]`` via ``index_add_``.

    ``row_ids`` is already example-indexed (see ``_dp_tag_moe_token_row_ids``):
    each dispatched token's physical row, floor-divided by
    ``options_per_example``. Unlike the dense fold above this handles
    irregular group sizes -- a routed expert may see any number of tokens
    from any subset of examples -- which is exactly why it cannot reuse a
    plain reshape.
    """
    n_tokens = grad_sample.shape[0]
    if row_ids.shape[0] != n_tokens:
        raise RuntimeError(
            f"[MoE-DP] {what}: {n_tokens} grad-sample rows != "
            f"{row_ids.shape[0]} stashed token row ids."
        )
    num_examples = _dp_logical_batch_size()
    out = torch.zeros(
        (num_examples, *grad_sample.shape[1:]),
        device=grad_sample.device, dtype=grad_sample.dtype,
    )
    out.index_add_(0, row_ids.to(device=grad_sample.device), grad_sample)
    return out


def _dp_tag_moe_token_row_ids(expert_module: nn.Module, token_row_ids: torch.Tensor) -> None:
    """Stash the example-index of every token dispatched to ``expert_module``
    directly on its trainable parameters, so ``_patched_get_flat_grad_sample``
    (the single funnel every optimizer read of ``p.grad_sample`` goes
    through) knows to use the irregular token->example fold instead of the
    dense row fold. Call this right before invoking the expert for the
    tokens ``token_row_ids`` describes; it is read (and cleared) once, during
    the following ``optimizer.step()``.
    """
    for p in expert_module.parameters(recurse=True):
        if p.requires_grad:
            p._dp_moe_token_row_ids = token_row_ids


# OPT's embed_positions passes past_key_values_length as a plain int; filter non-tensors.
def _patched_capture_activations_hook(self, module, forward_input, _forward_output):
    if not requires_grad(module) or not module.training or not torch.is_grad_enabled():
        return
    if not self.hooks_enabled:
        return
    if not hasattr(module, "activations"):
        module.activations = []
    module.activations.append([t.detach() for t in forward_input if isinstance(t, torch.Tensor)])
    for _, p in _trainable_parameters(module):
        p._forward_counter += 1

GradSampleModule.capture_activations_hook = _patched_capture_activations_hook

# Two fixes to opacus's hooks-mode grad-sample rearrangement:
#
#  1. Mean-undo denominator. opacus rescales `backprops * module.max_batch_len`
#     to undo a mean-reduced loss, but max_batch_len is the leading dim of the
#     captured activations: the *option-expanded row count* for classification
#     batches (num_options rows per example) and the *routed token count* for
#     MoE experts. The loss is averaged over privacy units, so an inflated
#     denominator scales every per-sample gradient up by that ratio, which
#     distorts clipping and the accumulated update. Call the original with
#     loss_reduction="sum" so it applies no scaling, then apply the
#     privacy-unit count ourselves.
#  2. With device_map="auto" (model parallelism), activations are captured on
#     one GPU but backprops arrive from another; align devices before the
#     per-sample gradient einsum.
_orig_rearrange = GradSampleHooks.rearrange_grad_samples

def _patched_rearrange_grad_samples(self, *, module, backprops, loss_reduction, batch_first):
    activations, backprops = _orig_rearrange(
        self, module=module, backprops=backprops,
        loss_reduction="sum", batch_first=batch_first,
    )
    if loss_reduction == "mean":
        n = _DP_BATCH_GROUPING["logical_batch_size"]
        # Outside a DP step (grouping unset) fall back to opacus's own value.
        backprops = backprops * (module.max_batch_len if n is None else n)
    elif loss_reduction != "sum":
        raise ValueError(
            f"loss_reduction = {loss_reduction}. Only 'sum' and 'mean' "
            f"losses are supported"
        )
    device = backprops.device
    activations = [t.to(device) for t in activations]
    return activations, backprops

GradSampleHooks.rearrange_grad_samples = _patched_rearrange_grad_samples


# ---------------------------------------------------------------------- #
#  Fold per-row grad samples into privacy units (hooks mode)              #
# ---------------------------------------------------------------------- #
# With grad_sample_mode="hooks" opacus materializes one per-sample gradient
# per *physical row* and DPOptimizer.clip_and_accumulate clips each of those
# rows independently. `_get_flat_grad_sample` is the single funnel through
# which the optimizer reads per-sample gradients (both for the norms and for
# the clipped sum), so folding here fixes clipping and accumulation at once,
# for every trainable parameter regardless of layer type:
#
#  - A parameter tagged with `_dp_moe_token_row_ids` (a routed MoE expert --
#    see `_dp_tag_moe_token_row_ids`) folds irregularly via index_add,
#    because the tokens dispatched to one expert are an arbitrary subset of
#    the batch, not a dense block of rows.
#  - A parameter that never entered the autograd graph this step (a routed
#    expert that happened to receive zero tokens in this logical batch) gets
#    an explicit all-zero per-example gradient instead of crashing -- every
#    other trainable parameter contributed a real per-example gradient this
#    step, this one legitimately contributed none.
#  - Everything else (attention, embeddings, shared-expert MLPs, full
#    generation batches) uses the dense `options_per_example` reshape-sum.
def _dp_zero_grad_sample_like(p: torch.Tensor) -> torch.Tensor:
    return torch.zeros(
        (_dp_logical_batch_size(), *p.shape), device=p.device, dtype=torch.float32
    )


def _patched_get_flat_grad_sample(self, p: torch.Tensor):
    # Read-only: opacus calls this TWICE per param per optimizer.step() --
    # once from pre_step()'s `grad_samples` check, again from
    # clip_and_accumulate() -- so `_dp_moe_token_row_ids` must NOT be
    # consumed/deleted here. It naturally stays correct across both calls
    # within one step and gets overwritten (never merely cleared) the next
    # time this expert is actually dispatched to.
    row_ids = getattr(p, "_dp_moe_token_row_ids", None)

    if getattr(p, "grad_sample", None) is None:
        # Untouched this step -- most commonly a routed expert that got zero
        # tokens this logical batch (row_ids never got tagged either, since
        # the dispatch loop skips calling an expert with no tokens). A
        # genuinely broken dense layer that never enters the graph would
        # show up elsewhere (dead loss / no learning), so this is a plain
        # zero-fill rather than an error, matching every other trainable
        # parameter's per-example contribution shape.
        return _dp_zero_grad_sample_like(p)

    if isinstance(p.grad_sample, torch.Tensor):
        chunks = [p.grad_sample]
    elif isinstance(p.grad_sample, list):
        # One chunk per forward invocation (tied params / repeated modules);
        # each chunk is row-indexed on its own, so fold before concatenating.
        chunks = p.grad_sample
    else:
        raise ValueError(f"Unexpected grad_sample type: {type(p.grad_sample)}")

    if row_ids is not None:
        if len(chunks) != 1:
            raise RuntimeError(
                "[MoE-DP] a routed-expert param accumulated grad_sample "
                f"across {len(chunks)} forward invocations in one step; "
                "the stashed row-id mapping only covers the latest one."
            )
        folded = [_dp_fold_tokens_to_examples(chunks[0], row_ids, "routed-expert grad sample")]
    else:
        folded = [
            _dp_fold_rows_to_examples(g, "per-sample gradients (hooks mode)")
            for g in chunks
        ]
    return folded[0] if len(folded) == 1 else torch.cat(folded, dim=0)

DPOptimizer._get_flat_grad_sample = _patched_get_flat_grad_sample

# opacus creates grad_sample as float32; with --load_float16 backprops are fp16 → dtype mismatch.
def _patched_compute_embedding_grad_sample(layer, activations, backprops):
    activations = activations[0]
    ret = {}
    if layer.weight.requires_grad:
        saved = torch.backends.cudnn.deterministic
        torch.backends.cudnn.deterministic = True
        batch_size = activations.shape[0]
        if batch_size == 0:
            ret[layer.weight] = torch.zeros_like(layer.weight).unsqueeze(0)
            return ret
        index = (
            activations.unsqueeze(-1)
            .expand(*activations.shape, layer.embedding_dim)
            .reshape(batch_size, -1, layer.embedding_dim)
        )
        grad_sample = torch.zeros(
            batch_size, *layer.weight.shape,
            device=layer.weight.device,
            dtype=backprops.dtype,
        )
        grad_sample.scatter_add_(
            1, index, backprops.reshape(batch_size, -1, layer.embedding_dim)
        )
        torch.backends.cudnn.deterministic = saved
        ret[layer.weight] = grad_sample
    return ret

GradSampleModule.GRAD_SAMPLERS[nn.Embedding] = _patched_compute_embedding_grad_sample


# Gradient checkpointing recomputes a checkpointed region's forward during
# backward, so a checkpointed module's forward hook fires TWICE per training
# step (once for the discarded original pass, once for the recompute
# autograd actually walks through) while its backward hook only fires ONCE
# (for the recomputed subgraph). opacus's own per-param `_forward_counter`
# bookkeeping assumes forward/backward firings are balanced: GradSampleModule
# only promotes `p._current_grad_sample` to `p.grad_sample` (and resets the
# counter) when the counter reaches exactly 0, which a 2-forward/1-backward
# module never does on its own -- leaking a stale, unconsumed activation
# (and a non-zero counter) into the next microbatch. One backward firing is
# this step's complete gradient signal for every module in this codebase
# (none of them are RNN-style/weight-tied-and-reused-mid-step), so force the
# close-out the counter reaching 0 would have triggered.
_orig_hooks_capture_backprops_hook = GradSampleModule.capture_backprops_hook

def _patched_hooks_capture_backprops_hook(self, module, _forward_input, forward_output, loss_reduction, batch_first):
    _orig_hooks_capture_backprops_hook(
        self, module, _forward_input, forward_output,
        loss_reduction=loss_reduction, batch_first=batch_first,
    )
    if not self.hooks_enabled:
        return
    if not getattr(module, "activations", None):
        return
    for _, p in _trainable_parameters(module):
        if getattr(p, "_forward_counter", 0) == 0:
            continue
        if getattr(p, "_current_grad_sample", None) is not None:
            _promote_current_grad_sample(p)
        p._forward_counter = 0
    module.activations = []
    if hasattr(module, "max_batch_len"):
        del module.max_batch_len

GradSampleModule.capture_backprops_hook = _patched_hooks_capture_backprops_hook
