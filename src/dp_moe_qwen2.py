"""DP-safe sparse-MoE forward for Qwen2-MoE (also Qwen1.5-MoE, which shares
the qwen2_moe model_type).

Reimplements ``Qwen2MoeSparseMoeBlock.forward`` from transformers==4.56.2,
with two additions needed for correct DP per-sample gradients under
Opacus "hooks" mode (see src/dp_moe_common.py):

  1. Every routed token's physical-example-row id is tagged onto the
     dispatched expert's trainable parameters (``_dp_tag_moe_token_row_ids``),
     so DPOptimizer can fold its per-token grad_sample back into one
     gradient per privacy unit instead of per token.
  2. The shared expert is fed the ORIGINAL 3D [batch, seq, hidden] tensor
     instead of a pre-flattened 2D one, so its Linear layers see one
     physical row per example -- exactly like an attention layer -- and
     the plain dense ``options_per_example`` fold already applies with no
     extra bookkeeping. (Flattening first, as the upstream HF forward does,
     is what made shared-expert LoRA/full-FT crash under DP: Opacus then
     grouped per-sample gradients by token, not by example.)
  3. When expert selection (``moe_expert_select_meta``/``ratio``) is active
     for this layer, the router is restricted to the selected set S_l
     ONLY WHILE TRAINING (``block_self.training``) -- a token can only
     update the expert it was actually routed to, so this is what makes
     "only S_l learns" literally true rather than merely true because
     everything else is frozen. Eval/inference always sees the
     checkpoint's native, unrestricted routing, unless
     ``moe_expert_select_hard_route`` is set (needed for
     ``moe_expert_select_drop_frozen``, which physically removes
     non-selected experts and so must forbid routing to them always).

This file is independent of dp_moe_qwen3.py / dp_moe_olmoe.py. The three
upstream forwards happen to be identical except for the shared-expert
branch, but each still has its own standalone implementation here rather
than one shared body switched by a flag, so a routing-math divergence (or a
fix) in one family's upstream code never has to thread a flag through the
other two.

Install via ``OurTrainer._install_dp_moe_forward``, which maps
``Qwen2MoeSparseMoeBlock`` to ``make_forward`` by class name.
"""

import torch
import torch.nn.functional as F

from .dp_moe_common import _dp_options_per_example, _dp_tag_moe_token_row_ids

BLOCK_CLASS_NAME = "Qwen2MoeSparseMoeBlock"


def make_forward(selected_ids=None, mask_tensor=None, train_top_k=None, restrict_at_eval=False):
    """Build the patched ``forward`` for one Qwen2-MoE sparse block.

    ``selected_ids``/``mask_tensor``/``train_top_k`` are the optional
    expert-selection opt-in (see ``OurTrainer._install_dp_moe_forward``):
    when given, the router is additively masked to {0, -inf} and dispatch
    is restricted to ``selected_ids`` with ``top_k`` capped to
    ``train_top_k``.

    That restriction applies only while the block is in training mode
    (``block_self.training``) -- a token can only ever update an expert it
    was actually routed to, so restricting training-time routing to the
    selected set is what makes "only the selected experts learn" literally
    true. At eval/inference time routing reverts to the checkpoint's
    native, unrestricted top-k, UNLESS ``restrict_at_eval=True`` (passed
    when ``moe_expert_select_hard_route`` is set), which keeps the
    restriction on always -- required whenever non-selected experts' weights
    have been physically dropped (``moe_expert_select_drop_frozen``), since
    eval must never be allowed to route to an expert that no longer exists.

    When ``selected_ids``/``mask_tensor`` are omitted entirely, routing is
    always the native, unrestricted top-k (no expert selection in play).
    """
    has_mask = selected_ids is not None and mask_tensor is not None
    selected_ids_tuple = tuple(int(i) for i in selected_ids) if has_mask else None

    def patched_forward(block_self, hidden_states):
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        flat_hidden_states = hidden_states.view(-1, hidden_dim)

        apply_mask = has_mask and (block_self.training or restrict_at_eval)
        top_k = train_top_k if apply_mask else block_self.top_k

        router_logits = block_self.gate(flat_hidden_states)
        if apply_mask:
            router_logits = router_logits + mask_tensor.to(
                device=router_logits.device, dtype=router_logits.dtype
            )

        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        routing_weights, selected_experts = torch.topk(
            routing_weights, top_k, dim=-1
        )
        if block_self.norm_topk_prob:
            if apply_mask:
                # A masked-out logit can still tie for a topk slot at zero
                # probability when fewer experts are selected than top_k
                # would normally fill; guard div-by-zero.
                sums = routing_weights.sum(dim=-1, keepdim=True)
                routing_weights = torch.where(
                    sums > 0, routing_weights / sums, routing_weights
                )
            else:
                routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True)
        routing_weights = routing_weights.to(flat_hidden_states.dtype)

        final_hidden_states = torch.zeros(
            (batch_size * sequence_length, hidden_dim),
            dtype=flat_hidden_states.dtype,
            device=flat_hidden_states.device,
        )
        expert_mask = F.one_hot(
            selected_experts, num_classes=block_self.num_experts
        ).permute(2, 1, 0)

        expert_ids = selected_ids_tuple if apply_mask else range(block_self.num_experts)
        for expert_idx in expert_ids:
            idx, top_x = torch.where(expert_mask[expert_idx])
            if top_x.shape[0] == 0:
                continue
            expert_layer = block_self.experts[expert_idx]
            if block_self.training:
                # `flat_hidden_states` is flattened across the whole
                # microbatch, so `top_x` (a flat index into
                # batch*sequence_length) mixes tokens from every row in the
                # batch. Recover each token's PHYSICAL row, then fold
                # options_per_example consecutive rows into one example
                # index (classification tasks bundle each example's
                # candidate labels as adjacent physical rows), and tag that
                # onto this expert's trainable params so Opacus can scatter
                # each token's gradient contribution back to its owning
                # example instead of treating the routed-token count as the
                # batch. Skipped at eval -- no backward pass will read it.
                physical_row_ids = torch.div(top_x, sequence_length, rounding_mode="floor")
                token_row_ids = torch.div(
                    physical_row_ids, _dp_options_per_example(), rounding_mode="floor"
                )
                _dp_tag_moe_token_row_ids(expert_layer, token_row_ids)
            current_state = flat_hidden_states[None, top_x].reshape(-1, hidden_dim)
            current_hidden_states = expert_layer(current_state) * routing_weights[top_x, idx, None]
            final_hidden_states.index_add_(
                0, top_x, current_hidden_states.to(flat_hidden_states.dtype)
            )

        final_hidden_states = final_hidden_states.reshape(
            batch_size, sequence_length, hidden_dim
        )

        # Shared expert: kept on the ORIGINAL 3D [batch, seq, hidden] tensor
        # -- never flattened -- so its Linear layers see one physical row
        # per example, exactly like an attention layer. A Linear's result is
        # identical either way, but this is what makes shared-expert LoRA /
        # full-FT DP-safe with no extra bookkeeping: no row-id tagging
        # needed here, the dense `options_per_example` fold already applies.
        shared_expert_output = block_self.shared_expert(hidden_states)
        shared_expert_output = (
            F.sigmoid(block_self.shared_expert_gate(hidden_states))
            * shared_expert_output
        )
        final_hidden_states = final_hidden_states + shared_expert_output

        return final_hidden_states, router_logits

    return patched_forward
