"""DP-safe sparse-MoE forward for OLMoE (e.g. allenai/OLMoE-1B-7B-0125).

Reimplements ``OlmoeSparseMoeBlock.forward`` from transformers==4.56.2,
tagging every routed token's physical-example-row id onto the dispatched
expert's trainable parameters (``_dp_tag_moe_token_row_ids``) so Opacus's
"hooks"-mode DPOptimizer folds its per-token grad_sample back into one
gradient per privacy unit instead of per token (see src/dp_moe_common.py).

OLMoE has no shared expert, unlike Qwen2-MoE -- there is no shared-expert
branch in this file at all (not a toggled-off flag; the model family simply
does not have one).

When expert selection (``moe_expert_select_meta``/``ratio``) is active for
this layer, the router is restricted to the selected set S_l ONLY WHILE
TRAINING (``block_self.training``) -- a token can only update the expert it
was actually routed to, so this is what makes "only S_l learns" literally
true rather than merely true because everything else is frozen.
Eval/inference always sees the checkpoint's native, unrestricted routing,
unless ``moe_expert_select_hard_route`` is set (needed for
``moe_expert_select_drop_frozen``, which physically removes non-selected
experts and so must forbid routing to them always).

This file is independent of dp_moe_qwen2.py / dp_moe_qwen3.py. The routing
math upstream happens to match Qwen2-MoE's, but each family keeps its own
standalone implementation here rather than one shared body switched by a
flag, so a routing-math divergence (or a fix) in one family's upstream code
never has to thread a flag through the other two.

Install via ``OurTrainer._install_dp_moe_forward``, which maps
``OlmoeSparseMoeBlock`` to ``make_forward`` by class name.
"""

import torch
import torch.nn.functional as F

from .dp_moe_common import _dp_options_per_example, _dp_tag_moe_token_row_ids

BLOCK_CLASS_NAME = "OlmoeSparseMoeBlock"


def make_forward(selected_ids=None, mask_tensor=None, train_top_k=None, restrict_at_eval=False):
    """Build the patched ``forward`` for one OLMoE sparse block.

    ``selected_ids``/``mask_tensor``/``train_top_k`` are the optional
    expert-selection opt-in (see ``OurTrainer._install_dp_moe_forward``):
    when given, the router is additively masked to {0, -inf} and dispatch
    is restricted to ``selected_ids`` with ``top_k`` capped to
    ``train_top_k``, applied only while ``block_self.training`` is True
    unless ``restrict_at_eval=True``. When ``selected_ids``/``mask_tensor``
    are omitted entirely, routing is always the native, unrestricted top-k.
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
        return final_hidden_states, router_logits

    return patched_forward
