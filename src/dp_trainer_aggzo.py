"""The Trainer class for DPAdamW training.
Ported from roberta-A/src/dptrainer_aggzo_AdamW_v2.py — replaces DPZO with first-order DPAdamW.
"""

import inspect
import json
import math
import os
import random
import re
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler
from torch.utils.data.distributed import DistributedSampler
from torch.optim import SGD, AdamW

from tqdm import tqdm

from transformers import Trainer
from transformers.utils import logging
from transformers.trainer_utils import TrainOutput, seed_worker
from transformers.optimization import get_scheduler
from transformers.trainer_callback import TrainerState
from transformers.utils import (
    is_datasets_available,
    is_torch_xla_available,
)

from opacus.accountants.utils import get_noise_multiplier
from opacus.utils.uniform_sampler import (
    DistributedUniformWithReplacementSampler,
    UniformWithReplacementSampler,
)
from opacus import PrivacyEngine
from opacus.utils.batch_memory_manager import BatchMemoryManager
from opacus.optimizers.optimizer import (
    _check_processed_flag,
    _mark_as_processed,
    _generate_noise,
)

# Generic DP per-sample-gradient accounting (Opacus "hooks" mode only --
# ghost clipping was removed; see src/dp_moe_common.py for why) and the
# per-MoE-family DP-safe forwards. Each family is its own standalone module
# -- no shared forward body switched by a class-name flag -- so a
# routing-math fix in one family's file can never silently affect another.
# Importing dp_moe_common is also what activates its Opacus monkey-patches.
from .dp_moe_common import _DP_BATCH_GROUPING, _dp_logical_batch_size
from . import dp_moe_qwen2, dp_moe_qwen3, dp_moe_olmoe

from transformers.modeling_utils import unwrap_model
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

if is_datasets_available():
    import datasets

if is_torch_xla_available():
    import torch_xla.core.xla_model as xm
    import torch_xla.debug.metrics as met
    import torch_xla.distributed.parallel_loader as pl

logger = logging.get_logger(__name__)
logger.setLevel(logging.INFO)


def default_dev_objective(metrics):
    """Objective used for picking the best model on development sets."""
    if "eval_mnli/acc" in metrics:
        return metrics["eval_mnli/acc"]
    elif "eval_mnli-mm/acc" in metrics:
        return metrics["eval_mnli-mm/acc"]
    elif "eval_f1" in metrics:
        return metrics["eval_f1"]
    elif "eval_mcc" in metrics:
        return metrics["eval_mcc"]
    elif "eval_pearson" in metrics:
        return metrics["eval_pearson"]
    elif "eval_acc" in metrics:
        return metrics["eval_acc"]
    raise Exception("No metric found for {}".format(metrics))


def dpfo_clip(loss_diff, C=1.0):
    tmp = torch.min(
        torch.ones_like(loss_diff),
        torch.div(C * torch.ones_like(loss_diff), torch.abs(loss_diff)),
    )
    return torch.mul(tmp, loss_diff)


class OurTrainer(Trainer):
    """
    DPAdamW Trainer — inherits from HuggingFace Trainer and applies
    per-sample gradient clipping + Gaussian noise via opacus GradSampleModule.
    Implementation mirrors roberta-A/src/dptrainer_aggzo_AdamW_v2.py.
    """

    def __init__(
        self,
        model=None,
        args=None,
        data_collator=None,
        train_dataset=None,
        eval_dataset=None,
        tokenizer=None,
        model_init=None,
        compute_metrics=None,
        callbacks=None,
        optimizers=(None, None),
        task_name=None,
        prev_fo_grad=None,
        pretrain_dataset=None,
        **kwargs,
    ):
        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
            model_init=model_init,
            compute_metrics=compute_metrics,
            callbacks=callbacks,
            optimizers=optimizers,
        )
        self.task_name = task_name
        self.prev_grad = None
        self.total_layers = None
        self.frozen_layer_index = None
        self.pretrain_dataset = pretrain_dataset

        # layer-wise logging
        self.total_layers, self.layer_list = self.get_layer_info()
        self.layer_grad_norm_log = []
        self.log_steps_set = set(range(0, self.args.max_steps + 1, 100))

    # ------------------------------------------------------------------ #
    #  Layer helpers                                                       #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _get_layer_num(name: str) -> Optional[int]:
        """Extract transformer layer index from a parameter name.
        Handles:
          - RoBERTa-style (encoder.layer.N)
          - OPT-style (decoder.layers.N)
          - Llama/MoE-style (model.layers.N) used by mixtral, phimoe,
            qwen2_moe / qwen3_moe, deepseek-moe, gpt-oss, etc.
        """
        for prefix in ("encoder.layer.", "decoder.layers.", "model.layers."):
            stripped = prefix.rstrip(".")
            if stripped in name:
                try:
                    idx = name.find(stripped) + len(prefix)
                    return int(name[idx:].split(".")[0])
                except (ValueError, IndexError):
                    pass
        return None

    # ------------------------------------------------------------------ #
    #  MoE structural helpers                                              #
    # ------------------------------------------------------------------ #

    # Module-name fragments that identify the MoE sub-structures across the
    # seven supported MoE families:
    #   mixtral / phi-3.5-moe : <layer>.block_sparse_moe.{gate, experts.K.w1/w2/w3}
    #   qwen2_moe / qwen3_moe / deepseek-moe : <layer>.mlp.{gate, experts.K.{gate,up,down}_proj, shared_expert(s)}
    #   olmoe                 : <layer>.mlp.{gate, experts.K.{gate,up,down}_proj}  (no shared expert)
    #   gpt-oss               : <layer>.mlp.{router, experts (fused gate_up_proj/down_proj)}
    _EXPERT_PATTERNS = (
        ".experts.",          # mixtral / phimoe / qwen*_moe / deepseek / gpt_oss / olmoe
    )
    _ROUTER_PATTERNS = (
        "block_sparse_moe.gate",  # mixtral / phimoe
        "mlp.gate",               # qwen2_moe / qwen3_moe / deepseek-moe / olmoe
        "mlp.router",             # gpt-oss
    )
    _SHARED_EXPERT_PATTERNS = (
        "shared_expert",   # qwen2_moe (singular) — also matches qwen2_moe's shared_expert_gate
        "shared_experts",  # deepseek-moe (plural)
    )

    @classmethod
    def _is_expert(cls, name: str) -> bool:
        return any(p in name for p in cls._EXPERT_PATTERNS)

    # Matches ``.experts.<int>.`` so we can pick out the expert index from a
    # parameter name (mixtral / phimoe / qwen*_moe / deepseek). gpt-oss fuses
    # all experts into one tensor (``.experts.gate_up_proj`` with no index in
    # the name) and is intentionally NOT matched — selective-expert freezing
    # only applies to families that split per-expert weights.
    _EXPERT_ID_RE = re.compile(r"\.experts\.(\d+)\.")

    @classmethod
    def _get_expert_num(cls, name: str) -> Optional[int]:
        m = cls._EXPERT_ID_RE.search(name)
        return int(m.group(1)) if m else None

    @classmethod
    def _is_router(cls, name: str) -> bool:
        return any(p in name for p in cls._ROUTER_PATTERNS)

    @classmethod
    def _is_shared_expert(cls, name: str) -> bool:
        return any(p in name for p in cls._SHARED_EXPERT_PATTERNS)

    # ------------------------------------------------------------------ #
    #  DP privacy-unit grouping for the current batch                      #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _set_dp_batch_grouping(inputs) -> None:
        """Populate ``_DP_BATCH_GROUPING`` from this batch's inputs.

        Classification-style batches hold ``options_per_example`` physical
        rows per example (one per candidate label) and produce one loss per
        example, so the privacy unit spans several rows; generation-style
        batches are one row per example.

        "hooks" mode folds its per-row grad samples using this mapping (see
        _patched_get_flat_grad_sample).
        """
        if "input_ids" not in inputs:
            # Poisson sampling can draw an empty batch; the nesting collator
            # then returns {} (src/utils.py DataCollatorWithPaddingAndNesting).
            raise RuntimeError(
                "[MoE-DP] empty batch reached the DP step (Poisson sampling "
                "drew zero examples). Skip it before calling this."
            )
        n_rows = inputs["input_ids"].shape[0]
        num_options = inputs.get("num_options", None)

        if num_options is None:
            opts = 1
        else:
            counts = [int(v) for v in num_options]
            if not counts:
                opts = 1
            elif any(c != counts[0] for c in counts):
                # Variable option counts make the row->example map ragged,
                # so a single divisor no longer describes it. Fail loudly
                # rather than silently mis-grouping the privacy unit.
                raise NotImplementedError(
                    f"[MoE-DP] per-sample DP requires a constant num_options "
                    f"across the batch; got {sorted(set(counts))}. Group the "
                    f"dataset by option count -- src/utils.py's "
                    f"ragged-num_options branch collapses the per-sample "
                    f"loss to a single entry anyway."
                )
            else:
                opts = counts[0]

        if opts < 1 or n_rows % opts != 0:
            raise RuntimeError(
                f"[MoE-DP] batch has {n_rows} rows, not divisible by "
                f"num_options={opts}."
            )

        _DP_BATCH_GROUPING["options_per_example"] = opts
        _DP_BATCH_GROUPING["logical_batch_size"] = n_rows // opts

    # ------------------------------------------------------------------ #
    #  Router expert-pick logging (every N steps)                         #
    # ------------------------------------------------------------------ #

    def _attach_router_capture_hooks(self):
        """Register a forward hook on each router module that stashes its
        output on the module. Idempotent."""
        if getattr(self, "_router_hooks_attached", False):
            return
        def _hook(module, _inputs, output):
            module._captured_router_output = output
        n = 0
        for name, mod in self.model.named_modules():
            if self._is_router(name):
                mod.register_forward_hook(_hook)
                n += 1
        self._router_hooks_attached = True
        logger.info(f"[MoE-pick] attached router capture hooks on {n} modules")

    @staticmethod
    def _extract_router_picks(out, top_k):
        """Return (picks: LongTensor[tokens, k], num_experts:int) or None.

        Handles all 6 MoE families:
          - mixtral / phimoe / qwen*_moe gate : Linear output (tokens, E) floats
          - deepseek MoEGate                  : tuple (topk_idx[tokens,k], weight, aux)
          - gpt-oss router                    : tuple (router_scores, router_indices[tokens,k])
        """
        scored = None
        indices = None
        if isinstance(out, tuple):
            for t in out:
                if torch.is_tensor(t) and t.dim() == 2:
                    if t.is_floating_point() and scored is None:
                        scored = t
                    elif (not t.is_floating_point()) and indices is None:
                        indices = t
        elif torch.is_tensor(out) and out.dim() == 2:
            if out.is_floating_point():
                scored = out
            else:
                indices = out
        if indices is not None:
            num_e = scored.size(-1) if scored is not None else int(indices.max().item()) + 1
            return indices.detach().to(torch.long), num_e
        if scored is not None:
            k = min(top_k, scored.size(-1))
            return scored.detach().topk(k, dim=-1).indices.to(torch.long), scored.size(-1)
        return None

    def _print_moe_expert_picks(self, global_step):
        cfg = self.model._module.config if hasattr(self.model, "_module") else self.model.config
        top_k = getattr(cfg, "num_experts_per_tok", None) \
            or getattr(cfg, "num_experts_per_token", None) or 2
        rows = []
        for name, mod in self.model.named_modules():
            if not self._is_router(name):
                continue
            out = getattr(mod, "_captured_router_output", None)
            if out is None:
                continue
            mod._captured_router_output = None
            picks_pkg = self._extract_router_picks(out, top_k)
            if picks_pkg is None:
                continue
            picks, num_e = picks_pkg
            counts = torch.bincount(picks.flatten(), minlength=num_e).tolist()
            rows.append((name, picks.size(0), picks.size(1), counts))
        if not rows:
            logger.info(f"[MoE-pick] step={global_step}  no router outputs captured")
            return
        logger.info(f"[MoE-pick] step={global_step}  layers={len(rows)}")
        for name, tokens, k, counts in rows:
            ranked = sorted(enumerate(counts), key=lambda x: -x[1])
            top5 = ", ".join(f"E{i}:{c}" for i, c in ranked[:5] if c > 0)
            logger.info(f"  {name}  tokens={tokens} k={k}  top5=[{top5}]")

    def compute_expert_activation_stats(self, output_csv_path):
        """One-shot inference pass over the training set, counting token-level
        expert activations per (MoE layer, expert). Writes a CSV with shape
        (num_moe_layers, num_experts); each cell is the total number of token
        routes that landed on that expert across the entire training set.

        Runs BEFORE optimizer wrapping (no DP, no grad), batch_size=1 so each
        record contributes its own tokens without padding distortion.
        """
        import csv
        from torch.utils.data import DataLoader

        if self.train_dataset is None:
            logger.warning("[MoE-stats] no train_dataset; skipping activation pass")
            return

        self._attach_router_capture_hooks()

        cfg = self.model._module.config if hasattr(self.model, "_module") else self.model.config
        top_k = getattr(cfg, "num_experts_per_tok", None) \
            or getattr(cfg, "num_experts_per_token", None) or 2

        loader = DataLoader(
            self.train_dataset,
            batch_size=1,
            shuffle=False,
            collate_fn=self.data_collator,
        )

        counts = {}      # name -> [num_e] running totals (token-level)
        n_records = 0
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                for batch in loader:
                    batch = self._prepare_inputs(batch)
                    inputs = {k: v for k, v in batch.items()
                              if k not in ("labels", "gold")}
                    inputs["labels"] = None  # forward wrapper short-circuits when labels=None
                    self.model(**inputs)

                    for name, mod in self.model.named_modules():
                        if not self._is_router(name):
                            continue
                        out = getattr(mod, "_captured_router_output", None)
                        if out is None:
                            continue
                        mod._captured_router_output = None
                        picks_pkg = self._extract_router_picks(out, top_k)
                        if picks_pkg is None:
                            continue
                        picks, num_e = picks_pkg
                        layer_counts = torch.bincount(
                            picks.flatten(), minlength=num_e
                        ).tolist()
                        if name not in counts:
                            counts[name] = layer_counts
                        else:
                            counts[name] = [a + b for a, b in zip(counts[name], layer_counts)]
                    n_records += 1
        finally:
            if was_training:
                self.model.train()

        if not counts:
            logger.warning("[MoE-stats] no router outputs captured; CSV not written")
            return

        sorted_layers = sorted(counts.keys())
        num_e_max = max(len(counts[n]) for n in sorted_layers)

        os.makedirs(os.path.dirname(os.path.abspath(output_csv_path)) or ".", exist_ok=True)
        with open(output_csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["layer"] + [f"E{i}" for i in range(num_e_max)])
            for name in sorted_layers:
                row = counts[name] + [0] * (num_e_max - len(counts[name]))
                w.writerow([name] + row)

        total_routes = sum(sum(c) for c in counts.values())
        logger.info(
            f"[MoE-stats] wrote {output_csv_path}  "
            f"records={n_records} layers={len(sorted_layers)} experts={num_e_max} "
            f"total_token_routes={total_routes}"
        )

    # ------------------------------------------------------------------ #
    #  One-pass expert activation histogram (.npy + .meta.json)            #
    # ------------------------------------------------------------------ #

    def collect_expert_histogram(
        self,
        output_path: Optional[str] = None,
        batch_size: Optional[int] = None,
        record_level: bool = False,
        token_top_k: Optional[int] = None,
        record_top_r: int = 1,
        partition_per_layer: bool = False,
        partition_seed: Optional[int] = None,
    ):
        """Run ONE inference pass over ``self.train_dataset`` and write a
        per-MoE-layer expert activation histogram.

        Two modes:

        * **token-level** (default; ``record_level=False``): every non-padding
          token's top-``k`` picks are counted as raw ints. ``hist.sum()`` over
          a layer equals ``num_tokens * k``. Diagnostic only — the per-record
          sensitivity of raw counts grows with the record length.

        * **record-level** (``record_level=True``): the length-normalized
          activation frequency used by the DP expert-selection query. For
          record ``z_i``, layer ``l`` and routed expert ``e``::

              h[i,l,e] = (1/T_i) * sum_t  1[e in TopM(g_{i,l,t})] / m_l

          where ``T_i`` is the number of non-padding tokens in ``z_i`` and
          ``m_l`` the number of experts the router activates per token. Every
          row sums to 1 (``sum_e h[i,l,e] = 1``) regardless of sequence
          length, and ``||h[i,l]||_2 <= 1/sqrt(m_l)``. What is written is the
          average over records, ``h_bar = (1/N) sum_i h_i`` (float64), so each
          row of the saved matrix also sums to ~1.

          Under replace-one adjacency the concatenated ``[L, E]`` query has
          ``Delta_L1 <= 2L / N`` and
          ``Delta_L2 <= sqrt(2 * sum_l 1/m_l) / N`` (== ``sqrt(2L/m)/N`` when
          every layer uses the same ``m``); both go into the sidecar as
          ``l1_sensitivity`` / ``l2_sensitivity``. The release in
          ``examples/inspect_expert_hist.py`` is Laplace, i.e. it uses the L1
          bound. Forces ``batch_size=1`` so the tokens of one forward belong
          to a single record.

        ``token_top_k`` overrides the router's per-token ``k`` (default
        ``None`` = use the checkpoint's ``num_experts_per_tok``); the value
        actually observed per layer is reported as ``m_per_layer``.

        ``record_top_r`` is **deprecated and ignored** — record-level counting
        no longer thresholds each record to a top-``r`` 0/1 vote.

        ``partition_per_layer=True`` (**record-level ONLY**): shuffle the
        dataset with ``partition_seed`` (falls back to ``args.seed``) and
        assign each record to exactly ONE MoE layer (round-robin in
        layer-ascending order), so layer ℓ only averages over its ~``N/L``
        records. Parallel composition then gives the per-row sensitivity
        ``2 / N_l`` (L1) / ``sqrt(2/m_l) / N_l`` (L2), recorded as
        ``l1_sensitivity_per_layer`` / ``l2_sensitivity_per_layer``, instead
        of the concatenated bound above. Raises if ``record_level`` is False.

        Output: ``[num_moe_layers, num_experts]`` ``.npy`` (float64 in
        record mode, int64 in token mode; rows sorted in ascending
        transformer-layer order) plus a sidecar ``*.meta.json`` with
        ``layer_index / router_module / num_experts / num_samples / top_k /
        mode / m_per_layer / records_per_layer / l2_sensitivity /
        partition_* / model_name / task_name``.
        """
        if self.train_dataset is None:
            logger.warning("[MoE-hist] no train_dataset; skipping.")
            return None

        # Unwrap FSDP / DDP / DataParallel / Opacus down to the base HF module.
        base = self.model
        if hasattr(base, "_fsdp_wrapped_module"):  # FSDP
            base = base._fsdp_wrapped_module
        if hasattr(base, "module"):                # DDP / DataParallel
            base = base.module
        if hasattr(base, "_module"):               # Opacus GradSampleModule
            base = base._module

        cfg = base.config
        cfg_top_k = getattr(cfg, "num_experts_per_tok", None) \
            or getattr(cfg, "num_experts_per_token", None) or 2
        top_k = int(token_top_k) if token_top_k is not None and token_top_k > 0 else int(cfg_top_k)
        if partition_per_layer and not record_level:
            raise ValueError(
                "[MoE-hist] partition_per_layer=True requires record_level=True; "
                "per-layer assignment is only defined for per-record counting."
            )
        if record_level:
            if int(record_top_r) != 1:
                logger.warning(
                    f"[MoE-hist] record_top_r={record_top_r} is deprecated and "
                    f"ignored; record-level mode now accumulates the "
                    f"length-normalized activation frequency (row sums to 1)."
                )
            # Record-level semantics require one record per router forward;
            # otherwise tokens from different records get pooled into one vote.
            if batch_size is not None and batch_size > 1:
                logger.warning(
                    f"[MoE-hist] record_level=True forces batch_size=1 "
                    f"(was {batch_size}) to keep per-record semantics."
                )
            batch_size = 1

        # Discover routers in layer-ascending order so that partition index 0 ↔
        # the first MoE layer, 1 ↔ next, etc. (output rows are sorted the same way).
        discovered = []
        for name, mod in base.named_modules():
            if self._is_router(name):
                li = self._get_layer_num(name)
                discovered.append((li if li is not None else -1, name, mod))
        discovered.sort(key=lambda r: (r[0], r[1]))
        L_routers = len(discovered)
        if L_routers == 0:
            logger.warning("[MoE-hist] no router modules detected; nothing to collect.")
            return None

        # Current partition index for the in-flight record (set per forward in
        # the loop below). Only consulted when partition_per_layer=True.
        current_pidx = {"v": -1}
        # Flattened attention mask of the in-flight batch, used to drop padding
        # tokens so that T_i counts real tokens only.
        current_mask = {"v": None}
        mask_warned = {"v": False}

        counts: Dict[str, torch.Tensor] = {}      # running SUM over records
        num_experts_seen: Dict[str, int] = {}
        m_seen: Dict[str, int] = {}               # m_l: experts activated / token
        records_seen: Dict[str, int] = {}         # N_l: records counted in layer l

        def make_hook(rname: str, my_pidx: int):
            def _hook(_module, _inputs, output):
                if partition_per_layer and current_pidx["v"] != my_pidx:
                    return
                picks_pkg = self._extract_router_picks(output, top_k)
                if picks_pkg is None:
                    return
                picks, num_e = picks_pkg
                # Index-returning routers (deepseek / gpt-oss) emit the model's
                # full top-k; truncate if user requested a smaller k.
                if picks.size(1) > top_k:
                    picks = picks[:, :top_k]

                # Padding tokens are routed like any other token; exclude them
                # so T_i is the number of real tokens in the record.
                mask = current_mask["v"]
                if mask is not None and mask.numel() == picks.size(0):
                    picks = picks[mask.to(picks.device)]
                elif mask is not None and not mask_warned["v"]:
                    mask_warned["v"] = True
                    logger.warning(
                        f"[MoE-hist] attention_mask ({mask.numel()} positions) does "
                        f"not match router rows ({picks.size(0)}) at {rname}; "
                        f"padding tokens will be counted."
                    )
                T_i = picks.size(0)
                if T_i == 0:
                    return
                m_l = picks.size(1)
                votes = torch.bincount(picks.flatten(), minlength=num_e)

                if record_level:
                    # h_{i,l} = votes / (T_i * m_l):  non-negative, sums to 1,
                    # ||h_{i,l}||_2 <= 1/sqrt(m_l), independent of T_i.
                    delta = votes.to(torch.float64) / float(T_i * m_l)
                    records_seen[rname] = records_seen.get(rname, 0) + 1
                else:
                    delta = votes.to(torch.int64)

                c = delta.cpu()
                prev = counts.get(rname)
                if prev is None:
                    counts[rname] = c
                elif prev.numel() >= c.numel():
                    prev[: c.numel()] += c
                else:
                    grown = torch.zeros(c.numel(), dtype=c.dtype)
                    grown[: prev.numel()] = prev
                    counts[rname] = grown + c
                num_experts_seen[rname] = max(num_experts_seen.get(rname, 0), int(num_e))
                m_seen[rname] = max(m_seen.get(rname, 0), int(m_l))
            return _hook

        handles = [
            mod.register_forward_hook(make_hook(name, pidx))
            for pidx, (_, name, mod) in enumerate(discovered)
        ]

        if batch_size is None:
            batch_size = max(1, int(getattr(self.args, "per_device_train_batch_size", 1)))

        n = len(self.train_dataset)
        partition_sizes = None
        seed_used = None
        if partition_per_layer:
            seed_used = int(partition_seed) if partition_seed is not None \
                else int(getattr(self.args, "seed", 0))
            g = torch.Generator()
            g.manual_seed(seed_used)
            perm = torch.randperm(n, generator=g).tolist()
            from torch.utils.data import Subset
            ds_iter = Subset(self.train_dataset, perm)
            partition_sizes = [
                (n // L_routers) + (1 if lyr < (n % L_routers) else 0)
                for lyr in range(L_routers)
            ]
        else:
            ds_iter = self.train_dataset

        mode_str = (f"record-normalized (k={top_k}; each record contributes a "
                    f"per-layer vector summing to 1)"
                    if record_level else f"token (k={top_k})")
        part_str = (f"  partition_per_layer=True seed={seed_used} "
                    f"per_layer={partition_sizes}") if partition_per_layer else ""
        logger.info(
            f"[MoE-hist] attached hooks on {L_routers} routers; running 1 pass "
            f"over {n} samples — mode={mode_str}, batch_size={batch_size}{part_str}"
        )

        loader = DataLoader(
            ds_iter,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=self.data_collator,
        )
        device = next(base.parameters()).device

        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                for i, inputs in enumerate(tqdm(loader, desc="moe-hist")):
                    if partition_per_layer:
                        current_pidx["v"] = i % L_routers
                    inputs = {
                        k: (v.to(device) if torch.is_tensor(v) else v)
                        for k, v in inputs.items()
                    }
                    am = inputs.get("attention_mask")
                    current_mask["v"] = (
                        am.reshape(-1).bool() if torch.is_tensor(am) else None
                    )
                    inputs["return_dict"] = True
                    self.model(**inputs)
        finally:
            for h in handles:
                h.remove()
            if was_training:
                self.model.train()

        # Order rows by transformer layer index (then by module name for ties).
        rows = []
        for name, cnt in counts.items():
            li = self._get_layer_num(name)
            rows.append((li if li is not None else -1, name, cnt))
        rows.sort(key=lambda r: (r[0], r[1]))

        max_e = max(num_experts_seen.values()) if num_experts_seen else 0
        hist = np.zeros((len(rows), max_e),
                        dtype=np.float64 if record_level else np.int64)
        layer_index, router_module = [], []
        m_per_layer, records_per_layer = [], []
        for i, (li, nm, cnt) in enumerate(rows):
            arr = cnt.numpy()
            if record_level:
                # h_bar_l = (1/N_l) * sum_i h_{i,l}  (N_l = N when not partitioned)
                n_l = int(records_seen.get(nm, 0))
                arr = arr.astype(np.float64) / float(max(1, n_l))
            else:
                arr = arr.astype(np.int64)
            hist[i, : arr.shape[0]] = arr
            layer_index.append(int(li))
            router_module.append(nm)
            m_per_layer.append(int(m_seen.get(nm, top_k)))
            records_per_layer.append(int(records_seen.get(nm, 0)))

        # Sensitivity of the released query under replace-one adjacency.
        # L2 (Gaussian mechanism):
        #   no partition : sqrt(2 * sum_l 1/m_l) / N            (concatenated)
        #   partitioned  : sqrt(2 / m_l) / N_l  per layer       (parallel comp.)
        # L1 (Laplace mechanism — what inspect_expert_hist.py releases with):
        #   no partition : 2L / N          (each row has L1 mass 1, independent of m_l)
        #   partitioned  : 2 / N_l  per layer
        sens = None
        sens_per_layer = None
        sens_l1 = None
        sens_l1_per_layer = None
        if record_level and m_per_layer:
            if partition_per_layer:
                sens_per_layer = [
                    math.sqrt(2.0 / m) / float(max(1, n))
                    for m, n in zip(m_per_layer, records_per_layer)
                ]
                sens = max(sens_per_layer)
                sens_l1_per_layer = [
                    2.0 / float(max(1, n)) for n in records_per_layer
                ]
                sens_l1 = max(sens_l1_per_layer)
            else:
                n_used = max(1, max(records_per_layer))
                sens = math.sqrt(2.0 * sum(1.0 / m for m in m_per_layer)) / float(n_used)
                sens_l1 = 2.0 * float(len(m_per_layer)) / float(n_used)

        out_path = output_path \
            or getattr(self.args, "moe_expert_hist_output", "") \
            or os.path.join(self.args.output_dir, "expert_hist.npy")
        out_dir = os.path.dirname(os.path.abspath(out_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        np.save(out_path, hist)

        sidecar = os.path.splitext(out_path)[0] + ".meta.json"
        with open(sidecar, "w") as f:
            json.dump(
                {
                    "layer_index": layer_index,
                    "router_module": router_module,
                    "num_experts": int(max_e),
                    "num_samples": len(self.train_dataset),
                    "top_k": int(top_k),
                    "mode": "record" if record_level else "token",
                    "normalization": "per_record_frequency" if record_level else "raw_counts",
                    "m_per_layer": m_per_layer,
                    "records_per_layer": records_per_layer,
                    "num_records_used": int(max(records_per_layer)) if records_per_layer else 0,
                    "l2_sensitivity": sens,
                    "l2_sensitivity_per_layer": sens_per_layer,
                    "l1_sensitivity": sens_l1,
                    "l1_sensitivity_per_layer": sens_l1_per_layer,
                    "partition_per_layer": bool(partition_per_layer),
                    "partition_seed": seed_used,
                    "partition_size_per_layer": partition_sizes,
                    "model_name": getattr(self.args, "model_name", None),
                    "task_name": getattr(self.args, "task_name", None),
                },
                f,
                indent=2,
            )
        logger.info(f"[MoE-hist] saved histogram {hist.shape} -> {out_path}")
        if record_level and sens is not None:
            logger.info(
                f"[MoE-hist] record-normalized: N={max(records_per_layer)} "
                f"m_per_layer={sorted(set(m_per_layer))} "
                f"mean_row_sum={float(hist.sum(axis=1).mean()):.4f} "
                f"Delta_L1={sens_l1:.3e} Delta_L2={sens:.3e}"
            )
        logger.info(f"[MoE-hist] sidecar metadata -> {sidecar}")
        return hist

    def get_layer_info(self):
        layer_nums = []
        for n, _ in self.model.named_parameters():
            num = self._get_layer_num(n)
            if num is not None and num not in layer_nums:
                layer_nums.append(num)
        layer_nums.sort()
        return len(layer_nums), layer_nums

    def print_layer_freeze_info(self):
        if self.total_layers is None:
            self.total_layers, _ = self.get_layer_info()

        logger.info("=" * 50)
        logger.info(f"Model total layers: {self.total_layers}")

        if getattr(self.args, "use_attention_freeze", False):
            logger.info("Attention-only mode: training self_attn / attention layers only")
        elif hasattr(self.args, "freeze_layer_index") and self.args.freeze_layer_index is not None:
            self.frozen_layer_index = self.args.freeze_layer_index
            logger.info(f"Freezing layer(s): {self.frozen_layer_index}")
        elif hasattr(self.args, "fix_layers") and self.args.fix_layers > 0:
            logger.info(f"Freezing first {self.args.fix_layers} layers")
        else:
            logger.info("No layers frozen")
        logger.info("=" * 50)

    def get_layer_grad_norms(self, model):
        layer_norms = {layer: 0.0 for layer in self.layer_list}
        for name, p in model.named_parameters():
            if p.grad is None:
                continue
            layer_id = self._get_layer_num(name)
            if layer_id is not None and layer_id in layer_norms:
                layer_norms[layer_id] += p.grad.norm().item() ** 2
        return torch.tensor([math.sqrt(layer_norms[l]) for l in self.layer_list])

    # ------------------------------------------------------------------ #
    #  Selective-expert trainable mask                                     #
    # ------------------------------------------------------------------ #

    def _load_expert_select_map(self) -> Optional[Dict[int, set]]:
        """Read ``moe_expert_select_meta`` (the DP sidecar written by
        ``examples/inspect_expert_hist.py --dp_epsilon``) and build
        ``{layer: {expert_id, ...}}``.

        ``dp_expert_ids`` is each layer's expert ranking under the privatized
        histogram ``h_tilde``, so keeping its first
        ``k_l = max(1, ceil(ratio * E_l))`` entries realizes the layer-wise
        selection ``S_l = TopK_e h_tilde[l,e]``. Layers are handled
        independently — router scores compete within a layer and are not
        comparable across layers. Everything here is post-processing of
        ``h_tilde`` and costs no extra privacy budget.

        Returns ``None`` when the feature is disabled (empty path or
        ratio<=0) so the freeze loop can short-circuit.
        """
        meta_path = getattr(self.args, "moe_expert_select_meta", "") or ""
        ratio = float(getattr(self.args, "moe_expert_select_ratio", 0.0) or 0.0)
        if not meta_path or ratio <= 0.0:
            return None
        if not os.path.isfile(meta_path):
            raise FileNotFoundError(
                f"[MoE-select] moe_expert_select_meta not found: {meta_path}"
            )
        with open(meta_path, "r") as f:
            meta = json.load(f)
        ranking = meta.get("ranking_per_layer")
        if not ranking:
            raise ValueError(
                f"[MoE-select] {meta_path} has no 'ranking_per_layer' entries"
            )
        out: Dict[int, set] = {}
        for entry in ranking:
            layer = entry.get("layer")
            ids = entry.get("dp_expert_ids") or []
            if layer is None or not ids:
                continue
            num_e = len(ids)
            k = max(1, min(num_e, int(math.ceil(ratio * num_e))))
            out[int(layer)] = set(int(x) for x in ids[:k])
        if not out:
            raise ValueError(
                f"[MoE-select] no usable layers parsed from {meta_path}"
            )
        sample_layer = next(iter(out))
        logger.info(
            f"[MoE-select] ratio={ratio} layers={len(out)} "
            f"top_k_per_layer={len(out[sample_layer])} "
            f"(layer{sample_layer} ids={sorted(out[sample_layer])})"
        )
        return out

    def _random_expert_select_map(self) -> Optional[Dict[int, set]]:
        """Random baseline for selective-expert training: per layer, sample
        ``ceil(moe_expert_select_ratio * num_experts)`` expert ids uniformly
        without replacement.

        ``num_experts`` is inferred from each router Linear's ``out_features``,
        so this works for any family whose router is a single Linear (mixtral
        / phi-3.5-moe / qwen*-moe). Seeded by ``moe_expert_select_random_seed``
        (or ``args.seed`` when -1) so the same config picks the same set.
        Disabled when ratio<=0.
        """
        ratio = float(getattr(self.args, "moe_expert_select_ratio", 0.0) or 0.0)
        if ratio <= 0.0:
            return None
        seed = int(getattr(self.args, "moe_expert_select_random_seed", -1))
        if seed < 0:
            seed = int(getattr(self.args, "seed", 0) or 0)
        rng = random.Random(seed)

        out: Dict[int, set] = {}
        for name, mod in self.model.named_modules():
            if not self._is_router(name):
                continue
            layer = self._get_layer_num(name)
            if layer is None:
                continue
            num_e = getattr(mod, "out_features", None)
            if num_e is None:
                # deepseek MoEGate / gpt-oss router — not a plain Linear.
                continue
            k = max(1, min(int(num_e), int(math.ceil(ratio * num_e))))
            out[int(layer)] = set(rng.sample(range(int(num_e)), k))

        if not out:
            raise ValueError(
                "[MoE-select-rand] could not infer any MoE router with "
                "out_features from the model; random selection unsupported "
                "for this family."
            )
        sample_layer = next(iter(sorted(out)))
        logger.info(
            f"[MoE-select-rand] ratio={ratio} seed={seed} layers={len(out)} "
            f"k_per_layer={len(out[sample_layer])} "
            f"(layer{sample_layer} ids={sorted(out[sample_layer])})"
        )
        return out

    def _build_expert_select_map(self) -> Optional[Dict[int, set]]:
        """Dispatch: random baseline if ``moe_expert_select_random`` is set,
        otherwise load the DP-ranked meta.json. Ratio<=0 disables both."""
        if float(getattr(self.args, "moe_expert_select_ratio", 0.0) or 0.0) <= 0.0:
            return None
        if getattr(self.args, "moe_expert_select_random", False):
            return self._random_expert_select_map()
        return self._load_expert_select_map()

    # ------------------------------------------------------------------ #
    #  DP-safe per-family MoE forward (+ optional hard-routing mask)      #
    # ------------------------------------------------------------------ #

    # class name -> that family's make_forward(selected_ids, mask_tensor)
    # factory, for every MoE family whose sparse-block forward this DP-safe
    # reimplementation currently covers. Each family's forward lives in its
    # own module (src/dp_moe_qwen2.py, src/dp_moe_qwen3.py,
    # src/dp_moe_olmoe.py) -- Qwen2-MoE (also Qwen1.5-MoE, same model_type),
    # Qwen3-MoE and OLMoE happen to share near-identical upstream routing
    # math (verified against transformers==4.56.2) except for the
    # shared-expert branch, but each still has its own standalone
    # implementation rather than one shared body switched by a flag, so a
    # routing-math fix in one family's file can never silently affect
    # another.
    #
    # Mixtral / Phi-3.5-MoE / DeepSeek are NOT in this dict yet (phase 2,
    # not started): their routing math differs enough (Mixtral always
    # renormalizes with no norm_topk_prob switch; Phi-3.5-MoE uses a custom
    # `sparsemixer` Gumbel-sampling autograd Function instead of
    # softmax+topk; DeepSeek's actual trust_remote_code checkpoint uses
    # repeat_interleave + boolean-mask dispatch and an internal
    # AddAuxiliaryLoss autograd Function, not transformers' native
    # deepseek_v2/v3 classes) that reusing an existing family's forward for
    # them would silently get the math wrong rather than just erroring, so
    # DP training on those families' routed experts is left refused (see
    # `_DP_ROW_DIM_HINT`) until each gets its own dedicated forward module.
    _DP_MOE_FORWARD_FAMILIES = {
        dp_moe_qwen2.BLOCK_CLASS_NAME: dp_moe_qwen2.make_forward,
        dp_moe_qwen3.BLOCK_CLASS_NAME: dp_moe_qwen3.make_forward,
        dp_moe_olmoe.BLOCK_CLASS_NAME: dp_moe_olmoe.make_forward,
    }

    def _install_dp_moe_forward(
        self,
        expert_select_map: Optional[Dict[int, set]] = None,
        hard_route: bool = False,
    ) -> None:
        """Install a DP-safe sparse-MoE forward on every supported router's
        parent block (see ``_DP_MOE_FORWARD_FAMILIES``).

        Always tags every routed token's physical-row id onto the
        parameters of the expert it is dispatched to (via
        ``_dp_tag_moe_token_row_ids``), whenever the block is in training
        mode -- this is what makes DP per-sample gradients (full
        fine-tuning or expert-LoRA) correct for a routed expert at all,
        independent of the expert-selection restriction below.

        For a layer with an entry in ``expert_select_map``, additionally
        restricts that layer's router to the selected experts S_l: an
        additive {0, -inf} mask on the gate logits plus a ``top_k`` cap
        (``min(default_top_k, len(S_l))``) and restricted dispatch
        iteration, baked inline into the installed forward (not a
        permanent mutation of the block's own ``top_k`` attribute, and not
        a separate hook that could be bypassed). The restriction is applied
        **only while the block is in training mode** unless ``hard_route``
        is set, in which case it is applied unconditionally (train AND
        eval) -- see the call site in ``create_optimizer_and_scheduler``
        for why ``hard_route`` has to force this when
        ``moe_expert_select_drop_frozen`` is also in play.
        """
        import types as _types

        cfg = self.model._module.config if hasattr(self.model, "_module") else self.model.config
        default_top_k = (
            getattr(cfg, "num_experts_per_tok", None)
            or getattr(cfg, "num_experts_per_token", None)
            or 2
        )

        name_to_mod = dict(self.model.named_modules())
        n_installed = 0
        n_masked = 0
        for name, mod in name_to_mod.items():
            if not self._is_router(name):
                continue
            parent_name = name.rsplit(".", 1)[0]
            parent = name_to_mod.get(parent_name)
            if parent is None:
                continue
            parent_cls_name = type(parent).__name__
            if parent_cls_name not in self._DP_MOE_FORWARD_FAMILIES:
                # Not yet implemented for this family (mixtral / phi-3.5-moe
                # / deepseek) -- leave the native forward in place. DP
                # training that actually touches a routed expert's params
                # on this family will be refused by _dp_check_row_dim
                # rather than silently mis-accounted.
                continue
            make_forward_fn = self._DP_MOE_FORWARD_FAMILIES[parent_cls_name]

            layer = self._get_layer_num(name)
            selected = None
            mask = None
            train_top_k = None
            if (
                expert_select_map is not None
                and layer is not None
                and layer in expert_select_map
            ):
                selected = sorted(expert_select_map[layer])
                out_features = getattr(mod, "out_features", None)
                if out_features is None:
                    raise NotImplementedError(
                        f"[MoE-route] router '{name}' is not a plain Linear; "
                        f"expert-selection routing not supported for this family."
                    )
                if not hasattr(parent, "top_k"):
                    raise NotImplementedError(
                        f"[MoE-route] MoE block at '{parent_name}' has no "
                        f"`top_k` attribute; expert-selection routing not "
                        f"supported."
                    )
                # Cap top_k so topk(probs, top_k>len(selected)) can't still
                # return a -inf-masked (zero-probability) non-selected index
                # in a leftover slot, which would dispatch to it and crash
                # once `moe_expert_select_drop_frozen` has freed its weights.
                # Computed here, but applied inside the installed forward
                # only when the restriction itself applies (training, or
                # always under hard_route) -- the block's own `top_k`
                # attribute is left untouched so eval/inference can fall
                # back to it.
                train_top_k = min(default_top_k, len(selected))

                gate_param = next(mod.parameters(), None)
                mask_device = gate_param.device if gate_param is not None else torch.device("cpu")
                mask_dtype = gate_param.dtype if gate_param is not None else torch.float32
                mask = torch.full(
                    (out_features,), float("-inf"), device=mask_device, dtype=mask_dtype,
                )
                mask[selected] = 0.0
                mask = mask.detach()
                logger.info(
                    f"[MoE-route] layer={layer} selected={len(selected)} "
                    f"train_top_k={train_top_k} restrict_at_eval={hard_route} "
                    f"ids={selected[:8]}{'...' if len(selected) > 8 else ''}"
                )
                n_masked += 1

            parent.forward = _types.MethodType(
                make_forward_fn(selected, mask, train_top_k, restrict_at_eval=hard_route), parent
            )
            n_installed += 1

        logger.info(
            f"[MoE-DP] installed DP-safe forward on {n_installed} MoE blocks "
            f"({n_masked} restricted to a selected expert subset)."
        )

    def _drop_unselected_experts(
        self,
        expert_select_map: Dict[int, set],
    ) -> None:
        """Replace every non-selected expert in each MoE layer with a no-param
        stub so the GPU memory holding its weights can be reclaimed.

        REQUIRES hard-routing: with the -inf mask + forward patch in place,
        the surrounding MoE block only iterates the selected ids, so the stub
        is never invoked. If hard-routing is OFF the router can still
        dispatch tokens to a dropped expert → would crash.

        Reclaim path: ``experts[i] = _DroppedExpert()`` drops the original
        module reference from the ``ModuleList._modules`` dict, Python GC
        frees the parameter tensors, then ``empty_cache()`` returns the
        blocks to the caching allocator. Note this is irreversible — you
        cannot switch ratio / selection without reloading the checkpoint.
        """
        if not expert_select_map:
            return

        class _DroppedExpert(nn.Module):
            def forward(self, *args, **kwargs):
                raise RuntimeError(
                    "[MoE-drop] a dropped expert was called — hard-routing "
                    "mask is not actually preventing dispatch. This indicates "
                    "a bug or that hard-routing was disabled after dropping."
                )

        name_to_mod = dict(self.model.named_modules())
        n_dropped = 0
        bytes_freed = 0
        for name, mod in name_to_mod.items():
            if not self._is_router(name):
                continue
            layer = self._get_layer_num(name)
            if layer is None or layer not in expert_select_map:
                continue
            selected = expert_select_map[layer]
            parent_name = name.rsplit(".", 1)[0]
            parent = name_to_mod.get(parent_name)
            experts = getattr(parent, "experts", None)
            # Only support a ModuleList-style ``experts`` collection (qwen /
            # mixtral / phimoe). gpt-oss fuses experts into one tensor and is
            # handled by an earlier NotImplementedError in the mask installer.
            if experts is None or not hasattr(experts, "__len__"):
                continue
            num_e = len(experts)
            for i in range(num_e):
                if i in selected:
                    continue
                old = experts[i]
                for p in old.parameters(recurse=True):
                    bytes_freed += p.numel() * p.element_size()
                experts[i] = _DroppedExpert()
                n_dropped += 1

        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        logger.info(
            f"[MoE-drop] replaced {n_dropped} non-selected experts with stubs; "
            f"freed ~{bytes_freed / 1e9:.2f} GB of expert weights."
        )

    # ------------------------------------------------------------------ #
    #  Optimizer / scheduler                                               #
    # ------------------------------------------------------------------ #

    def create_optimizer_and_scheduler(self, num_training_steps: int):
        """
        Based on roberta-A's version. Supports LoRA, layer-wise freezing,
        and attention-only freezing via optional args.
        """
        if getattr(self.args, "hf_inference_model", False):
            return

        if self.optimizer is None:
            params = {}
            use_lora = getattr(self.model.config, "apply_lora", False)
            use_single_layer_freeze = getattr(self.args, "use_single_layer_freeze", False)
            use_attention_freeze = getattr(self.args, "use_attention_freeze", False)
            fix_layers = getattr(self.args, "fix_layers", 0)
            freeze_layer_index = getattr(self.args, "freeze_layer_index", [])

            # MoE-specific freezing knobs (only one of these typically used at a time;
            # they compose with use_lora / use_single_layer_freeze).
            train_only_experts = getattr(self.args, "train_only_experts", False)
            freeze_experts     = getattr(self.args, "freeze_experts", False)
            freeze_router      = getattr(self.args, "freeze_router", False)
            freeze_shared_expert = getattr(self.args, "freeze_shared_expert", False)

            # Selective expert training: either the top-r of a DP-ranked
            # meta.json, or a random per-layer sample of size ceil(ratio*E)
            # when moe_expert_select_random is set. Keeps only those experts
            # trainable (and, when hard-routing is on, routable). Returns
            # None when ratio<=0 → feature disabled.
            expert_select_map = self._build_expert_select_map()

            # Install the DP-safe MoE forward whenever DP training is active
            # on a supported family -- needed for correct per-sample
            # gradients on ANY routed-expert param (full-FT or expert-LoRA),
            # independent of expert selection.
            #
            # When expert selection is also active (expert_select_map is not
            # None), the router is restricted to the selected experts S_l
            # WHILE THE BLOCK IS IN TRAINING MODE, regardless of hard_route --
            # a token can only update an expert it was actually routed to, so
            # restricting training-time routing to S_l is what makes "only
            # the selected experts learn" literally true, rather than merely
            # true-in-expectation-because-everything-else-is-frozen. This is
            # install-time code, not model surgery: at eval/inference time
            # (block.training is False) routing reverts to the checkpoint's
            # native, unrestricted top-k -- UNLESS moe_expert_select_hard_route
            # is also set, which keeps the restriction on during eval too
            # (that's the only way `moe_expert_select_drop_frozen` can be
            # safe: the dropped experts' weights are gone, so eval must never
            # be allowed to route to them either).
            dp_active = bool(
                getattr(self.args, "dpfo", False)
                or getattr(self.args, "first_order_optim", False)
            )
            hard_route = bool(getattr(self.args, "moe_expert_select_hard_route", False))
            if dp_active or expert_select_map is not None:
                self._install_dp_moe_forward(expert_select_map, hard_route=hard_route)

            # Optionally release the GPU memory held by non-selected experts.
            # Must run AFTER the routing mask is installed (the mask is what
            # makes it safe to drop the weights) and BEFORE the param-freeze
            # loop below (so dropped modules are not in named_parameters()).
            if (
                expert_select_map is not None
                and getattr(self.args, "moe_expert_select_drop_frozen", False)
            ):
                if not getattr(self.args, "moe_expert_select_hard_route", False):
                    raise ValueError(
                        "[MoE-drop] moe_expert_select_drop_frozen requires "
                        "moe_expert_select_hard_route=True; otherwise the "
                        "router can still dispatch tokens to dropped experts."
                    )
                self._drop_unselected_experts(expert_select_map)

            print("use_lora", use_lora)
            print("use_attention_freeze", use_attention_freeze)
            print("use_single_layer_freeze", use_single_layer_freeze)
            if any((train_only_experts, freeze_experts, freeze_router, freeze_shared_expert)):
                print(
                    "MoE freeze flags:",
                    {
                        "train_only_experts": train_only_experts,
                        "freeze_experts": freeze_experts,
                        "freeze_router": freeze_router,
                        "freeze_shared_expert": freeze_shared_expert,
                    },
                )

            def _is_embedding(name):
                # RoBERTa: embeddings; OPT: embed_tokens / embed_positions;
                # MoE families (mixtral / phi-3.5-moe / qwen*_moe / deepseek / gpt-oss):
                #   model.embed_tokens; output head is `lm_head` (caught below as a
                #   separate non-layer parameter and handled by single-layer-freeze fallback).
                return any(k in name for k in ("embeddings", "embed_tokens", "embed_positions"))

            def _is_attention(name):
                # RoBERTa: attention; OPT/llama/MoE: self_attn
                return "attention" in name or "self_attn" in name

            for n, p in self.model.named_parameters():
                should_train = True
                layer_num = self._get_layer_num(n)

                if use_lora:
                    if "lora" not in n:
                        should_train = False
                    else:
                        should_train = True
                        if use_single_layer_freeze and layer_num is not None:
                            if layer_num in freeze_layer_index:
                                should_train = False
                else:
                    if use_single_layer_freeze:
                        if layer_num is not None:
                            if layer_num in freeze_layer_index:
                                should_train = False
                        # else:
                        #     # embed_tokens / embed_positions / lm_head have no layer number;
                        #     # freeze them in single-layer-freeze mode (they are never in the
                        #     # activate list and their grad_sample buffers are [B, vocab_size, d]
                        #     # which is enormous).
                        #     should_train = False
                    elif fix_layers > 0:
                        if layer_num is not None:
                            if layer_num < fix_layers:
                                should_train = False
                        elif _is_embedding(n):
                            should_train = False
                    elif use_attention_freeze:
                        should_train = False
                        if _is_attention(n):
                            should_train = True
                            print(f"[TRAIN ATTN] {n}")
                        else:
                            print(f"[FROZEN] {n}")

                # MoE-specific gating — these act as filters on top of whatever
                # the LoRA / layer-freeze rules above have decided.
                if should_train and train_only_experts:
                    # Train only routed experts (and shared experts unless explicitly frozen);
                    # freeze attention / embedding / router / norms.
                    is_expert = self._is_expert(n) or (
                        not freeze_shared_expert and self._is_shared_expert(n)
                    )
                    if not is_expert:
                        should_train = False
                if should_train and freeze_experts and self._is_expert(n):
                    should_train = False
                if should_train and freeze_router and self._is_router(n):
                    should_train = False
                if should_train and freeze_shared_expert and self._is_shared_expert(n):
                    should_train = False

                # Selective expert mask: restricts *which experts* may train.
                # - Full fine-tuning (use_lora=False): this is the whole
                #   selective-expert-training feature, so every other param
                #   (router, attention, embeddings, non-selected experts) is
                #   frozen too -- only the selected experts' own weights are
                #   ever updated.
                # - LoRA mode (use_lora=True): LoRA adapters outside the
                #   `.experts.` tree (attention; shared-expert via
                #   LORA_SHARED_EXPERT) are a separate adapter set the user
                #   already opted into via their own flags. The selection
                #   ratio must only gate which experts' *own* LoRA adapters
                #   train, not also freeze those other adapters -- otherwise
                #   any ratio>0 silently disables attn-lora/shared-lora
                #   regardless of the flags that turned them on (see
                #   examples/run_expert_lora_sweep.sh scenarios 4-5, which
                #   rely on attn-lora/shared-lora staying trainable while
                #   soft/hard expert selection is active).
                if expert_select_map is not None:
                    if self._is_expert(n):
                        e_id = self._get_expert_num(n)
                        l_id = layer_num
                        if (
                            e_id is None
                            or l_id is None
                            or l_id not in expert_select_map
                            or e_id not in expert_select_map[l_id]
                        ):
                            should_train = False
                    elif not use_lora:
                        should_train = False

                if should_train:
                    p.requires_grad_(True)
                    params[n] = p
                else:
                    p.requires_grad_(False)

            # Everything frozen → backward() would die with the opaque
            # "element 0 of tensors does not require grad". Fail here instead.
            if not params:
                hint = ""
                if (
                    use_lora
                    and expert_select_map is not None
                    and not getattr(self.args, "lora_experts", False)
                ):
                    hint = (
                        "\n  Cause: moe_expert_select_ratio>0 only restricts "
                        "LoRA adapters that live inside `.experts.<id>.*` "
                        "modules, but LORA_EXPERTS is off here, so no LoRA "
                        "parameter lives inside an expert for it to restrict "
                        "-- the selection has nothing to act on.\n"
                        "  Fix: set LORA_EXPERTS=True so expert LoRA adapters "
                        "exist, run selective-expert training with MODE=ft, "
                        "or keep LoRA and set moe_expert_select_ratio=0."
                    )
                raise ValueError(
                    "[freeze] no trainable parameters left after applying the "
                    f"freeze rules (use_lora={use_lora}, "
                    f"expert_select={expert_select_map is not None}, "
                    f"single_layer_freeze={use_single_layer_freeze}, "
                    f"attention_freeze={use_attention_freeze}, "
                    f"fix_layers={fix_layers}, "
                    f"train_only_experts={train_only_experts}, "
                    f"freeze_experts={freeze_experts})." + hint
                )

            no_decay = ["bias", "LayerNorm.weight"]
            optimizer_grouped_parameters = [
                {
                    "params": [p for n, p in params.items() if not any(nd in n for nd in no_decay)],
                    "weight_decay": self.args.weight_decay,
                },
                {
                    "params": [p for n, p in params.items() if any(nd in n for nd in no_decay)],
                    "weight_decay": 0.0,
                },
            ]

            optimizer_type = getattr(self.args, "optimizer", "adam")
            if optimizer_type == "adam":
                self.optimizer = AdamW(
                    optimizer_grouped_parameters,
                    lr=self.args.learning_rate,
                    betas=(self.args.adam_beta1, self.args.adam_beta2),
                    eps=self.args.adam_epsilon,
                )
                print("AdamW...")
            elif optimizer_type == "adamw8bit":
                # bitsandbytes' paged 8-bit AdamW: stores m, v in 8-bit blocks
                # (~4x smaller optimizer state). For 14B trainable params this
                # cuts state from ~56 GB (bf16) / 112 GB (fp32) down to ~14 GB.
                try:
                    import bitsandbytes as bnb
                except ImportError as e:
                    raise ImportError(
                        "OPTIMIZER=adamw8bit requires bitsandbytes. "
                        "Install with: pip install bitsandbytes"
                    ) from e
                self.optimizer = bnb.optim.AdamW8bit(
                    optimizer_grouped_parameters,
                    lr=self.args.learning_rate,
                    betas=(self.args.adam_beta1, self.args.adam_beta2),
                    eps=self.args.adam_epsilon,
                )
                print("AdamW8bit (bitsandbytes)...")
            elif optimizer_type == "sgd":
                self.optimizer = SGD(optimizer_grouped_parameters, lr=self.args.learning_rate)
                print("SGD...")
            else:
                raise NotImplementedError(f"Optimizer {optimizer_type} not implemented")

        if self.lr_scheduler is None:
            self.lr_scheduler = get_scheduler(
                self.args.lr_scheduler_type,
                optimizer=self.optimizer,
                num_warmup_steps=self.args.get_warmup_steps(num_training_steps),
                num_training_steps=num_training_steps,
            )

    def should_optim(self, name, param):
        if getattr(self.model.config, "apply_lora", False):
            return "lora" in name and param.requires_grad
        return (
            not getattr(self.args, "layer_wise_optim", False)
            or f".{self.state.global_step % self.model.config.num_hidden_layers}." in name
        ) and param.requires_grad
    
    def _safe_evaluate(self):
        # ===== unwrap base model =====
        model = self.model

        if hasattr(model, "module"):   # DDP
            model = model.module
        if hasattr(model, "_module"): # Opacus
            model = model._module

        # ===== 保存原模型 =====
        wrapped_model = self.model

        # ===== 切换 =====
        self.model = model

        # ===== eval =====
        metrics = super().evaluate()

        # ===== 恢复 =====
        self.model = wrapped_model

        return metrics

    # ------------------------------------------------------------------ #
    #  Forward helpers                                                     #
    # ------------------------------------------------------------------ #

    def fo_forward(
        self, model: nn.Module, inputs: Dict[str, Union[torch.Tensor, Any]]
    ) -> torch.Tensor:
        model.eval()
        inputs = self._prepare_inputs(inputs)
        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs)
        return loss.detach()

    def compute_model_loss(
        self, model: nn.Module, inputs: Dict[str, Union[torch.Tensor, Any]]
    ) -> torch.Tensor:
        model.eval()
        inputs = self._prepare_inputs(inputs)
        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs)
        return loss.detach()

    def efficient_perturb_parameters(
        self, model: nn.Module, random_seed: int, scaling_factor=1
    ):
        first_order_eps = getattr(self.args, "first_order_eps", getattr(self.args, "fo_eps", 1e-3))
        scalar = scaling_factor * first_order_eps
        torch.manual_seed(random_seed)
        for name, param in self.named_parameters_to_optim:
            z = torch.normal(mean=0, std=1, size=param.data.size(), device=param.data.device, dtype=param.data.dtype)
            param.data = param.data + scalar * z
            del z
        return model

    # ------------------------------------------------------------------ #
    #  Data loaders                                                        #
    # ------------------------------------------------------------------ #

    def get_train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        train_dataset = self.train_dataset
        data_collator = self.data_collator
        if is_datasets_available() and isinstance(train_dataset, datasets.Dataset):
            train_dataset = self._remove_unused_columns(train_dataset, description="training")
        else:
            data_collator = self._get_collator_with_removed_columns(data_collator, description="training")

        # instead of [B, d_out, d_in], eliminating OOM during per-sample clipping.
        if self.args.world_size <= 1:
            sampler = SequentialSampler(train_dataset)
        else:
            sampler = DistributedSampler(train_dataset)

        # return DataLoader(
        #     train_dataset,
        #     sampler=sampler,
        #     batch_size=64,
        #     collate_fn=data_collator,
        #     num_workers=self.args.dataloader_num_workers,
        #     pin_memory=self.args.dataloader_pin_memory,
        #     worker_init_fn=seed_worker,
        # )

        return DataLoader(
            train_dataset,
            batch_size=int(getattr(self.args, "dp_batch_size", 64)),
            shuffle=True,
            collate_fn=data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            worker_init_fn=seed_worker,
        )
    

    def get_full_dataloader(self) -> DataLoader:
        """Full-sample dataloader (sequential, no replacement) for per-sample gradient norm estimation."""
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        train_dataset = self.train_dataset
        data_collator = self.data_collator
        if is_datasets_available() and isinstance(train_dataset, datasets.Dataset):
            train_dataset = self._remove_unused_columns(train_dataset, description="training")
        else:
            data_collator = self._get_collator_with_removed_columns(data_collator, description="training")

        if self.args.world_size <= 1:
            sampler = SequentialSampler(train_dataset)
        else:
            sampler = DistributedSampler(train_dataset)

        return DataLoader(
            train_dataset,
            sampler=sampler,
            batch_size=1,
            collate_fn=data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            worker_init_fn=seed_worker,
        )

    def get_pretrain_dataloader(self) -> DataLoader:
        if self.pretrain_dataset is None:
            raise ValueError("pretrain_dataset is not set.")

        pretrain_dataset = self.pretrain_dataset
        data_collator = self.data_collator
        if is_datasets_available() and isinstance(pretrain_dataset, datasets.Dataset):
            pretrain_dataset = self._remove_unused_columns(pretrain_dataset, description="pretrain")
        else:
            data_collator = self._get_collator_with_removed_columns(data_collator, description="pretrain")

        sampler = RandomSampler(pretrain_dataset)
        batch_size = self.args.per_device_train_batch_size * max(1, self.args.n_gpu)

        return DataLoader(
            pretrain_dataset,
            sampler=sampler,
            batch_size=batch_size,
            collate_fn=data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            worker_init_fn=seed_worker,
        )

    # ------------------------------------------------------------------ #
    #  Optional FO pre-training on public data                            #
    # ------------------------------------------------------------------ #

    def load_and_eval(self, model, path):
        state_dict = torch.load(path, map_location="cpu")
        if "model" in state_dict:
            state_dict = state_dict["model"]
        model.load_state_dict(state_dict, strict=False)
        model.to(self.args.device)
        model.eval()
        return self.evaluate()

    def run_fo_pretrain(self, model, start_time):
        """Non-DP FO pre-training on generated (public) data."""
        logger.info("***** Running FO pre-training (non-DP) on generated data *****")
        logger.info(f"  Pre-train dataset size = {len(self.pretrain_dataset)}")
        logger.info(f"  Pre-train steps = {self.args.fo_pretrain_steps}")

        pretrain_dataloader = self.get_pretrain_dataloader()
        pretrain_iter = iter(pretrain_dataloader)

        self.named_parameters_to_optim = []
        for name, param in model.named_parameters():
            if self.should_optim(name, param):
                self.named_parameters_to_optim.append((name, param))

        saved_fo_forward_step = self.state.fo_forward_step

        for pretrain_step in range(self.args.fo_pretrain_steps):
            try:
                inputs = next(pretrain_iter)
            except StopIteration:
                pretrain_iter = iter(pretrain_dataloader)
                inputs = next(pretrain_iter)

            random_direction_seed = getattr(self.args, "random_direction_seed", -1)
            if random_direction_seed != -1:
                derived_seed = random_direction_seed + 2000000 + pretrain_step
                np.random.seed(derived_seed)

            public_n = 256
            all_random_seeds = np.random.randint(1000000000, size=public_n)

            grads = []
            for multi_d_idx in range(public_n):
                random_seed = all_random_seeds[multi_d_idx]
                with torch.no_grad():
                    model = self.efficient_perturb_parameters(model, random_seed)
                    loss1 = self.fo_forward(model, inputs)
                    model = self.efficient_perturb_parameters(model, random_seed, scaling_factor=-2)
                    loss2 = self.fo_forward(model, inputs)
                first_order_eps = getattr(self.args, "first_order_eps", getattr(self.args, "fo_eps", 1e-3))
                projected_grad = (loss1 - loss2) / (2 * first_order_eps)
                grads.append(projected_grad)
                model = self.efficient_perturb_parameters(model, random_seed)

            stacked_grads = torch.stack(grads, dim=0) / public_n
            noisy_mean_grad = stacked_grads.sum(dim=1) / stacked_grads.shape[1]

            self.args.learning_rate = 1e-05 * 25 / self.args.dpfo_clip_threshold
            lr = self.args.learning_rate

            for j in range(public_n):
                random_seed = all_random_seeds[j]
                scalar = lr * noisy_mean_grad[j]
                torch.manual_seed(random_seed)
                for name, param in self.named_parameters_to_optim:
                    z = torch.normal(mean=0, std=1, size=param.data.size(), device=param.data.device, dtype=param.data.dtype)
                    param.data = param.data - scalar * z
                    del z

            del stacked_grads, noisy_mean_grad
            torch.cuda.empty_cache()

            if (pretrain_step + 1) % self.args.logging_steps == 0:
                with torch.no_grad():
                    eval_loss = self.compute_model_loss(model, inputs)
                logs = {
                    "pretrain_loss": round(eval_loss.mean().item(), 4),
                    "pretrain_step": pretrain_step + 1,
                    "pretrain_total": self.args.fo_pretrain_steps,
                    "sec": int(time.time() - start_time),
                }
                logger.info(str(logs))

        output_dir = "./fo_pretrain_output/generation/T4000"
        model.save_pretrained(output_dir)
        self.state.fo_forward_step = saved_fo_forward_step
        logger.info("***** FO pre-training completed *****")

    # ------------------------------------------------------------------ #
    #  Main training loop — DPAdamW                                        #
    # ------------------------------------------------------------------ #

    def train(
        self,
        resume_from_checkpoint=None,
        trial=None,
        ignore_keys_for_eval=None,
        **kwargs,
    ):
        """
        Main DPAdamW training loop.
        Mirrors roberta-A/src/dptrainer_aggzo_AdamW_v2.py:train().
        """
        model_path = resume_from_checkpoint  # for checkpoint-resume compat

        self.best_dir = None
        self.objective = -float("inf")
        self.dev_objective = default_dev_objective

        # frozen layer info
        self.print_layer_freeze_info()

        # Data loading
        train_dataloader = self.get_train_dataloader()

        num_update_steps_per_epoch = (
            len(train_dataloader) // self.args.gradient_accumulation_steps
        )
        if num_update_steps_per_epoch == 0:
            num_update_steps_per_epoch = 1
        if self.args.max_steps > 0:
            t_total = self.args.max_steps
            num_train_epochs = self.args.max_steps // num_update_steps_per_epoch + int(
                self.args.max_steps % num_update_steps_per_epoch > 0
            )
        else:
            t_total = int(
                len(train_dataloader)
                // self.args.gradient_accumulation_steps
                * self.args.num_train_epochs
            )
            num_train_epochs = self.args.num_train_epochs

        self.create_optimizer_and_scheduler(num_training_steps=t_total)
        optimizer = self.optimizer

        model = self.model

        # Framework.load_model() uses device_map='auto' whenever NOT under torchrun/DDP
        # (local_rank == -1) -- unconditionally, even when everything lands on a single
        # device -- which leaves the model under accelerate's device-map hooks (see
        # examples/run_expert_lora_sweep.sh's GPU-pooling doc). Wrapping such a model in
        # DataParallel below replicates/moves it per-device on top of those hooks and
        # splits the batch across GPUs, corrupting any code that assumes a fixed
        # per-replica batch size (e.g. the num_options reshape in
        # forward_wrap_with_option_len_dpfo -- RuntimeError: shape '[-1, 2]' is invalid
        # for input of size 59) regardless of how many devices the map actually spans.
        # Captured before Opacus wraps the model below, since GradSampleModule.__getattr__
        # only forwards submodule lookups, not plain attrs.
        _model_already_device_mapped = getattr(model, "hf_device_map", None) is not None

        # One-shot MoE activation-count pass on the training set, before
        # privacy_engine wraps the model. Off by default.
        moe_stats_csv = getattr(self.args, "moe_activation_stats_csv", "")
        if moe_stats_csv:
            self.compute_expert_activation_stats(moe_stats_csv)

        # PrivacyEngine.make_private() wraps model (GradSampleModule), optimizer (DPOptimizer),
        # and dataloader BEFORE DDP/DataParallel, so per-sample gradient hooks land on
        # actual Linear/Embedding layers. For non-DP runs the plain model is used directly.
        first_order_optim = getattr(self.args, "first_order_optim", getattr(self.args, "dpfo", False))
        self._dp_enabled = False
        if first_order_optim and self.args.dp_epsilon > 0:
            self._dp_enabled = True
            # Privacy accounting has to use the sampling rate the mechanism
            # actually runs at, not a free-floating CLI value. make_private()
            # (poisson_sampling=True by default) rebuilds the loader with
            # `sample_rate = 1 / len(data_loader)` -- i.e. dp_batch_size /
            # len(train_dataset) rounded by the batch count -- so that is the
            # rate the accountant must be calibrated to. Deriving it here
            # instead of trusting --dp_sample_rate closes a silent
            # under-accounting: with the sweep defaults (num_train=2000,
            # dp_batch_size=64) the real rate is 1/32 = 0.03125 while
            # --dp_sample_rate was 0.0032, a ~10x understatement of the
            # privacy loss per step.
            effective_sample_rate = 1.0 / len(train_dataloader)
            requested = float(getattr(self.args, "dp_sample_rate", 0.0) or 0.0)
            if requested > 0 and abs(requested - effective_sample_rate) > 1e-3 * effective_sample_rate:
                logger.warning(
                    f"[DP] --dp_sample_rate={requested:g} does NOT match the "
                    f"sampling rate opacus will use "
                    f"({effective_sample_rate:g} = dp_batch_size="
                    f"{self.args.dp_batch_size} / "
                    f"{self.num_examples(train_dataloader)} training examples). "
                    f"Accounting with the real rate; the noise multiplier (and "
                    f"hence the reported epsilon={self.args.dp_epsilon}) now "
                    f"reflects what actually runs. To honour "
                    f"--dp_sample_rate={requested:g}, set dp_batch_size = "
                    f"round({requested:g} * n_train) instead."
                )
            self._dp_effective_sample_rate = effective_sample_rate
            multiplier = get_noise_multiplier(
                target_epsilon=self.args.dp_epsilon,
                target_delta=self.args.dp_delta,
                steps=t_total,
                sample_rate=effective_sample_rate,
            )
            logger.info(
                f"[DP] accounting: eps={self.args.dp_epsilon} "
                f"delta={self.args.dp_delta} steps={t_total} "
                f"sample_rate={effective_sample_rate:g} -> "
                f"noise_multiplier={multiplier:g}"
            )
            print("noise multiplier", multiplier)
            print(f"L2-norm clipping for grads {self.args.dpfo_clip_threshold}")
            model.train()
            # Optionally upcast trainable params to fp32 (memory-vs-precision
            # trade-off; see OurArguments.dp_trainable_fp32). Leaving them in
            # their loaded dtype (bf16/fp16) saves ~half the trainable-weight
            # footprint, which matters for full-FT on ~14B MoE checkpoints.
            if getattr(self.args, "dp_trainable_fp32", False):
                for p in model.parameters():
                    if p.requires_grad and p.dtype != torch.float32:
                        p.data = p.data.float()
            privacy_engine = PrivacyEngine()

            # "hooks" mode is the only supported grad_sample_mode -- see the
            # module-level comment above _DP_BATCH_GROUPING for why ghost
            # clipping was removed.
            model, optimizer, train_dataloader = privacy_engine.make_private(
                module=model,
                optimizer=optimizer,
                data_loader=train_dataloader,
                noise_multiplier=multiplier,
                max_grad_norm=self.args.dpfo_clip_threshold,
                grad_sample_mode="hooks",
            )

            self.optimizer = optimizer
            self.privacy_engine = privacy_engine
            self.model = model

            # SAT worst-case noise: replace random DP noise direction with
            # the normalized gradient direction from the previous step.
            if getattr(self.args, "fo_sat", False):
                _trainer = self
                _orig_add_noise = type(optimizer).add_noise  # unbound class method

                def _sat_add_noise():
                    if _trainer.prev_grad is not None:
                        for idx, p in enumerate(optimizer.params):
                            _check_processed_flag(p.summed_grad)
                            g = _trainer.prev_grad[idx] if idx < len(_trainer.prev_grad) else None
                            if g is not None:
                                noise_std = optimizer.noise_multiplier * optimizer.max_grad_norm
                                norm = torch.norm(g) + 1e-12
                                noise = (-noise_std * g / norm).to(p.summed_grad.dtype)
                            else:
                                noise = _generate_noise(
                                    std=optimizer.noise_multiplier * optimizer.max_grad_norm,
                                    reference=p.summed_grad,
                                    generator=optimizer.generator,
                                    secure_mode=optimizer.secure_mode,
                                )
                            p.grad = (p.summed_grad + noise).view_as(p)
                            _mark_as_processed(p.summed_grad)
                    else:
                        _orig_add_noise(optimizer)

                optimizer.add_noise = _sat_add_noise

        else:
            print("Non-DP!")

        # Multi-GPU (DataParallel – single-process, multiple GPUs). Skipped when the
        # model is already device-map-sharded across those same GPUs (see the
        # _model_already_device_mapped comment above) -- stacking DataParallel on top
        # would double-parallelize and corrupt per-replica batch shapes.
        if self.args.n_gpu > 1 and not _model_already_device_mapped:
            model = torch.nn.DataParallel(model)

        # Distributed (torchrun – multi-process DDP). transformers 4.56's
        # TrainingArguments.__post_init__ sets self.args.local_rank=0 even for
        # single-process runs (via accelerate.PartialState.local_process_index),
        # so gate on LOCAL_RANK env + initialized process group instead.
        if "LOCAL_RANK" in os.environ and torch.distributed.is_initialized():
            ddp_local_rank = int(os.environ["LOCAL_RANK"])
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[ddp_local_rank],
                output_device=ddp_local_rank,
                find_unused_parameters=True,
            )

        # Logging
        logger.info("***** Running training *****")
        logger.info("  Num examples = %d", self.num_examples(train_dataloader))
        logger.info("  Num Epochs = %d", num_train_epochs)
        logger.info("  Total optimization steps = %d", t_total)

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info("=" * 60)
        logger.info("  Total parameters: {:,}".format(total_params))
        logger.info("  Trainable parameters: {:,}".format(trainable_params))
        logger.info(
            "  Trainable ratio: {:.2f}%".format(
                100 * trainable_params / total_params if total_params > 0 else 0
            )
        )
        base_model = self.model._module if hasattr(self.model, "_module") else self.model
        if getattr(base_model.config, "apply_lora", False):
            lora_params = sum(p.numel() for n, p in model.named_parameters() if "lora" in n and p.requires_grad)
            logger.info("  LoRA parameters: {:,}".format(lora_params))
        logger.info("=" * 60)

        self.state = TrainerState()
        self.state.global_step = 0
        start_time = time.time()
        self.state.fo_forward_step = 0
        self.epoch = 0
        epochs_trained = 0
        steps_trained_in_current_epoch = 0

        if self.args.gradient_checkpointing:
            # Activation checkpointing recomputes activations during backward,
            # which can confuse Opacus's per-sample grad hooks (they expect to
            # see each activation exactly once per step). Disable input-tensor
            # use_reentrant=False so autograd re-runs in the same hook context.
            if getattr(self.args, "dpfo", False) or getattr(self.args, "first_order_optim", False):
                logger.info(
                    "[DP] gradient_checkpointing=True with DP: per-sample grad "
                    "hooks fire twice per step (discarded forward + recompute); "
                    "the GradSampleModule.capture_backprops_hook patch in "
                    "src/dp_moe_common.py force-closes the forward counter "
                    "after the single real backward firing."
                )
            # Peel DDP (`.module`) then GradSampleModule (`._module`) to reach
            # the HF PreTrainedModel that owns gradient_checkpointing_enable.
            base = model
            while True:
                if hasattr(base, "_module"):     # opacus GradSampleModule
                    base = base._module
                elif hasattr(base, "module") and not hasattr(base, "gradient_checkpointing_enable"):
                    base = base.module           # DDP / DataParallel
                else:
                    break
            base.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

        # Resume from checkpoint
        if model_path is not None:
            try:
                self.state.global_step = int(model_path.split("-")[-1].split("/")[0])
                epochs_trained = self.state.global_step // (
                    len(train_dataloader) // self.args.gradient_accumulation_steps
                )
                steps_trained_in_current_epoch = self.state.global_step % (
                    len(train_dataloader) // self.args.gradient_accumulation_steps
                )
                logger.info("  Continuing training from checkpoint, will skip to saved global_step")
                logger.info("  Continuing training from epoch %d", epochs_trained)
                logger.info("  Continuing training from global step %d", self.state.global_step)
            except ValueError:
                self.state.global_step = 0
                logger.info("  Starting fine-tuning.")

        tr_loss = torch.tensor(0.0).to(self.args.device)
        model.zero_grad()
        metrics = None

        # Optional FO pre-training on public data
        if self.pretrain_dataset is not None and getattr(self.args, "fo_pretrain_steps", 0) > 0:
            print("Public pre-train model loading...")
            metrics_pretrain = self.load_and_eval(
                model, "./fo_pretrain_output/generation/T4000/pytorch_model.bin"
            )
            logger.info(f"Eval metrics: {metrics_pretrain}")


        # Optional: attach router hooks for periodic expert-pick printing.
        if getattr(self.args, "moe_print_expert_steps", 0) > 0:
            self._attach_router_capture_hooks()

        # Optional micro-batching: split each logical batch of dp_batch_size
        # samples into physical chunks of dp_micro_batch_size for the
        # forward/backward pass. Opacus's BatchMemoryManager accumulates each
        # chunk's clipped per-sample gradients into p.summed_grad and only
        # adds noise + steps the optimizer once the full logical batch has
        # been seen -- so the effective batch size and privacy accounting are
        # unchanged, only peak activation memory drops.
        micro_bs = int(getattr(self.args, "dp_micro_batch_size", 0) or 0)
        if first_order_optim and self.args.dp_epsilon > 0 and micro_bs > 0:
            if micro_bs < self.args.dp_batch_size:
                logger.info(
                    f"[DP] micro-batching enabled: logical_batch={self.args.dp_batch_size} "
                    f"physical_batch<={micro_bs}"
                )
                train_dataloader = BatchMemoryManager(
                    data_loader=train_dataloader,
                    max_physical_batch_size=micro_bs,
                    optimizer=optimizer,
                ).__enter__()
            else:
                logger.warning(
                    f"[DP] dp_micro_batch_size={micro_bs} >= dp_batch_size="
                    f"{self.args.dp_batch_size}; ignoring (no micro-batching)."
                )

        # ============================================================== #
        #  Epoch / step loop                                              #
        # ============================================================== #
        for epoch in range(epochs_trained, int(num_train_epochs)):

            if isinstance(train_dataloader, DataLoader) and isinstance(
                train_dataloader.sampler, DistributedSampler
            ):
                train_dataloader.sampler.set_epoch(epoch)

            epoch_iterator = tqdm(train_dataloader, desc="Iteration", disable=True)

            if getattr(self.args, "past_index", -1) >= 0:
                self._past = None

            _accum_loss_sum = 0.0
            _accum_loss_count = 0

            for step, inputs in enumerate(epoch_iterator):

                if first_order_optim:
                    model.train()
                    inputs = self._prepare_inputs(inputs)

                    # with self.compute_loss_context_manager():
                    #     loss = self.compute_loss(model, inputs)
                    # loss.mean().backward()

                    inputs["dpfo"] = True
                    inputs["return_dict"] = True

                    if self._dp_enabled:
                        # Tell the per-sample machinery how this batch's
                        # physical rows map onto privacy units, BEFORE the
                        # forward pass populates the activation caches --
                        # "hooks" mode folds its per-row grad samples with it
                        # (see _patched_get_flat_grad_sample).
                        self._set_dp_batch_grouping(inputs)

                    outputs = model(**inputs)
                    if isinstance(outputs, tuple):
                        loss = outputs[0]
                    else:
                        loss = outputs.loss

                    if self._dp_enabled:
                        # The per-sample loss must have exactly one entry per
                        # privacy unit -- that is what the norm samplers
                        # grouped to (and what get_clipping_coef()'s output is
                        # multiplied against below), and in "hooks" mode it is
                        # the denominator the mean-undo assumes.
                        if loss.dim() != 1 or loss.shape[0] != _dp_logical_batch_size():
                            raise RuntimeError(
                                f"[MoE-DP] per-sample loss has shape "
                                f"{tuple(loss.shape)}, expected "
                                f"({_dp_logical_batch_size()},) -- one entry "
                                f"per privacy unit. Check "
                                f"_set_dp_batch_grouping's row->example "
                                f"mapping against the task's loss reduction."
                            )

                    loss.mean().backward()

                    # MoE: a routed expert that received zero tokens this
                    # (micro-)batch never entered the autograd graph, so its
                    # params' `grad_sample` is still None after backward.
                    # Opacus's own DPOptimizer.pre_step()/accumulated_iterations
                    # reads `p.grad_sample` DIRECTLY (not through
                    # `_get_flat_grad_sample`) and assumes every registered
                    # param always has a real Tensor, so this has to be
                    # filled in before `optimizer.step()` runs. Use a
                    # zero-ROW (not zero-example) tensor with a matching
                    # empty token-row-id mapping, so `_patched_get_flat_grad_sample`
                    # folds it through the ordinary irregular path into a
                    # correctly-shaped all-zero per-example gradient instead
                    # of needing special-cased "already folded" handling.
                    if self._dp_enabled:
                        for p in optimizer.params:
                            if getattr(p, "grad_sample", None) is None:
                                p.grad_sample = torch.zeros(
                                    (0, *p.shape), device=p.device, dtype=torch.float32
                                )
                                p._dp_moe_token_row_ids = torch.zeros(
                                    (0,), dtype=torch.long, device=p.device
                                )
                            if p.grad is None:
                                p.grad = torch.zeros_like(p)

                    # DPOptimizer clips per-sample gradients on every physical
                    # (micro-)batch. It only adds noise (random, or
                    # worst-direction when fo_sat is enabled) and applies the
                    # actual update once the full logical batch (dp_batch_size)
                    # has been accumulated -- optimizer._is_last_step_skipped
                    # tells us which case just happened. With micro-batching
                    # disabled every physical batch IS the logical batch, so
                    # step_committed is always True and behavior is unchanged.
                    optimizer.step()
                    step_committed = not bool(getattr(optimizer, "_is_last_step_skipped", False))

                    # SAT: save the noisy averaged gradient (p.grad after scale_grad)
                    # as prev_grad for use as worst-case noise direction next step.
                    if step_committed and getattr(self.args, "fo_sat", False) and self.args.dp_epsilon > 0:
                        self.prev_grad = [
                            p.grad.detach().clone() if p.grad is not None else None
                            for p in optimizer.params
                        ]

                    optimizer.zero_grad()

                    _accum_loss_sum += loss.detach().mean().item()
                    _accum_loss_count += 1

                    # Free per-step buffers BEFORE the caching allocator gets a
                    # chance to fragment further. ``outputs`` holds the forward
                    # graph (router_logits, hidden_states, etc.), ``loss`` keeps
                    # it rooted until we del them. empty_cache returns reserved-
                    # but-unallocated chunks to the driver so the next step's
                    # large activation allocation can succeed without bumping
                    # into fragmented holes (we saw ~7 GB stuck this way).
                    del outputs, loss

                    if not step_committed:
                        # Still accumulating physical micro-batches into this
                        # logical step -- no scheduler/logging/eval/global_step
                        # until the logical batch (dp_batch_size) completes.
                        continue

                    self.lr_scheduler.step()

                    # Average loss over every physical micro-batch that made up
                    # this logical step (== the single batch's loss when
                    # micro-batching is disabled).
                    _loss_scalar = _accum_loss_sum / max(1, _accum_loss_count)
                    _accum_loss_sum = 0.0
                    _accum_loss_count = 0

                    if (self.state.global_step % max(1, getattr(self.args, "mem_clean_every", 10))) == 0:
                        import gc
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                    # 5. Logging — reuse training loss value, skip extra forward pass
                    logs = {
                        "loss":     round(_loss_scalar, 4),
                        "cur_step": self.state.global_step,
                        "max_steps": self.args.max_steps,
                        "clip":     self.args.dpfo_clip_threshold,
                        "lr":       self.args.learning_rate,
                        "n":        self.args.n,
                        "dp_epsilon": self.args.dp_epsilon,
                        "sec":      int(time.time() - start_time),
                        "min":      round((time.time() - start_time) / 60.0, 2),
                    }
                    self.log(logs)
                    logger.info(str(logs))

                    moe_pick_every = getattr(self.args, "moe_print_expert_steps", 0)
                    if moe_pick_every > 0 and (self.state.global_step + 1) % moe_pick_every == 0:
                        self._print_moe_expert_picks(self.state.global_step + 1)

                    if self.state.global_step % self.args.eval_steps == 0:
                        torch.cuda.empty_cache()
                        self.evaluate()

                    self.state.global_step += 1
                    self.epoch = epoch + (step + 1) / len(epoch_iterator)

                if self.state.global_step >= self.args.max_steps:
                    if len(self.layer_grad_norm_log) > 0:
                        layer_matrix = torch.stack(self.layer_grad_norm_log, dim=1)
                        save_path = f"./layer_grad_norm_{self.task_name}_epoch.pt"
                        torch.save(layer_matrix, save_path)
                        print("Saved layer-wise grad norm:", layer_matrix.shape)
                    epoch_iterator.close()
                    break

            if self.state.global_step >= self.args.max_steps:
                break

            if getattr(self.args, "tpu_metrics_debug", False) or getattr(self.args, "debug", False):
                if is_torch_xla_available():
                    xm.master_print(met.metrics_report())

        # self.evaluate()
        self._safe_evaluate()

        if getattr(self.args, "past_index", -1) >= 0 and hasattr(self, "_past"):
            delattr(self, "_past")

        logger.info(
            "\n\nTraining completed. Do not forget to share your model on huggingface.co/models =)\n\n"
        )
        return (
            TrainOutput(
                self.state.global_step,
                tr_loss / self.state.global_step if self.state.global_step > 0 else 0.0,
                metrics,
            ),
            self.objective,
        )

    # ------------------------------------------------------------------ #
    #  Misc overloads                                                      #
    # ------------------------------------------------------------------ #

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        How the loss is computed by Trainer.
        Kept from the original opt version for OPT-model compatibility.
        `num_items_in_batch` is accepted (and ignored) for transformers>=4.46
        compatibility — the base Trainer passes it for token-level loss averaging,
        but this override returns its own reduction.
        """
        if self.label_smoother is not None and "labels" in inputs:
            labels = inputs.pop("labels")
        else:
            labels = None

        # ===== eval 时自动清理非法字段 =====
        inputs = dict(inputs)

        if not model.training:   # 🔥 关键判断
            for k in ["option_len", "num_options", "dpfo", "gold"]:
                inputs.pop(k, None)

        outputs = model(**inputs)
        # outputs = model(**inputs)

        _past_index = getattr(self.args, "past_index", -1)
        if _past_index >= 0:
            self._past = outputs[_past_index]

        if labels is not None:
            if unwrap_model(model)._get_name() in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.values():
                loss = self.label_smoother(outputs, labels, shift_labels=True)
            else:
                loss = self.label_smoother(outputs, labels)
        else:
            if isinstance(outputs, dict) and "loss" not in outputs:
                raise ValueError(
                    "The model did not return a loss from the inputs, only the following keys: "
                    f"{','.join(outputs.keys())}. For reference, the inputs it received are {','.join(inputs.keys())}."
                )
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]

        return (loss, outputs) if return_outputs else loss

    def _set_signature_columns_if_needed(self):
        """
        Overloaded to pass 'gold' for non-differentiable objective training.
        """
        if self._signature_columns is None:
            signature = inspect.signature(self.model.forward)
            self._signature_columns = list(signature.parameters.keys())
            self._signature_columns += list(set(["label", "label_ids"] + self.label_names))
            self._signature_columns += ["gold"]

    def save_model(self, output_dir: Optional[str] = None, _internal_call: bool = False):
        """
        Overloaded to fix an FSDP saving bug.
        """
        from transformers.utils import (
            is_apex_available,
            is_sagemaker_mp_enabled,
            is_torch_xla_available as _is_tpu,
        )
        from transformers.training_args import ShardedDDPOption

        if output_dir is None:
            output_dir = self.args.output_dir

        if _is_tpu():
            self._save_tpu(output_dir)
        elif is_sagemaker_mp_enabled():
            os.makedirs(output_dir, exist_ok=True)
            state_dict = self.model_wrapped.state_dict()
            if self.args.should_save:
                self._save(output_dir, state_dict=state_dict)
        elif (
            ShardedDDPOption.ZERO_DP_2 in self.args.sharded_ddp
            or ShardedDDPOption.ZERO_DP_3 in self.args.sharded_ddp
            or self.fsdp is not None
        ):
            from torch.distributed.fsdp import (
                FullyShardedDataParallel as FSDP,
                StateDictType,
                FullStateDictConfig,
            )
            full_state_dict_config = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
            with FSDP.state_dict_type(self.model, StateDictType.FULL_STATE_DICT, full_state_dict_config):
                state_dict = self.model.state_dict()
            if self.args.should_save:
                self._save(output_dir, state_dict=state_dict)
        elif self.args.should_save:
            self._save(output_dir)

        if self.args.push_to_hub and not _internal_call:
            self.push_to_hub(commit_message="Model save")
