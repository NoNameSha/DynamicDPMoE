import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

import torch
from torch import nn
from torch.nn import functional as F
import math

def find_module(root_module: nn.Module, key: str):
    """
    Find a module with a specific name in a Transformer model
    From OpenDelta https://github.com/thunlp/OpenDelta
    """
    sub_keys = key.split(".")
    parent_module = root_module
    for sub_key in sub_keys[:-1]:
        parent_module = getattr(parent_module, sub_key)
    module = getattr(parent_module, sub_keys[-1])
    return parent_module, sub_keys[-1], module


class LoRALinear(nn.Linear):
    """
    LoRA implemented in a dense layer
    From https://github.com/microsoft/LoRA/blob/main/loralib/layers.py
    """
    def __init__(
        self, 
        in_features: int, 
        out_features: int, 
        r: int = 0, 
        lora_alpha: int = 1, 
        lora_dropout: float = 0.,
        fan_in_fan_out: bool = False, # Set this to True if the layer to replace stores weight like (fan_in, fan_out)
        merge_weights: bool = False, # Not sure if this will affect saving/loading models so just set it to be False
        **kwargs
    ):
        nn.Linear.__init__(self, in_features, out_features, **kwargs)

        self.r = r
        self.lora_alpha = lora_alpha
        # Optional dropout
        if lora_dropout > 0.:
            self.lora_dropout = nn.Dropout(p=lora_dropout)
        else:
            self.lora_dropout = lambda x: x
        # Mark the weight as unmerged
        self.merged = False
        self.merge_weights = merge_weights
        self.fan_in_fan_out = fan_in_fan_out
        # Actual trainable parameters
        if r > 0:
            self.lora_A = nn.Parameter(self.weight.new_zeros((r, in_features)))
            self.lora_B = nn.Parameter(self.weight.new_zeros((out_features, r)))
            self.scaling = self.lora_alpha / self.r
            # Freezing the pre-trained weight matrix
            self.weight.requires_grad = False
        self.reset_parameters()
        if fan_in_fan_out:
            self.weight.data = self.weight.data.transpose(0, 1)

    def reset_parameters(self):
        nn.Linear.reset_parameters(self)
        if hasattr(self, 'lora_A'):
            # initialize A the same way as the default for nn.Linear and B to zero
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

    def train(self, mode: bool = True):
        def T(w):
            return w.transpose(0, 1) if self.fan_in_fan_out else w
        nn.Linear.train(self, mode)
        if mode:
            if self.merge_weights and self.merged:
                # Make sure that the weights are not merged
                if self.r > 0:
                    self.weight.data -= T(self.lora_B @ self.lora_A) * self.scaling
                self.merged = False
        else:
            if self.merge_weights and not self.merged:
                # Merge the weights and mark it
                if self.r > 0:
                    self.weight.data += T(self.lora_B @ self.lora_A) * self.scaling
                self.merged = True       

    def forward(self, x: torch.Tensor):
        def T(w):
            return w.transpose(0, 1) if self.fan_in_fan_out else w
        if self.r > 0 and not self.merged:
            result = F.linear(x, T(self.weight), bias=self.bias)
            if self.r > 0:
                # base weight may be bf16/fp16 while lora_A/lora_B were upcast
                # to fp32 (DP training keeps trainable params in fp32). Run the
                # LoRA delta in lora_A's dtype, then cast back to result dtype.
                lora_dtype = self.lora_A.dtype
                x_l = self.lora_dropout(x).to(lora_dtype)
                delta = (x_l @ self.lora_A.transpose(0, 1)
                              @ self.lora_B.transpose(0, 1)) * self.scaling
                result = result + delta.to(result.dtype)
            return result
        else:
            return F.linear(x, T(self.weight), bias=self.bias)


class LoRA:

    # Families that use the Llama-style attention naming:
    #   self_attn.{q_proj, k_proj, v_proj, o_proj}  (no bias for q/v in HF impls)
    # Each MoE checkpoint in this repo (mixtral, phi-3.5-moe, qwen3_moe,
    # qwen2_moe — Qwen1.5-MoE shares the qwen2_moe model_type — deepseek
    # variants, gpt_oss, olmoe) follows this convention.
    # OLMoE adds q_norm/k_norm *after* q_proj/k_proj, so wrapping q_proj is
    # still correct — the norm sees the LoRA-adjusted projection.
    _LLAMA_STYLE_MOE = {
        "llama", "mistral",
        "mixtral", "phimoe", "phi3", "phi3_v",
        "qwen2", "qwen2_moe", "qwen3", "qwen3_moe",
        "deepseek", "deepseek_v2", "deepseek_v3",
        "gpt_oss", "olmoe",
    }

    # Per-expert FFN Linear leaf names, keyed by model_type. Each routed
    # expert (and, for the qwen2_moe/deepseek families, the shared expert) is
    # a small MLP module with exactly these three nn.Linear children:
    #   mixtral / phimoe          : MixtralBlockSparseTop2MLP-style {w1, w2, w3}
    #   qwen2_moe / qwen3_moe /
    #   olmoe / deepseek(_v2/_v3)  : {gate_proj, up_proj, down_proj}
    # gpt-oss is intentionally absent: GptOssExperts fuses every expert's
    # weights into single [num_experts, ...] nn.Parameter tensors, so there is
    # no per-expert nn.Linear to wrap.
    _EXPERT_LEAF_NAMES = {
        "mixtral": ("w1", "w2", "w3"),
        "phimoe": ("w1", "w2", "w3"),
        "qwen2_moe": ("gate_proj", "up_proj", "down_proj"),
        "qwen3_moe": ("gate_proj", "up_proj", "down_proj"),
        "olmoe": ("gate_proj", "up_proj", "down_proj"),
        "deepseek": ("gate_proj", "up_proj", "down_proj"),
        "deepseek_v2": ("gate_proj", "up_proj", "down_proj"),
        "deepseek_v3": ("gate_proj", "up_proj", "down_proj"),
    }
    _SHARED_EXPERT_PATTERNS = ("shared_expert", "shared_experts")

    def __init__(self, model, r, alpha, float16, lora_experts=False, lora_shared_expert=False):
        """
        Input:
        r, alpha: LoRA hyperparameters
        float16: Whether the model parameters are float16 or not
        lora_experts: also inject LoRA into every routed expert's FFN Linear
            layers (MoE only). False (default) = regular LoRA, attention only.
        lora_shared_expert: also inject LoRA into each layer's shared expert
            (qwen*_moe / deepseek). Only consulted when lora_experts=True.
        """

        self.model = model
        self.hidden_dim = model.config.hidden_size
        self.float16 = float16
        self.lora_experts = lora_experts
        self.lora_shared_expert = lora_shared_expert

        model_type = model.config.model_type
        # Llama-style families use attention sub-module named "self_attn".
        # Phi-3.5-MoE fuses q/k/v into a single `qkv_proj`; everything else
        # exposes separate q_proj / v_proj.
        if model_type == "opt":
            attention_name = "attn"
        elif model_type == "roberta":
            attention_name = "attention"
        elif model_type in self._LLAMA_STYLE_MOE:
            attention_name = "self_attn"
        else:
            raise NotImplementedError(
                f"LoRA injection for model_type={model_type!r} is not implemented"
            )

        # Insert LoRA
        for key, _ in model.named_modules():
            if key[-len(attention_name):] == attention_name:
                logger.info(f"Inject lora to: {key}")
                _, _, attn = find_module(model, key)

                if model_type == "opt":
                    original_q_weight = attn.q_proj.weight.data
                    original_q_bias = attn.q_proj.bias.data
                    original_v_weight= attn.v_proj.weight.data
                    original_v_bias = attn.v_proj.bias.data
                    attn.q_proj = LoRALinear(model.config.hidden_size, model.config.hidden_size, r=r, lora_alpha=alpha, bias=model.config.enable_bias).to(original_q_weight.device)
                    attn.v_proj = LoRALinear(model.config.hidden_size, model.config.hidden_size, r=r, lora_alpha=alpha, bias=model.config.enable_bias).to(original_v_weight.device)
                    if float16:
                        attn.q_proj.half()
                        attn.v_proj.half()
                    attn.q_proj.weight.data = original_q_weight
                    attn.q_proj.bias.data = original_q_bias
                    attn.v_proj.weight.data = original_v_weight
                    attn.v_proj.bias.data = original_v_bias
                elif model_type in self._LLAMA_STYLE_MOE:
                    self._inject_llama_style(attn, r, alpha, float16)
                else:
                    raise NotImplementedError

        # Optionally also inject LoRA into expert FFN Linear layers.
        if lora_experts or lora_shared_expert:
            self._inject_experts(model, model_type, r, alpha, float16, lora_experts, lora_shared_expert)

        # Freeze non-LoRA parameters
        for n, p in model.named_parameters():
            if "lora" not in n:
                p.requires_grad = False
            else:
                print(n)

        # Flag the model so downstream code (OurTrainer.create_optimizer_and_scheduler,
        # _should_keep_in_clip, param-count logging) takes the LoRA-aware code paths
        # instead of treating it like a full-finetune model.
        model.config.apply_lora = True

    # ------------------------------------------------------------------ #
    #  Llama-style attention (used by all 6 MoE families)                #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _replace_linear_with_lora(linear: nn.Linear, r: int, alpha: int, float16: bool) -> "LoRALinear":
        """Wrap a torch.nn.Linear in LoRALinear, preserving the original weight (and bias)."""
        in_features = linear.in_features
        out_features = linear.out_features
        has_bias = linear.bias is not None
        device = linear.weight.device

        new = LoRALinear(in_features, out_features, r=r, lora_alpha=alpha, bias=has_bias).to(device)
        if float16:
            new.half()
        new.weight.data = linear.weight.data
        if has_bias:
            new.bias.data = linear.bias.data
        return new

    def _inject_llama_style(self, attn: nn.Module, r: int, alpha: int, float16: bool):
        """
        Inject LoRA into Llama-style self_attn. Targets q_proj + v_proj (first-order/LoRA
        convention). Phi-3.5-MoE fuses qkv into `qkv_proj`; in that case we wrap
        qkv_proj itself so LoRA is applied to all three projections simultaneously.
        """
        # Phi-3.5-MoE: fused QKV
        if hasattr(attn, "qkv_proj") and not hasattr(attn, "q_proj"):
            attn.qkv_proj = self._replace_linear_with_lora(attn.qkv_proj, r, alpha, float16)
            return

        # Standard split QKV — wrap q_proj and v_proj.
        if hasattr(attn, "q_proj"):
            attn.q_proj = self._replace_linear_with_lora(attn.q_proj, r, alpha, float16)
        if hasattr(attn, "v_proj"):
            attn.v_proj = self._replace_linear_with_lora(attn.v_proj, r, alpha, float16)

    # ------------------------------------------------------------------ #
    #  Expert / shared-expert FFN (MoE only, opt-in)                       #
    # ------------------------------------------------------------------ #
    def _inject_experts(self, model, model_type, r, alpha, float16, lora_experts, lora_shared_expert):
        """
        Wrap each routed expert's (and, if requested, shared expert's) FFN
        Linear leaves in LoRALinear -- same mechanism as the attention
        injection above, just applied to the MoE expert submodules instead of
        self_attn. Router / gate Linears are never touched: only leaves whose
        final path component is in ``_EXPERT_LEAF_NAMES[model_type]`` and
        whose full name contains ``.experts.`` (routed) or one of
        ``_SHARED_EXPERT_PATTERNS`` (shared) are wrapped.
        """
        leaf_names = self._EXPERT_LEAF_NAMES.get(model_type)
        if leaf_names is None:
            raise NotImplementedError(
                f"Expert LoRA injection for model_type={model_type!r} is not "
                f"implemented (gpt-oss experts are a fused tensor with no "
                f"per-expert nn.Linear; other families need an entry added to "
                f"LoRA._EXPERT_LEAF_NAMES)."
            )

        # Snapshot names first: we mutate submodules (setattr on their
        # parent) while iterating, and named_modules() over a tree that is
        # being mutated concurrently is unsafe.
        linear_names = [name for name, mod in model.named_modules() if isinstance(mod, nn.Linear)]

        n_routed, n_shared = 0, 0
        for name in linear_names:
            leaf = name.rsplit(".", 1)[-1]
            if leaf not in leaf_names:
                continue
            is_routed = ".experts." in name
            is_shared = (not is_routed) and any(p in name for p in self._SHARED_EXPERT_PATTERNS)

            if is_routed and lora_experts:
                parent, key, linear = find_module(model, name)
                setattr(parent, key, self._replace_linear_with_lora(linear, r, alpha, float16))
                n_routed += 1
            elif is_shared and lora_shared_expert:
                parent, key, linear = find_module(model, name)
                setattr(parent, key, self._replace_linear_with_lora(linear, r, alpha, float16))
                n_shared += 1

        if lora_experts and n_routed == 0:
            raise RuntimeError(
                f"lora_experts=True but no routed-expert Linear layers matched "
                f"(model_type={model_type!r}, leaf_names={leaf_names}); check "
                f"the model actually has MoE experts."
            )
        if lora_shared_expert and n_shared == 0:
            logger.warning(
                f"[LoRA] lora_shared_expert=True but no shared-expert Linear "
                f"layers matched for model_type={model_type!r} -- this family "
                f"likely has no shared expert."
            )
        logger.info(
            f"[LoRA] expert injection: {n_routed} routed-expert Linear layers, "
            f"{n_shared} shared-expert Linear layers"
        )
