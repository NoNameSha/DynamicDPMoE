import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

import argparse
import os
import time
from datetime import datetime
from filelock import FileLock
import src.tasks
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, Trainer, HfArgumentParser, Trainer, TrainingArguments, DataCollatorWithPadding, DataCollatorForTokenClassification
from typing import List, Union, Optional
import torch
from torch.nn.parameter import Parameter
import numpy as np
from dataclasses import dataclass, is_dataclass, asdict
from tqdm import tqdm
from src.tasks import get_task
import json
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.distributed.fsdp.fully_sharded_data_parallel import FullyShardedDataParallel as FSDP
from src.metrics import calculate_metric
from src.utils import *
from src.dp_trainer_aggzo import OurTrainer
import random
from functools import partial

@dataclass
class OurArguments(TrainingArguments):
    # dataset and sampling strategy
    task_name: str = "SST2" # task name should match the string before Dataset in the Dataset class name. We support the following task_name: SST2, RTE, CB, BoolQ, WSC, WIC, MultiRC, Copa, ReCoRD, SQuAD, DROP

    # Number of examples
    num_train: int = 0 # ICL mode: number of demonstrations; training mode: number of training samples
    num_dev: int = None # (only enabled with training) number of development samples
    num_eval: int = None # number of evaluation samples
    num_train_sets: int = None # how many sets of training samples/demos to sample; if None and train_set_seed is None, then we will sample one set for each evaluation sample
    train_set_seed: int = None # designated seed to sample training samples/demos
    result_file: str = None # file name for saving performance; if None, then use the task name, model name, and config

    # Model loading
    model_name: str = "facebook/opt-350M" # HuggingFace model name
    load_float16: bool = False # load model parameters as float16
    load_bfloat16: bool = False # load model parameters as bfloat16
    load_int8: bool = False # load model parameters as int8
    max_length: int = 2048 # max length the model can take
    no_auto_device: bool = False # do not load model by auto device; should turn this on when using FSDP

    # Calibration
    sfc: bool = False # whether to use SFC calibration
    icl_sfc: bool = False # whether to use SFC calibration for ICL samples

    # Training
    trainer: str = "none" 
    ## options
    ## - none: no training -- for zero-shot or in-context learning (ICL)
    ## - regular: regular huggingface trainer -- for fine-tuning
    ## - fo: first-order training
    only_train_option: bool = True # whether to only train the option part of the input
    train_as_classification: bool = False # take the log likelihood of all options and train as classification 

    # First-order perturbation (used only for FO pre-training)
    fo_eps: float = 1e-3 # perturbation eps for FO pre-training finite-difference

    # Prefix tuning
    prefix_tuning: bool = False # whether to use prefix tuning
    num_prefix: int = 5 # number of prefixes to use
    no_reparam: bool = True # do not use reparameterization trick
    prefix_init_by_real_act: bool = True # initialize prefix by real activations of random words

    # LoRA
    lora: bool = False # whether to use LoRA
    lora_alpha: int = 16 # alpha in LoRA
    lora_r: int = 8 # r in LoRA

    # Expert LoRA (MoE only, opt-in on top of --lora). False (default) =
    # regular LoRA, attention only -- unchanged behavior. True = also inject
    # LoRA adapters (same lora_r/lora_alpha) into every routed expert's FFN
    # Linear layers (w1/w2/w3 for mixtral/phimoe; gate_proj/up_proj/down_proj
    # for qwen*_moe/deepseek*/olmoe). Not supported for gpt-oss: its experts
    # are fused into one [num_experts, ...] tensor, not per-expert nn.Linear
    # modules, so there is nothing to wrap.
    lora_experts: bool = False
    # Also inject LoRA into each layer's shared expert (qwen*_moe / deepseek
    # "shared_expert(s)"). Only consulted when lora_experts=True.
    lora_shared_expert: bool = False

    # Generation
    sampling: bool = False # whether to use sampling
    temperature: float = 1.0 # temperature for generation
    num_beams: int = 1 # number of beams for generation
    top_k: int = None # top-k for generation
    top_p: float = 0.95 # top-p for generation
    max_new_tokens: int = 50 # max number of new tokens to generate
    eos_token: str = "\n" # end of sentence token

    # Saving
    save_model: bool = False # whether to save the model
    no_eval: bool = False # whether to skip evaluation
    tag: str = "" # saving tag

    # Linear probing
    linear_probing: bool = False # whether to do linear probing
    lp_early_stopping: bool = False # whether to do early stopping in linear probing
    head_tuning: bool = False # head tuning: only tune the LM head

    # Untie emb/lm_head weights
    untie_emb: bool = False # untie the embeddings and LM head

    # Display
    verbose: bool = False # verbose output

    # Non-diff objective
    non_diff: bool = False # use non-differentiable objective (only support F1 for SQuAD for now)

    # Auto saving when interrupted
    save_on_interrupt: bool = False # save model when interrupted (useful for long training)
    
    # DPAdamW / DP first-order common args
    dpfo: bool = False          # enable DP training (maps to first_order_optim in trainer)
    first_order_optim: bool = False # alias kept for roberta-A script compat
    dpfo_clip_threshold: float = 1.0
    estimate_clip: bool = False
    dp_epsilon: float = 6.0
    dp_delta: float = 1e-5

    # Keep trainable params in their loaded dtype (e.g. bf16) instead of
    # upcasting to fp32 before make_private(). Upcasting gives more numerical
    # headroom for AdamW state / DP noise / per-sample-gradient accumulators
    # but ~doubles the trainable-weight memory — critical for full-FT on
    # ~14B MoE.
    dp_trainable_fp32: bool = False

    # Poisson sampling
    dp_sample_rate: float = 0.008

    # DP logical batch size: all per-sample gradients within one such batch
    # are clipped and accumulated before a single noise-add + optimizer step.
    # Was hardcoded to 64 in get_train_dataloader; now configurable.
    dp_batch_size: int = 64

    # Optional gradient accumulation for memory: split each dp_batch_size
    # logical batch into physical micro-batches of this size (e.g. 16) via
    # Opacus's BatchMemoryManager. Forward/backward runs on dp_micro_batch_size
    # samples at a time; their clipped per-sample gradients accumulate into
    # p.summed_grad, and only the last micro-batch of the logical batch
    # triggers noise + the optimizer step -- so the effective batch size and
    # privacy accounting are unchanged, only peak activation memory drops.
    # 0 (default) disables micro-batching (one forward/backward over the full
    # dp_batch_size, matching the previous behavior). Only takes effect when
    # dpfo/first_order_optim is enabled.
    dp_micro_batch_size: int = 0

    # Number of random directions (used for logging / FO pre-training)
    n: int = 64

    # Optimizer
    optimizer: str = "adam"   # "adam" or "sgd"

    # Layer freezing (consistent with roberta-A DynamicTrainingArguments)
    fix_layers: int = 0                           # freeze bottom-N layers
    use_single_layer_freeze: bool = False         # use freeze_layer_index list
    freeze_layer_index: List[int] = None          # layer indices to freeze; None = no freeze
    use_attention_freeze: bool = False            # train only attention layers

    # DP noise reproducibility
    random_direction_seed: int = -1   # base seed for DP noise; -1 = truly random
    sampler_seed: int = None          # seed for Poisson batch sampler

    # SAT (Sharpness-Aware Training) variant
    fo_sat: bool = False
    sat_rho: float = 2.0

    # MoE-specific freezing
    train_only_experts: bool = False     # train only routed (and shared) experts
    freeze_experts: bool = False         # freeze routed experts
    freeze_router: bool = False          # freeze gate / router
    freeze_shared_expert: bool = False   # freeze shared expert (qwen*_moe / deepseek)

    # MoE routing knobs. -1 (default) keeps the checkpoint's own setting.
    moe_top_k: int = -1                  # per-token active experts (num_experts_per_tok)
    moe_num_shared_experts: int = -1     # number of shared experts (deepseek n_shared_experts)

    # MoE load-balancing (router) aux loss. Default OFF.
    # When ON, the wrapper enables output_router_logits and adds the
    # family-specific load_balancing_loss_func * coef to the LM loss.
    # NOTE: only takes effect when router is trainable (i.e. MODE=ft and not
    # --freeze_router); for LoRA runs the router has no grad so aux is a no-op.
    # Also skipped on the DP per-sample path (dpfo=True) because the aux
    # term is batch-aggregated, not per-example -- incompatible with
    # per-sample gradient accounting regardless of grad_sample_mode.
    moe_aux_loss: bool = False
    moe_aux_loss_coef: float = -1.0      # <0 = use config.router_aux_loss_coef

    # MoE expert-pick logging. 0 = off; N > 0 = print per-layer top-k expert
    # counts every N optimizer steps (uses forward hooks on router modules).
    moe_print_expert_steps: int = 0

    # MoE expert activation histogram mode. When True, run a single inference
    # pass over the (private) train set, accumulate per-layer top-k router pick
    # counts, save to .npy with shape [num_moe_layers, num_experts], and exit
    # without any training. Output path defaults to <output_dir>/expert_hist.npy
    # when --moe_expert_hist_output is empty.
    moe_expert_hist_mode: bool = False
    moe_expert_hist_output: str = ""

    # Histogram counting mode:
    #   token  (default): every non-padding token contributes its top-k picks;
    #                     total = num_tokens * k. Diagnostic only.
    #   record (opt-in) : the DP selection query. Record z_i contributes
    #                       h[i,l,e] = (1/T_i) * sum_t 1[e in TopM]/m_l
    #                     with T_i = non-padding tokens, so sum_e h[i,l,e] = 1
    #                     and ||h[i,l]||_2 <= 1/sqrt(m_l). The .npy holds the
    #                     average h_bar = (1/N) sum_i h_i (float64); replace-one
    #                     L2 sensitivity sqrt(2*sum_l 1/m_l)/N goes in the sidecar.
    # token_k overrides the router's per-token k = m_l (-1 = checkpoint default).
    moe_expert_hist_record_level: bool = False
    moe_expert_hist_token_k: int = -1
    moe_expert_hist_record_r: int = 1   # DEPRECATED: ignored in record mode

    # Record-level only: shuffle the dataset and assign each record to ONE
    # MoE layer (round-robin in layer-ascending order). Layer ℓ averages only
    # the ~N/L records assigned to it, and parallel composition gives the
    # per-row sensitivity sqrt(2/m_l)/N_l. partition_seed=-1 → use args.seed.
    moe_expert_hist_partition_per_layer: bool = False
    moe_expert_hist_partition_seed: int = -1

    # Selective expert training. When moe_expert_select_meta is a valid DP
    # sidecar (written by examples/inspect_expert_hist.py --dp_epsilon) AND
    # moe_expert_select_ratio = p > 0, the trainer keeps
    #   S_l = TopK_e h_tilde[l,e],  k_l = max(1, ceil(p * E_l))
    # trainable per layer (ranked by `dp_expert_ids`) and freezes everything
    # else. Selection is per layer because router scores are only comparable
    # within a layer. Example: p=0.1 with 60 experts/layer → 6 trainable.
    moe_expert_select_meta: str = ""
    moe_expert_select_ratio: float = 0.0

    # Hard-routing: when True the router can ONLY send tokens to the selected
    # experts (-inf mask on the rest, top_k capped to len(selected) when
    # smaller). Default False = what the method specifies: the router stays
    # unrestricted during fine-tuning and inference, experts outside S_l remain
    # active but frozen (soft freeze).
    moe_expert_select_hard_route: bool = False

    # Random baseline: when True, pick ceil(ratio*num_experts) experts per
    # layer uniformly at random (seeded by moe_expert_select_random_seed; -1
    # reuses args.seed), overriding the meta-driven DP top-r selection.
    moe_expert_select_random: bool = False
    moe_expert_select_random_seed: int = -1

    # When True, after installing the hard-routing mask replace every
    # non-selected expert with a no-param stub and call empty_cache() so the
    # original expert weights are reclaimed from GPU. Requires
    # moe_expert_select_hard_route=True (otherwise the router can still
    # dispatch tokens to dropped experts and crash). Irreversible — weights
    # are gone for the rest of the process; reload the checkpoint to change
    # selection.
    moe_expert_select_drop_frozen: bool = False

    # Run gc + cuda.empty_cache() every N optimizer steps to defragment the
    # caching allocator. MoE forwards route different experts each step →
    # variable activation shapes → fragmentation. Default 10.
    mem_clean_every: int = 10

    # Override the literal directory each task loads from. Point it at
    # data/generated_data (for *.csv tasks like SST2/MNLI/QQP/QNLI), or at
    # data/original/<task> (for original-format loaders like SST-5, MNLI parquet),
    # or anywhere else. Empty = each task uses its built-in default subpath under
    # <repo>/data/. Exported to env MOE_DATA_DIR so src/tasks.py can pick it up.
    data_dir: str = ""

    # Allow loading models that require custom modeling code (e.g. deepseek-moe).
    trust_remote_code: bool = False

    # FO pre-training on public data (non-DP warmup)
    fo_pretrain_steps: int = 0

    # Layer-wise optimization
    layer_wise_optim: bool = False

    # Result log file
    log_file: str = "log"


def parse_args():
    parser = argparse.ArgumentParser()
    parser = HfArgumentParser(OurArguments)
    args = parser.parse_args_into_dataclasses()[0]
    if getattr(args, "data_dir", ""):
        os.environ["MOE_DATA_DIR"] = args.data_dir
    print(args)
    return args


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Framework:

    def __init__(self, args, task):
        self.args = args
        self.task = task
        self.model, self.tokenizer = self.load_model()

    def _unwrap_for_eval(self, model):
        # DDP / DataParallel
        if hasattr(model, "module"):
            model = model.module

        # Opacus GradSampleModule / GradSampleModuleFastGradientClipping
        if hasattr(model, "_module"):
            model = model._module

        return model


    def load_model(self):
        """
        Load HuggingFace models
        """
        # ----- MoE family detection (by lower-cased HF id) -----
        mn = self.args.model_name.lower()
        is_mixtral       = "mixtral"        in mn
        is_phi_moe       = "phi-3.5-moe"    in mn or "phimoe" in mn
        is_qwen3_moe     = "qwen3" in mn and "moe"  in mn or "qwen3-30b-a3b" in mn or "a3b" in mn
        is_qwen15_moe    = ("qwen1.5-moe" in mn) or ("qwen1_5-moe" in mn) or ("qwen2-moe" in mn)
        is_deepseek_moe  = "deepseek" in mn and "moe" in mn
        is_gpt_oss       = "gpt-oss" in mn or "gpt_oss" in mn
        # allenai/OLMoE-1B-7B-0125 (and -Instruct / -SFT / -DPO) — native
        # `olmoe` model_type in transformers >=4.45, so no trust_remote_code
        # needed. 16 layers x 64 experts, top-k=8, no shared expert, 1.3B
        # active / 6.9B total. Matches only "olmoe", never the dense
        # allenai/OLMo* checkpoints.
        is_olmoe         = "olmoe" in mn
        is_moe = any((is_mixtral, is_phi_moe, is_qwen3_moe, is_qwen15_moe,
                      is_deepseek_moe, is_gpt_oss, is_olmoe))

        # deepseek-moe and (some) phi/qwen MoE checkpoints ship custom modeling code
        # → trust_remote_code is required to load them.
        trust_remote = bool(getattr(self.args, "trust_remote_code", False)) \
            or is_deepseek_moe or is_phi_moe or is_qwen15_moe or is_gpt_oss

        # MoE checkpoints are large and natively bf16; warn if user picked fp16 / fp32.
        if is_moe and not (self.args.load_bfloat16 or self.args.load_float16):
            logger.warning(
                f"[MoE] {self.args.model_name} is large; consider --load_bfloat16 to fit in memory."
            )

        with count_time("Loading model with FP%d" % (16 if self.args.load_float16 else 32)):
            free_in_GB = int(torch.cuda.mem_get_info()[0]/1024**3)
            config = AutoConfig.from_pretrained(
                self.args.model_name, trust_remote_code=trust_remote
            )

            # ----- MoE routing knobs -----
            # If user did not set the CLI flag (-1), we keep the checkpoint default.
            # The detected default is always logged so the user can see what
            # the checkpoint ships with (Mixtral=2, Phi-3.5-MoE=2,
            # Qwen1.5-MoE-A2.7B=4, Qwen3-30B-A3B=8, DeepSeek-MoE-16B=6,
            # gpt-oss=4, OLMoE-1B-7B=8).
            if is_moe:
                _topk_attr = next(
                    (a for a in ("num_experts_per_tok", "num_experts_per_token",
                                 "experts_per_token")
                     if hasattr(config, a)),
                    None,
                )
                if _topk_attr is not None:
                    cur = getattr(config, _topk_attr)
                    if self.args.moe_top_k > 0 and self.args.moe_top_k != cur:
                        setattr(config, _topk_attr, self.args.moe_top_k)
                        logger.info(
                            f"[MoE] override {_topk_attr}: {cur} -> {self.args.moe_top_k}"
                        )
                    else:
                        logger.info(f"[MoE] using checkpoint default {_topk_attr}={cur}")

                # Shared experts: deepseek uses n_shared_experts (an integer count);
                # qwen*_moe carries a single shared expert sized via
                # shared_expert_intermediate_size and cannot be re-counted.
                if hasattr(config, "n_shared_experts"):
                    cur_s = getattr(config, "n_shared_experts")
                    if self.args.moe_num_shared_experts >= 0 \
                            and self.args.moe_num_shared_experts != cur_s:
                        config.n_shared_experts = self.args.moe_num_shared_experts
                        logger.info(
                            f"[MoE] override n_shared_experts: {cur_s} "
                            f"-> {self.args.moe_num_shared_experts}"
                        )
                    else:
                        logger.info(f"[MoE] using checkpoint default n_shared_experts={cur_s}")
                elif self.args.moe_num_shared_experts >= 0:
                    logger.warning(
                        f"[MoE] --moe_num_shared_experts was set but "
                        f"{self.args.model_name} has no n_shared_experts field; "
                        f"ignoring."
                    )

            if self.args.untie_emb:
                # Untie embeddings/LM head
                logger.warn("Untie embeddings and LM head")
                config.tie_word_embeddings = False
            if self.args.head_tuning:
                # Head tuning
                from src.ht_opt import OPTForCausalLM
                model = OPTForCausalLM.from_pretrained(
                    self.args.model_name,
                    config=config,
                )
            elif self.args.no_auto_device:
                # No auto device (use for FSDP)
                model = AutoModelForCausalLM.from_pretrained(
                    self.args.model_name,
                    config=config,
                    trust_remote_code=trust_remote,
                )
            else:
                # Auto device loading
                torch_dtype = torch.float32
                if self.args.load_float16:
                    torch_dtype = torch.float16
                elif self.args.load_bfloat16:
                    torch_dtype = torch.bfloat16
                # NOT `getattr(self.args, "local_rank", -1)`: transformers' lazy
                # TrainingArguments._setup_devices() (triggered by any earlier access
                # to self.args.n_gpu/.device, e.g. logging) sets self.args.local_rank =
                # accelerate PartialState.local_process_index, which is 0 for EVERY
                # single-process run, not just real torchrun/torch.distributed.launch
                # ones. Trusting that fallback made every plain `python run_dpaggzo.py`
                # look like "under DDP" (local_rank=0 != -1), skipping the device_map=
                # 'auto' branch below and pinning the whole model onto cuda:0 while
                # self.args.n_gpu still reported every visible (pooled) GPU -- which
                # src/dp_trainer_aggzo.py's `if self.args.n_gpu > 1: DataParallel(model)`
                # then wrapped around that single-device model, splitting the batch and
                # breaking the num_options reshape in forward_wrap_with_option_len_dpfo
                # (RuntimeError: shape '[-1, 2]' is invalid for input of size 59).
                # Detect *real* DDP the same robust way dp_trainer_aggzo.py already does:
                # LOCAL_RANK env var present AND a process group actually initialized --
                # both only true under an actual torchrun launch.
                local_rank = (
                    int(os.environ["LOCAL_RANK"])
                    if "LOCAL_RANK" in os.environ and torch.distributed.is_initialized()
                    else -1
                )
                quant_kwargs = {}
                if self.args.load_int8:
                    from transformers import BitsAndBytesConfig
                    quant_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
                # MoE: transformers 4.56 stores experts as per-expert nn.Linear MLPs,
                # which Opacus handles natively — no extra kwarg needed. The 5.x
                # `experts_implementation="eager"` knob doesn't exist on 4.56.
                moe_kwargs = {}
                if local_rank != -1:
                    # DDP mode: each process owns exactly one GPU; device_map='auto' conflicts with DDP
                    model = AutoModelForCausalLM.from_pretrained(
                        self.args.model_name,
                        config=config,
                        torch_dtype=torch_dtype,
                        trust_remote_code=trust_remote,
                        **moe_kwargs,
                        **quant_kwargs,
                    ).to(f"cuda:{local_rank}")
                else:
                    model = AutoModelForCausalLM.from_pretrained(
                        self.args.model_name,
                        config=config,
                        device_map='auto',
                        torch_dtype=torch_dtype,
                        max_memory={i: f'{free_in_GB-5}GB' for i in range(torch.cuda.device_count())},
                        trust_remote_code=trust_remote,
                        **moe_kwargs,
                        **quant_kwargs,
                    )

            model.eval()

        # ----- Tokenizer -----
        # MoE tokenizers (mixtral, qwen3-moe, phi-3.5-moe, gpt-oss, deepseek-moe)
        # are sentencepiece/tiktoken-based; the slow tokenizer may be missing or
        # extremely slow, so prefer the fast tokenizer for these families.
        use_fast = is_moe
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                self.args.model_name,
                use_fast=use_fast,
                trust_remote_code=trust_remote,
            )
        except Exception:
            # Fall back to the opposite fast/slow setting for tokenizers without
            # a converter (some custom-code MoE checkpoints).
            tokenizer = AutoTokenizer.from_pretrained(
                self.args.model_name,
                use_fast=not use_fast,
                trust_remote_code=trust_remote,
            )

        # ----- Tokenizer bug fixes per family -----
        if "opt" in mn:
            tokenizer.bos_token_id = 0

        if "llama" in mn:
            # LLaMA padding token
            tokenizer.pad_token_id = 0  # technically <unk>

        # MoE tokenizers often have no pad_token defined → fall back to eos.
        if is_moe and tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is not None:
                tokenizer.pad_token = tokenizer.eos_token
                tokenizer.pad_token_id = tokenizer.eos_token_id
            else:
                tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
                model.resize_token_embeddings(len(tokenizer))

        # Keep model.config.pad_token_id in sync — used by forward_wrap_with_option_len_dpfo
        # to mask out padded positions in the loss.
        if getattr(model.config, "pad_token_id", None) is None:
            model.config.pad_token_id = tokenizer.pad_token_id

        # Prefix tuning/LoRA
        if self.args.prefix_tuning:
            from src.prefix import PrefixTuning
            PrefixTuning(model, num_prefix=self.args.num_prefix, reparam=not self.args.no_reparam, float16=self.args.load_float16, init_by_real_act=self.args.prefix_init_by_real_act)
        if self.args.lora:
            from src.lora import LoRA
            LoRA(
                model,
                r=self.args.lora_r,
                alpha=self.args.lora_alpha,
                float16=self.args.load_float16,
                lora_experts=getattr(self.args, "lora_experts", False),
                lora_shared_expert=getattr(self.args, "lora_shared_expert", False),
            )

        if self.args.head_tuning:
            if model.config.model_type == "opt":
                head_name = "lm_head" if self.args.untie_emb else "embed_tokens"
            else:
                raise NotImplementedError
            for n, p in model.named_parameters():
                if head_name not in n:
                    p.requires_grad = False
                else:
                    logger.info(f"Only tuning {n}")

        return model, tokenizer


    # def forward(self, input_ids, option_len=None, generation=False):
    #     """
    #     Given input_ids and the length of the option, return the log-likelihood of each token in the option.
    #     For generation tasks, return the generated text.
    #     This function is only for inferencefloat16
    #     """
    #     input_ids = torch.tensor([input_ids]).to(self.model.device)
        

    #     if generation:
    #         args = self.args
    #         # Autoregressive generation
    #         outputs = self.model.generate(
    #             input_ids, do_sample=args.sampling, temperature=args.temperature, 
    #             num_beams=args.num_beams, top_p=args.top_p, top_k=args.top_k, max_new_tokens=min(args.max_new_tokens, args.max_length - input_ids.size(1)), 
    #             num_return_sequences=1, eos_token_id=[self.tokenizer.encode(args.eos_token, add_special_tokens=False)[-1], self.tokenizer.eos_token_id],
    #         )
    #         # For generation, directly return the text output
    #         output_text = self.tokenizer.decode(outputs[0][input_ids.size(1):], skip_special_tokens=True).strip()
    #         return output_text
    #     else:
    #         with torch.inference_mode():
    #             self.model.eval()
    #             logits = self.model(input_ids=input_ids).logits
    #         labels = input_ids[0, 1:]
    #         logits = logits[0, :-1] 
    #         log_probs = F.log_softmax(logits, dim=-1)

    #         selected_log_probs = log_probs[torch.arange(len(labels)).to(labels.device), labels]
    #         selected_log_probs = selected_log_probs.cpu().detach()
    #         # Only return the option (candidate) part
    #         return selected_log_probs[-option_len:]

    def forward(self, input_ids, option_len=None, generation=False):
        """
        Given input_ids and the length of the option, return the log-likelihood of each token in the option.
        For generation tasks, return the generated text.
        This function is only for inference.
        """
        eval_model = self._unwrap_for_eval(self.model)
        eval_model.eval()

        device = next(eval_model.parameters()).device
        input_ids = torch.tensor([input_ids], device=device)

        if generation:
            args = self.args
            outputs = eval_model.generate(
                input_ids,
                do_sample=args.sampling,
                temperature=args.temperature,
                num_beams=args.num_beams,
                top_p=args.top_p,
                top_k=args.top_k,
                max_new_tokens=min(args.max_new_tokens, args.max_length - input_ids.size(1)),
                num_return_sequences=1,
                eos_token_id=[
                    self.tokenizer.encode(args.eos_token, add_special_tokens=False)[-1],
                    self.tokenizer.eos_token_id,
                ],
            )
            output_text = self.tokenizer.decode(
                outputs[0][input_ids.size(1):],
                skip_special_tokens=True
            ).strip()
            return output_text

        else:
            with torch.inference_mode():
                logits = eval_model(input_ids=input_ids).logits

            labels = input_ids[0, 1:]
            logits = logits[0, :-1]
            log_probs = F.log_softmax(logits, dim=-1)

            selected_log_probs = log_probs[
                torch.arange(len(labels), device=labels.device),
                labels
            ]
            selected_log_probs = selected_log_probs.cpu().detach()

            return selected_log_probs[-option_len:]


    def one_step_pred(self, train_samples, eval_sample, verbose=False):
        """
        Return the prediction on the eval sample. In ICL, use train_samples as demonstrations
        """

        verbose = verbose or self.args.verbose
        if verbose:
            logger.info("========= Example =========")
            logger.info(f"Candidate: {eval_sample.candidates}")
            logger.info(f"Correct candidate: {eval_sample.correct_candidate}")

        # Encode (add prompt and tokenize) the sample; if multiple-choice/classification, encode all candidates (options)
        encoded_candidates, option_lens = encode_prompt(
            self.task, self.task.get_template(), train_samples, eval_sample, self.tokenizer, max_length=self.args.max_length, 
            generation=self.task.generation, max_new_tokens=self.args.max_new_tokens
        )

        # Calibration
        if self.args.sfc or self.args.icl_sfc:
            sfc_encoded_candidates, sfc_option_lens = encode_prompt(self.task, self.task.get_template(), 
                train_samples, eval_sample, self.tokenizer, max_length=self.args.max_length,
                sfc=self.args.sfc, icl_sfc=self.args.icl_sfc, generation=self.task.generation, 
                max_new_tokens=self.args.max_new_tokens
            )

        outputs = []
        if self.task.generation:
            # For generation tasks, return the autoregressively-generated text
            output_text = self.forward(encoded_candidates[0], generation=True)
            if verbose:
                logger.info("=== Prompt ===")
                logger.info(self.tokenizer.decode(encoded_candidates[0]))
                logger.info(f"Output: {output_text}") 
            return Prediction(correct_candidate=eval_sample.correct_candidate, predicted_candidate=output_text)
        else:
            # For classification/multiple-choice, calculate the probabilities of all candidates
            for candidate_id, encoded_candidate in enumerate(encoded_candidates):
                selected_log_probs = self.forward(encoded_candidate, option_len=option_lens[candidate_id])
                if verbose:
                    if candidate_id == 0:
                        logger.info("=== Candidate %d ===" % candidate_id)
                        logger.info(self.tokenizer.decode(encoded_candidate))
                    else:
                        logger.info("=== Candidate %d (without context)===" % candidate_id)
                        logger.info(self.tokenizer.decode(encoded_candidate).split(self.task.train_sep)[-1])
                    logger.info(f"Log probabilities of the option tokens: {selected_log_probs}")

                if self.args.sfc or self.args.icl_sfc:
                    sfc_selected_log_probs = self.forward(sfc_encoded_candidates[candidate_id], option_len=sfc_option_lens[candidate_id])
                    if verbose:
                        logger.info("=== Candidate %d (without context) SFC ===" % candidate_id)
                        logger.info(self.tokenizer.decode(sfc_encoded_candidates[candidate_id]).split(self.task.train_sep)[-1])
                        logger.info(f"Log probabilities of the option tokens: {sfc_selected_log_probs}")

                outputs.append({"log_probs": selected_log_probs, "sfc_log_probs": sfc_selected_log_probs if self.args.sfc or self.args.icl_sfc else None})

            if self.args.sfc or self.args.icl_sfc:
                # Calibrated probabilities (surface form competition; https://arxiv.org/pdf/2104.08315.pdf)
                # log p(candidate | input) = log p_lm(candidate | input) - log p_lm(candidate | sfc prompt)
                scores = [x['log_probs'].sum().item() - x['sfc_log_probs'].sum().item() for x in outputs]
            else:
                # (Default) length-normalized log probabilities
                # log p(candidate | input) = log p_lm(candidate | input) / |candidate #tokens|
                scores = [x['log_probs'].mean().item() for x in outputs]

            if verbose:
                logger.info(f"Prediction scores: {scores}")

            if isinstance(eval_sample.correct_candidate, list):
                # For some datasets there are multiple correct answers
                correct_candidate_id = [eval_sample.candidates.index(c) for c in eval_sample.correct_candidate]
            else:
                correct_candidate_id = eval_sample.candidates.index(eval_sample.correct_candidate)

            return Prediction(correct_candidate=correct_candidate_id, predicted_candidate=int(np.argmax(scores)))


    def evaluate(self, train_samples, eval_samples, one_train_set_per_eval_sample=False):
        """
        Evaluate function. If one_train_set_per_eval_sample is True, then each eval sample has its own training (demonstration) set.
        """
        if one_train_set_per_eval_sample:
            logger.info(f"There are {len(eval_samples)} validation samples and one train set per eval sample")
        else:
            logger.info(f"There are {len(train_samples)} training samples and {len(eval_samples)} validation samples")

        # Prediction loop
        predictions = []
        for eval_id, eval_sample in enumerate(tqdm(eval_samples)):
            predictions.append(
                self.one_step_pred(train_samples[eval_id] if one_train_set_per_eval_sample else train_samples, eval_sample, verbose=(eval_id < 3))
            )

        # Calculate metrics — support a list (metric_names) or a single name (metric_name).
        # metric_names takes priority; the first entry is treated as the primary metric.
        metric_names = getattr(self.task, "metric_names", None)
        if metric_names:
            metrics = {name: calculate_metric(predictions, name) for name in metric_names}
        else:
            metric_name = getattr(self.task, "metric_name", "accuracy")
            metrics = {metric_name: calculate_metric(predictions, metric_name)}
        return metrics

    def compute_loss_on_samples(self, samples):
        """
        Compute mean cross-entropy loss (option/answer tokens only) over a list of samples.
        Uses teacher-forcing: loss is masked to the last option_len tokens only,
        consistent with the training objective.
        Returns the mean loss rounded to 4 decimal places, or 0.0 on empty input.
        """
        if not samples:
            return 0.0

        # Unwrap DDP / Opacus wrappers if present
        model = self.model
        if hasattr(model, "module"):
            model = model.module
        if hasattr(model, "_module"):
            model = model._module

        device = next(model.parameters()).device
        model.eval()

        total_loss = 0.0
        n_ok = 0
        with torch.no_grad():
            for sample in tqdm(samples, desc="loss"):
                try:
                    encoded_candidates, option_lens = encode_prompt(
                        self.task, self.task.get_template(), [], sample, self.tokenizer,
                        max_length=self.args.max_length, generation=self.task.generation,
                        generation_with_gold=True, max_new_tokens=self.args.max_new_tokens,
                    )
                except Exception:
                    continue

                if self.task.generation:
                    correct_candidate_id = 0
                elif isinstance(sample.correct_candidate, list):
                    correct_candidate_id = sample.candidates.index(sample.correct_candidate[0])
                else:
                    correct_candidate_id = sample.candidates.index(sample.correct_candidate)

                input_ids = torch.tensor([encoded_candidates[correct_candidate_id]]).to(device)
                labels = input_ids.clone()
                option_len = option_lens[correct_candidate_id]
                # Mask context tokens so loss is computed on answer tokens only
                labels[0, :-option_len] = -100

                try:
                    outputs = model(input_ids=input_ids, labels=labels)
                    loss = outputs.loss if hasattr(outputs, "loss") else outputs[0]
                    if loss is not None and not torch.isnan(loss):
                        total_loss += loss.item()
                        n_ok += 1
                except Exception:
                    continue

        return round(total_loss / n_ok, 4) if n_ok > 0 else 0.0


    def train(self, train_samples, eval_samples):
        """
        Training function
        """
        # Set tokenizer to left padding (so that all the options are right aligned)
        self.tokenizer.padding_side = "left"

        class HFDataset(Dataset):

            def __init__(self, data):
                self.data = data

            def __len__(self):
                return len(self.data)

            def __getitem__(self, idx):
                return self.data[idx]


        def _convert(samples):
            """
            Convert samples to HF-compatible dataset
            """
            data = []
            for sample in samples:
                encoded_candidates, option_lens = encode_prompt(
                    self.task, self.task.get_template(), [], sample, self.tokenizer, 
                    max_length=self.args.max_length, generation=self.task.generation, generation_with_gold=True, 
                    max_new_tokens=self.args.max_new_tokens
                )
                if self.task.generation:
                    correct_candidate_id = 0
                elif isinstance(sample.correct_candidate, list):
                    correct_candidate_id = sample.candidates.index(sample.correct_candidate[0])
                else:
                    correct_candidate_id = sample.candidates.index(sample.correct_candidate)
                
                if self.args.non_diff:
                    # For non-differentiable objective, there is no teacher forcing thus the 
                    # current answer part is removed
                    encoded_candidates[correct_candidate_id] = encoded_candidates[correct_candidate_id][:-option_lens[correct_candidate_id]]

                if self.args.train_as_classification:
                    # For classification, we provide the label as the correct candidate id
                    data.append([{"input_ids": encoded_candidates[_i], "labels": correct_candidate_id, "option_len": option_lens[_i], "num_options": len(sample.candidates)} for _i in range(len(encoded_candidates))])
                elif self.args.only_train_option:
                    # Otherwise, it is just LM-style teacher forcing
                    if self.args.non_diff:
                        # For non-differentiable objective, we need to provide the gold answer to calculate F1/acc
                        data.append({"input_ids": encoded_candidates[correct_candidate_id], "labels": encoded_candidates[correct_candidate_id], "option_len": option_lens[correct_candidate_id], "gold": sample.correct_candidate})
                    else:
                        data.append({"input_ids": encoded_candidates[correct_candidate_id], "labels": encoded_candidates[correct_candidate_id], "option_len": option_lens[correct_candidate_id]})
                else:
                    data.append({"input_ids": encoded_candidates[correct_candidate_id], "labels": encoded_candidates[correct_candidate_id]})
            return data

        with count_time("Tokenizing training samples"):
            train_dataset = HFDataset(_convert(train_samples))
            eval_dataset = HFDataset(_convert(eval_samples))
        
        if self.args.only_train_option and not self.args.non_diff:
            # If --only_train_option and not with a non-differentiable objective, we wrap the forward function
            self.model.original_forward = self.model.forward
            # If aux loss is requested, ask the model to return per-layer router
            # logits so the wrapper can compute load_balancing_loss_func.
            if getattr(self.args, "moe_aux_loss", False):
                if hasattr(self.model.config, "output_router_logits"):
                    self.model.config.output_router_logits = True
                    logger.info("[MoE-aux] enabled output_router_logits on model config")
                else:
                    logger.warning(
                        "[MoE-aux] model config has no output_router_logits field; "
                        "aux loss will be skipped at runtime."
                    )
            self.model.forward = partial(
                forward_wrap_with_option_len_dpfo.__get__(self.model, type(self.model)),
                dpfo=self.args.dpfo,
                aux_loss=getattr(self.args, "moe_aux_loss", False),
                aux_loss_coef=getattr(self.args, "moe_aux_loss_coef", -1.0),
            )


        if self.args.non_diff:
            collator = NondiffCollator
        else:
            collator = DataCollatorForTokenClassification

        # Single-pass expert activation histogram. Runs ONE inference pass over
        # the (private) train set, saves per-layer router pick counts as .npy,
        # and exits without any training. Delegated to OurTrainer.collect_expert_histogram.
        if getattr(self.args, "moe_expert_hist_mode", False):
            data_collator = (
                DataCollatorWithPaddingAndNesting(self.tokenizer, pad_to_multiple_of=8)
                if self.args.train_as_classification
                else collator(self.tokenizer, pad_to_multiple_of=8)
            )
            hist_trainer = OurTrainer(
                model=self.model,
                args=self.args,
                train_dataset=train_dataset,
                eval_dataset=eval_dataset,
                tokenizer=self.tokenizer,
                data_collator=data_collator,
                task_name=self.args.task_name,
            )
            _tk = getattr(self.args, "moe_expert_hist_token_k", -1)
            _pseed = getattr(self.args, "moe_expert_hist_partition_seed", -1)
            hist_trainer.collect_expert_histogram(
                record_level=getattr(self.args, "moe_expert_hist_record_level", False),
                token_top_k=_tk if _tk > 0 else None,
                record_top_r=getattr(self.args, "moe_expert_hist_record_r", 1),
                partition_per_layer=getattr(self.args, "moe_expert_hist_partition_per_layer", False),
                partition_seed=_pseed if _pseed >= 0 else None,
            )
            return

        trainer = OurTrainer(
            model=self.model,
            args=self.args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=self.tokenizer,
            data_collator=DataCollatorWithPaddingAndNesting(self.tokenizer, pad_to_multiple_of=8) if self.args.train_as_classification else collator(self.tokenizer, pad_to_multiple_of=8),
            task_name=self.args.task_name,
        )
        if self.args.save_on_interrupt:
            trainer.add_callback(SIGUSR1Callback())

        # Resume training from a last checkpoint
        last_checkpoint = None
        from transformers.trainer_utils import get_last_checkpoint
        if os.path.isdir(self.args.output_dir) and not getattr(self.args, "overwrite_output_dir", False):
            last_checkpoint = get_last_checkpoint(self.args.output_dir)
        if last_checkpoint is not None and self.args.resume_from_checkpoint is None:
            logger.info(
                f"Checkpoint detected, resuming training at {last_checkpoint}. To avoid this behavior, change "
                "the `--output_dir` or add `--overwrite_output_dir` to train from scratch."
            )
        if self.args.resume_from_checkpoint is not None:
            last_checkpoint = self.args.resume_from_checkpoint
        # don't reuse checkpoint
        trainer.train(resume_from_checkpoint=None) 

        # Explicitly save the model
        if self.args.save_model:
            logger.warn("Save model..")
            trainer.save_model()
        
        # # FSDP compatibility
        # self.model = trainer.model 
        
        # # Reset the forward function for evaluation
        # if self.args.only_train_option and not self.args.non_diff:
        #     if type(self.model) == FSDP:
        #         logger.info("This is an FSDP model now. Be careful when assigning back the original forward function")
        #         self.model._fsdp_wrapped_module.forward = self.model._fsdp_wrapped_module.original_forward
        #     else:
        #         # self.model.forward = self.model.original_forward
        #         model = self.model
        #         if hasattr(model, "module"):
        #             model = model.module
        #         if hasattr(model, "_module"):
        #             model = model._module

        #         if hasattr(model, "original_forward"):
        #             model.forward = model.original_forward

        # FSDP / Opacus / DDP compatibility:
        # after training, evaluation should use the clean base model, not the Opacus wrapper.
        model = trainer.model

        if type(model) == FSDP:
            logger.info("This is an FSDP model now. Unwrapping FSDP for evaluation.")
            model = model._fsdp_wrapped_module
        else:
            model = self._unwrap_for_eval(model)

        # Restore the original HF forward for evaluation.
        if self.args.only_train_option and not self.args.non_diff:
            if hasattr(model, "original_forward"):
                model.forward = model.original_forward

        # IMPORTANT: permanently switch Framework.model to base model for framework.evaluate().
        self.model = model


def result_file_tag(args):
    """
    Get the result file tag
    """
    save_model_name = args.model_name.split("/")[-1]
    sfc_tag = "-sfc" if args.sfc else ""
    icl_sfc_tag = "-icl_sfc" if args.icl_sfc else ""
    sample_eval_tag = "-sampleeval%d" % args.num_eval if args.num_eval is not None else ""
    sample_train_tag = "-ntrain%d" % args.num_train if args.num_train > 0 else ""
    sample_dev_tag = "-ndev%d" % args.num_dev if args.num_dev is not None else ""
    customized_tag = f"-{args.tag}" if len(args.tag) > 0 else ""
    return f"{args.task_name}-{save_model_name}" + sfc_tag + icl_sfc_tag + sample_eval_tag + sample_train_tag + sample_dev_tag + customized_tag


def _save_results(args, metrics, train_set_seed, tag=""):
    """
    Save evaluation results following the Roberta-A convention:

    1. Write a human-readable  {output_dir}/eval_results_{task_name}{tag}.txt
       (one "key = value" line per metric — mirrors Roberta-A's eval_results_*.txt).

    2. Write / append a JSON result file to result/ (existing behaviour),
       enriched with the key training hyper-parameters so every record is
       self-contained.

    3. Append a one-line summary to args.log_file (Filelock-protected) so
       runs launched in parallel do not corrupt each other's entries.
    """
    # ── 1. Per-eval txt in output_dir (Roberta-A style) ──────────────────
    os.makedirs(args.output_dir, exist_ok=True)
    txt_path = os.path.join(args.output_dir, f"eval_results_{args.task_name}{tag}.txt")
    logger.info(f"***** Eval results {args.task_name}{tag} *****")
    with open(txt_path, "w") as f:
        for key, value in metrics.items():
            logger.info("  %s = %s", key, value)
            f.write(f"{key} = {value}\n")

    # ── 2. Enriched JSON in result/ (augmented existing behaviour) ────────
    os.makedirs("result", exist_ok=True)
    json_path = (
        f"result/{result_file_tag(args)}{tag}.json"
        if args.result_file is None
        else args.result_file
    )
    full_record = dict(metrics)
    full_record.update({
        "time":                  str(datetime.now()),
        "output_dir":            args.output_dir,
        "task_name":             args.task_name,
        "model_name":            args.model_name,
        "num_train":             args.num_train,
        "train_set_seed":        train_set_seed,
        # DP hyper-parameters
        "dp_epsilon":            args.dp_epsilon,
        "dp_delta":              args.dp_delta,
        "dpfo_clip_threshold": args.dpfo_clip_threshold,
        "dp_sample_rate":        args.dp_sample_rate,
        # Optimisation hyper-parameters
        "learning_rate":         args.learning_rate,
        "max_steps":             args.max_steps,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        # Architecture / freezing
        "use_attention_freeze":  args.use_attention_freeze,
        "fix_layers":            args.fix_layers,
        "freeze_layer_index":    args.freeze_layer_index,
        "lora":                  args.lora,
    })
    write_metrics_to_file(full_record, json_path)

    # ── 3. Shared append log (FileLock, Roberta-A style) ─────────────────
    with FileLock(args.log_file + ".lock"):
        with open(args.log_file, "a") as f:
            f.write(str(full_record) + "\n")


def main():
    args = parse_args()

    set_seed(args.seed)
    task = get_task(args.task_name)

    # Tasks expose a separate "test" split only when they load from generated data.
    # Original-style loaders only expose train/valid → fall back to the legacy
    # eval-on-valid + num_dev-bundled-into-train behavior.
    has_gen_data = "test" in task.samples

    # When using generated data, dev is drawn separately from "valid", so do not
    # bundle num_dev into the train sample count.
    train_sets = task.sample_train_sets(
        num_train=args.num_train,
        num_dev=None if has_gen_data else args.num_dev,
        num_eval=args.num_eval,
        num_train_sets=args.num_train_sets,
        seed=args.train_set_seed,
    )

    # Initialize trainer and load model
    framework = Framework(args, task)

    if args.train_set_seed is not None or args.num_train_sets is not None:
        # Eval samples share one (or multiple) training set(s)
        for train_set_id, train_samples in enumerate(train_sets):
            train_set_seed = train_set_id if args.train_set_seed is None else args.train_set_seed

            # Sample eval (test) samples: prefer "test" split when available
            if args.num_eval is not None:
                eval_split = "test" if has_gen_data else "valid"
                eval_samples = task.sample_subset(data_split=eval_split, seed=train_set_seed, num=args.num_eval)
            else:
                eval_samples = task.samples.get("test", task.samples["valid"])

            if args.trainer != "none":
                if args.num_dev is not None:
                    if has_gen_data:
                        # Dev from original source (valid split)
                        dev_samples = task.sample_subset(data_split="valid", seed=train_set_seed, num=args.num_dev)
                    else:
                        # Legacy: dev from tail of train samples
                        dev_samples = train_samples[-args.num_dev:]
                        train_samples = train_samples[:-args.num_dev]
                else:
                    dev_samples = None

                # Training
                framework.train(train_samples, dev_samples if dev_samples is not None else eval_samples)

                # In histogram-only mode framework.train() already wrote the .npy
                # and returned without training — skip evaluation and result file.
                if getattr(args, "moe_expert_hist_mode", False):
                    continue

                if not args.no_eval:
                    metrics = framework.evaluate([], eval_samples) # No in-context learning if there is training
                    metrics["test_loss"] = framework.compute_loss_on_samples(eval_samples)
                    if dev_samples is not None:
                        dev_metrics = framework.evaluate([], dev_samples)
                        for m in dev_metrics:
                            metrics["dev_" + m] = dev_metrics[m]
                        metrics["dev_loss"] = framework.compute_loss_on_samples(dev_samples)
            else:
                assert args.num_dev is None
                # Zero-shot / in-context learning
                metrics = framework.evaluate(train_samples, eval_samples)

            if not args.no_eval:
                logger.info("===== Train set %d =====" % train_set_seed)
                logger.info(metrics)
                if args.local_rank <= 0:
                    _save_results(args, metrics, train_set_seed, tag=f"-trainset{train_set_id}")

    else:
        # For each eval sample, there is a training set. no training is allowed
        # This is for in-context learning (ICL)
        assert args.trainer == "none"
        if args.num_eval is not None:
            eval_split = "test" if has_gen_data else "valid"
            eval_samples = task.sample_subset(data_split=eval_split, seed=0, num=args.num_eval)
        else:
            eval_samples = task.samples.get("test", task.samples["valid"])

        metrics = framework.evaluate(train_sets, eval_samples, one_train_set_per_eval_sample=True)
        logger.info(metrics)
        if args.local_rank <= 0:
            _save_results(args, metrics, train_set_seed=None, tag="-onetrainpereval")

if __name__ == "__main__": 
    main()
    