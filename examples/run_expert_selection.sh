#!/bin/bash
# Produce the DP expert-selection sidecar consumed by MOE_EXPERT_SELECT_META
# (see examples/run_expert_lora_sweep.sh scenarios 4-5, or dpaggzo.sh
# directly). Two steps, run once per (model, task, epsilon) -- no training
# happens in either step:
#   1. One inference pass over the train set -> raw per-record expert
#      activation histogram (.npy + .meta.json).
#   2. DP-noise that histogram (Laplace or Gaussian) -> the ranked sidecar
#      (<out>.meta.json) that MOE_EXPERT_SELECT_META points at.
#
# Usage:
#   bash examples/run_expert_selection.sh
#   MODEL=Qwen/Qwen1.5-MoE-A2.7B-Chat DP_HIST_EPSILON=4.0 \
#     bash examples/run_expert_selection.sh

# family               model_id                                   num_experts  top_k  shared
# Mixtral-8x7B         mistralai/Mixtral-8x7B-Instruct-v0.1                 8      2       -
# Phi-3.5-MoE          microsoft/Phi-3.5-MoE-instruct                      16      2       -
# Qwen3-30B-A3B        Qwen/Qwen3-30B-A3B                                 128      8       -
# Qwen1.5-MoE-A2.7B    Qwen/Qwen1.5-MoE-A2.7B-Chat                         60      4       -
# DeepSeek-MoE-16B     deepseek-ai/deepseek-moe-16b-chat                   64      6       2
# gpt-oss-20b          openai/gpt-oss-20b                                  32      4       -
# OLMoE-1B-7B          allenai/OLMoE-1B-7B-0125                            64      8       -


# ------------------------------------------------------------------ #
#  GPU selection                                                       #
# ------------------------------------------------------------------ #
# Which physical GPU(s) to run the histogram-collection pass on, e.g.
#   CUDA_VISIBLE_DEVICES=1 bash examples/run_expert_selection.sh
# Multi-GPU also needs NUM_GPU (forwarded to dpaggzo.sh), e.g.
#   CUDA_VISIBLE_DEVICES=0,1 NUM_GPU=2 bash examples/run_expert_selection.sh
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
export CUDA_VISIBLE_DEVICES
NUM_GPU=${NUM_GPU:-1}

# ------------------------------------------------------------------ #
#  Model / task
# ------------------------------------------------------------------ #
MODEL=${MODEL:-Qwen/Qwen1.5-MoE-A2.7B-Chat}
TASK=${TASK:-SST2}
MODEL_NAME=(${MODEL//\// })
MODEL_NAME="${MODEL_NAME[-1]}"

# ------------------------------------------------------------------ #
#  Expert counts for the families this repo supports                  #
# ------------------------------------------------------------------ #
# Knowing num_experts (per layer) up front matters for picking
# MOE_EXPERT_SELECT_RATIO: the trainer keeps k_l = max(1, ceil(ratio * E_l))
# trainable per layer, so the same ratio means a very different absolute
# expert count on OLMoE (64) vs Qwen1.5-MoE (60) vs Qwen3-30B-A3B (128).
# Queried live via AutoConfig (not hardcoded) so this can never go stale;
# each lookup only fetches a small config.json and is independent of the
# others, so one gated/offline model can't block the rest. Skip entirely
# with PRINT_EXPERT_COUNTS=False (e.g. no network access to the Hub).
PRINT_EXPERT_COUNTS=${PRINT_EXPERT_COUNTS:-True}
if [[ "$PRINT_EXPERT_COUNTS" == "True" ]]; then
    echo "=== Expert counts (live AutoConfig lookup) ==="
    python3 - <<'PYEOF'
from transformers import AutoConfig

MODELS = [
    ("Mixtral-8x7B",   "mistralai/Mixtral-8x7B-Instruct-v0.1", False),
    ("Phi-3.5-MoE",    "microsoft/Phi-3.5-MoE-instruct",       True),
    ("Qwen3-30B-A3B",  "Qwen/Qwen3-30B-A3B",                    False),
    ("Qwen1.5-MoE-A2.7B", "Qwen/Qwen1.5-MoE-A2.7B-Chat",        True),
    ("DeepSeek-MoE-16B", "deepseek-ai/deepseek-moe-16b-chat",   True),
    ("gpt-oss-20b",    "openai/gpt-oss-20b",                    True),
    ("OLMoE-1B-7B",    "allenai/OLMoE-1B-7B-0125",              False),
]

print(f"{'family':<20} {'model_id':<42} {'num_experts':>11} {'top_k':>6} {'shared':>7}")
for name, model_id, trust in MODELS:
    try:
        cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=trust)
    except Exception as e:
        print(f"{name:<20} {model_id:<42} {'unavailable (' + type(e).__name__ + ')':>11}")
        continue
    num_experts = (
        getattr(cfg, "num_local_experts", None)
        or getattr(cfg, "num_experts", None)
        or getattr(cfg, "n_routed_experts", None)
        or "?"
    )
    top_k = (
        getattr(cfg, "num_experts_per_tok", None)
        or getattr(cfg, "num_experts_per_token", None)
        or "?"
    )
    shared = getattr(cfg, "n_shared_experts", None)
    shared = shared if shared is not None else "-"
    print(f"{name:<20} {model_id:<42} {num_experts!s:>11} {top_k!s:>6} {shared!s:>7}")
PYEOF
    echo
fi

# ------------------------------------------------------------------ #
#  Step 1: histogram collection                                        #
# ------------------------------------------------------------------ #
# Record-level (not token-level diagnostic counting) is what the DP
# selection query needs -- each record contributes a per-layer vector that
# sums to 1, regardless of its length.
MOE_EXPERT_HIST_TOKEN_K=${MOE_EXPERT_HIST_TOKEN_K:--1}       # -1 = checkpoint default top-k
# Round-robin each record to exactly ONE MoE layer -> parallel composition,
# smaller per-layer sensitivity than pooling all records into every layer.
MOE_EXPERT_HIST_PARTITION_PER_LAYER=${MOE_EXPERT_HIST_PARTITION_PER_LAYER:-True}
MOE_EXPERT_HIST_PARTITION_SEED=${MOE_EXPERT_HIST_PARTITION_SEED:-42}

# Resolve the actual per-token expert count (m_l, same number the DP-noising
# step later prints as m_per_layer) so it can go straight into the output
# filename -- otherwise a -1 (checkpoint default) run and an explicit
# MOE_EXPERT_HIST_TOKEN_K=4 run would produce identically-named files with
# very different sensitivity math behind them.
if [[ "$MOE_EXPERT_HIST_TOKEN_K" == "-1" ]]; then
    TOKEN_K_FOR_NAME=$(python3 -c "
from transformers import AutoConfig
try:
    cfg = AutoConfig.from_pretrained('${MODEL}', trust_remote_code=True)
    k = getattr(cfg, 'num_experts_per_tok', None) or getattr(cfg, 'num_experts_per_token', None)
    print(int(k))
except Exception:
    print('')
" 2>/dev/null)
    [[ -z "$TOKEN_K_FOR_NAME" ]] && TOKEN_K_FOR_NAME="default"
else
    TOKEN_K_FOR_NAME=${MOE_EXPERT_HIST_TOKEN_K}
fi

LOG_DIR="logs/${TASK}"
mkdir -p "${LOG_DIR}"
HIST_NPY=${HIST_NPY:-"${LOG_DIR}/expert_hist_${MODEL_NAME}_token${TOKEN_K_FOR_NAME}.npy"}

# ------------------------------------------------------------------ #
#  Step 2: DP noising                                                  #
# ------------------------------------------------------------------ #
DP_HIST_EPSILON=${DP_HIST_EPSILON:-1.0}
DP_HIST_MECHANISM=${DP_HIST_MECHANISM:-gaussian}   # laplace | gaussian
DP_HIST_DELTA=${DP_HIST_DELTA:-1e-5}               # gaussian only
DP_HIST_SEED=${DP_HIST_SEED:-42}

echo "=== Step 1/2: collecting expert-activation histogram ==="
echo "GPU:    CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES (NUM_GPU=$NUM_GPU)"
echo "Model:  $MODEL"
echo "Task:   $TASK"
echo "Output: $HIST_NPY"
echo

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} \
NUM_GPU=${NUM_GPU} \
MODEL=${MODEL} \
TASK=${TASK} \
MOE_EXPERT_HIST_MODE=True \
MOE_EXPERT_HIST_OUTPUT=${HIST_NPY} \
MOE_EXPERT_HIST_RECORD_LEVEL=True \
MOE_EXPERT_HIST_TOKEN_K=${MOE_EXPERT_HIST_TOKEN_K} \
MOE_EXPERT_HIST_PARTITION_PER_LAYER=${MOE_EXPERT_HIST_PARTITION_PER_LAYER} \
MOE_EXPERT_HIST_PARTITION_SEED=${MOE_EXPERT_HIST_PARTITION_SEED} \
bash examples/dpaggzo.sh || exit 1

echo
echo "=== Step 2/2: DP-noising the histogram (eps=${DP_HIST_EPSILON}, mechanism=${DP_HIST_MECHANISM}) ==="

python examples/inspect_expert_hist.py "${HIST_NPY}" \
    --dp_epsilon "${DP_HIST_EPSILON}" \
    --dp_mechanism "${DP_HIST_MECHANISM}" \
    --dp_delta "${DP_HIST_DELTA}" \
    --dp_seed "${DP_HIST_SEED}" || exit 1

# Matches examples/inspect_expert_hist.py's own default naming:
#   out_path  = <HIST_NPY stem>.dp_{mechanism}_eps{epsilon}.npy
#   meta_path = <out_path stem>.meta.json
DP_NPY="${HIST_NPY%.npy}.dp_${DP_HIST_MECHANISM}_eps${DP_HIST_EPSILON}.npy"
META="${DP_NPY%.npy}.meta.json"

echo
echo ">>> Done. Expert-selection sidecar: ${META}"
echo
echo "Feed this into MOE_EXPERT_SELECT_META for the actual LoRA + expert-selection"
echo "training run (step 3), e.g.:"
echo
echo "  MODEL=${MODEL} \\"
echo "  MOE_EXPERT_SELECT_META=${META} \\"
echo "  SCENARIO=expert_lora+soft_select \\"
echo "  bash examples/run_expert_lora_sweep.sh"
echo
echo "(or SCENARIO=expert_lora+hard_select+drop for the hard-routing + weight-drop variant,"
echo " or drop SCENARIO entirely to run every scenario in the sweep.)"
