#!/bin/bash
# Sweep over activate-layer groups AND DP clip thresholds.
# For each activate-layer group the complement becomes FREEZE_LAYER_INDEX.
# Mirrors roberta-A/examples/run_threshold_sweep.sh, adapted for OPT models.

# ------------------------------------------------------------------ #
#  Hardware                                                            #
# ------------------------------------------------------------------ #
GPU_LIST=(4)            # GPUs to round-robin across batches

# ------------------------------------------------------------------ #
#  Sweep lists                                                         #
# ------------------------------------------------------------------ #
THRESH_LIST=(1)         # dpfo_clip_threshold values to sweep

# Activate-layer groups: each entry is a space-separated set of layer indices
# to KEEP ACTIVE (all others are frozen).
# OPT-350M / roberta-large both have 24 layers (0–23).
# Examples:
#   "23"         → train only the last layer
#   "12 13 ... 23" → train upper half
#   "0 1 2 ... 23" → train all layers (no freeze)
ACTIVATE_LIST=(
    "0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23"    # "0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23"
)

# ------------------------------------------------------------------ #
#  Task / common settings                                              #
# ------------------------------------------------------------------ #
TASK=${TASK:-SST2}
SEED=${SEED:-42}
RANDOM_DIRECTION_SEED=${RANDOM_DIRECTION_SEED:-100}
FO_SAT=${FO_SAT:-False}
SAMPLER_SEED=${SAMPLER_SEED:--1}
DPFO_PRIVACY_EPS=${DPFO_PRIVACY_EPS:-1}
DP_SAMPLE_RATE=${DP_SAMPLE_RATE:-0.0032}
# Keep trainable params in their loaded dtype (bf16) instead of upcasting to
# fp32. Critical for full-FT on large MoE checkpoints — halves weight+grad mem.
DP_TRAINABLE_FP32=${DP_TRAINABLE_FP32:-False}
# Activation checkpointing. Recomputes activations during backward to save mem.
GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING:-False}
# Optimizer. "adam" = fp32 AdamW (high mem). "adamw8bit" = bitsandbytes 8-bit
# AdamW state (~14 GB for 14B params vs 56 GB bf16 / 112 GB fp32).
# Requires: pip install bitsandbytes
OPTIMIZER=${OPTIMIZER:-adamw8bit}
# Max sequence length. Default 128 — SST2 sentences are short (<60 tokens
# typically), so 128 covers everything with margin. Halving from 512 to 128
# cuts activation memory ~4x. Bump for longer-text tasks (e.g. SQuAD).
MAX_LENGTH=${MAX_LENGTH:-128}    # 512
# Run gc + cuda.empty_cache() every N optimizer steps to defragment memory.
# MoE forward passes route different experts each step → variable activation
# shapes → fragmentation. Saw ~7 GB stuck after ~100 steps without this.
MEM_CLEAN_EVERY=${MEM_CLEAN_EVERY:-10}
STEP=${STEP:-1000}
LR=${LR:-5e-4}
MODEL=${MODEL:-allenai/OLMoE-1B-7B-0125}

# ------------------------------------------------------------------ #
#  MoE-specific knobs (passed through to dpaggzo.sh)                  #
# ------------------------------------------------------------------ #
TRAIN_ONLY_EXPERTS=${TRAIN_ONLY_EXPERTS:-False}
FREEZE_EXPERTS=${FREEZE_EXPERTS:-False}
FREEZE_ROUTER=${FREEZE_ROUTER:-False}
FREEZE_SHARED_EXPERT=${FREEZE_SHARED_EXPERT:-False}
TRUST_REMOTE_CODE=${TRUST_REMOTE_CODE:-False}
MOE_PRINT_EXPERT_STEPS=${MOE_PRINT_EXPERT_STEPS:-100}

# Original MoE routing knobs. -1 = use checkpoint default.
#   MOE_TOP_K               : per-token active experts (num_experts_per_tok)
#                             Qwen1.5-MoE=4, Mixtral=2, Phi-3.5-MoE=2,
#                             Qwen3-30B-A3B=8, DeepSeek-MoE-16B=6, gpt-oss=4,
#                             OLMoE-1B-7B=8
#   MOE_NUM_SHARED_EXPERTS  : deepseek n_shared_experts (ignored on qwen/mixtral/olmoe)
MOE_TOP_K=${MOE_TOP_K:--1}
MOE_NUM_SHARED_EXPERTS=${MOE_NUM_SHARED_EXPERTS:--1}

# Single-pass expert activation histogram mode (no training; saves .npy).
#   MOE_EXPERT_HIST_RECORD_LEVEL=True → record-normalized counting: each record
#     contributes h[i,l,e] = (1/T_i) sum_t 1[e in TopM]/m_l over its non-padding
#     tokens, so every layer row sums to 1; the .npy holds the average h_bar
#     over records. Forces batch_size=1.
#   MOE_EXPERT_HIST_TOKEN_K (-1 = router default) overrides per-token top-k (m_l).
#   MOE_EXPERT_HIST_RECORD_R is deprecated and ignored.
MOE_EXPERT_HIST_MODE=${MOE_EXPERT_HIST_MODE:-False}
MOE_EXPERT_HIST_OUTPUT=${MOE_EXPERT_HIST_OUTPUT:-"logs/SST2/expert_hist_record_k4_r1_partitioned_OLMoE.npy"}
MOE_EXPERT_HIST_RECORD_LEVEL=${MOE_EXPERT_HIST_RECORD_LEVEL:-True}
MOE_EXPERT_HIST_TOKEN_K=${MOE_EXPERT_HIST_TOKEN_K:-4}
MOE_EXPERT_HIST_RECORD_R=${MOE_EXPERT_HIST_RECORD_R:-1}   # deprecated, ignored
# Record-level only: shuffle and round-robin each record to ONE MoE layer.
# Layer ℓ averages only ~N/L records → parallel composition, per-row
# sensitivity 2/N_l (L1) or sqrt(2/m_l)/N_l (L2). PARTITION_SEED=-1 → use SEED.
MOE_EXPERT_HIST_PARTITION_PER_LAYER=${MOE_EXPERT_HIST_PARTITION_PER_LAYER:-True}
MOE_EXPERT_HIST_PARTITION_SEED=${MOE_EXPERT_HIST_PARTITION_SEED:-1}

# ------------------------------------------------------------------ #
#  Optional: DP-noise the collected histogram before the sweep        #
# ------------------------------------------------------------------ #
# DP_NOISE_HIST=True runs examples/inspect_expert_hist.py on DP_HIST_INPUT and
# overrides MOE_EXPERT_SELECT_META with the meta.json it writes, so the sweep
# selects experts from a freshly noised ranking.
#   DP_HIST_MECHANISM=laplace  → Delta_1 = 2L/N,  b = Delta_1/eps, pure eps-DP
#   DP_HIST_MECHANISM=gaussian → Delta_2 = sqrt(2*sum_l 1/m_l)/N, (eps,delta)-DP
#     (std = sigma_sel * Delta_2, sigma_sel from opacus; DP_HIST_DELTA applies)
# Laplace noise grows as L, Gaussian as sqrt(L/m) — flip the mechanism to A/B
# the two at the same eps.
DP_NOISE_HIST=${DP_NOISE_HIST:-True}
DP_HIST_MECHANISM=${DP_HIST_MECHANISM:-gaussian}    # laplace | gaussian
DP_HIST_EPSILON=${DP_HIST_EPSILON:-1.0}
DP_HIST_DELTA=${DP_HIST_DELTA:-1e-5}               # gaussian only
DP_HIST_SEED=${DP_HIST_SEED:-${SEED}}
DP_HIST_INPUT=${DP_HIST_INPUT:-${MOE_EXPERT_HIST_OUTPUT}}
DP_HIST_OUT=${DP_HIST_OUT:-""}   # default <input>.dp_{mech}_eps{eps}.npy

# Selective expert training. When MOE_EXPERT_SELECT_META is set AND
# MOE_EXPERT_SELECT_RATIO = p > 0, the trainer keeps S_l = TopK(h_tilde_l) with
# k_l = max(1, ceil(p * E_l)) trainable (ranked by dp_expert_ids in the DP
# meta.json) and freezes everything else. p=0.1 with 60 experts → 6 trainable.
MOE_EXPERT_SELECT_META=${MOE_EXPERT_SELECT_META:-"logs/SST2/noisy_eps1_k4_r1.met_OLMoE.json"}
MOE_EXPERT_SELECT_RATIO=${MOE_EXPERT_SELECT_RATIO:-0.4}
# Hard-routing: when True the router can ONLY send tokens to the selected
# experts (-inf mask on the rest, top_k capped to len(selected) if smaller).
# When False the router routes freely and only the selected experts receive
# gradients (soft freeze) — that is what the method specifies.
MOE_EXPERT_SELECT_HARD_ROUTE=${MOE_EXPERT_SELECT_HARD_ROUTE:-True}
# Random baseline: when True, pick ceil(ratio*num_experts) experts per layer
# uniformly at random (seeded by MOE_EXPERT_SELECT_RANDOM_SEED; -1 = SEED),
# overriding the meta-driven DP top-r selection. Use to A/B against the
# meta-ranked selection at the same ratio.
MOE_EXPERT_SELECT_RANDOM=${MOE_EXPERT_SELECT_RANDOM:-True}
MOE_EXPERT_SELECT_RANDOM_SEED=${MOE_EXPERT_SELECT_RANDOM_SEED:--1}
# Drop non-selected experts from GPU (requires hard-routing). Frees the
# weight memory of the experts that are never routed to. Irreversible
# within the run — to change selection, restart.
MOE_EXPERT_SELECT_DROP_FROZEN=${MOE_EXPERT_SELECT_DROP_FROZEN:-True}

# ------------------------------------------------------------------ #
#  LoRA (set MODE=lora to enable; tune rank/alpha as needed)          #
# ------------------------------------------------------------------ #
MODE=${MODE:-lora}            # ft | lora | prefix
LORA_R=${LORA_R:-8}
LORA_ALPHA=${LORA_ALPHA:-16}
# Expert LoRA (MODE=lora only, opt-in). False (default) = regular LoRA,
# attention only. True = also inject LoRA into every routed expert's FFN
# (w1/w2/w3 or gate_proj/up_proj/down_proj, depending on family). Not
# supported for gpt-oss (fused expert tensor, no per-expert nn.Linear).
LORA_EXPERTS=${LORA_EXPERTS:-True}
# Also LoRA the shared expert (qwen*_moe / deepseek only). Only consulted
# when LORA_EXPERTS=True.
LORA_SHARED_EXPERT=${LORA_SHARED_EXPERT:-False}

# ------------------------------------------------------------------ #
#  Layer count: prefer NUM_LAYERS env override, else auto-derive       #
#  from MODEL substring. Matches the seven supported MoE families.     #
# ------------------------------------------------------------------ #
if [[ -n "${NUM_LAYERS}" ]]; then
    _NL=$NUM_LAYERS
else
    case "$MODEL" in
        *Mixtral-8x7B*|*mixtral-8x7b*)           _NL=32 ;;
        *Phi-3.5-MoE*|*phi-3.5-moe*)             _NL=32 ;;
        *Qwen3-30B-A3B*|*qwen3-30b-a3b*)         _NL=48 ;;
        *Qwen1.5-MoE-A2.7B*|*qwen1.5-moe-a2.7b*) _NL=24 ;;
        *deepseek-moe-16b*)                      _NL=28 ;;
        *gpt-oss-20b*|*gpt_oss_20b*)             _NL=24 ;;
        *OLMoE-1B-7B*|*olmoe-1b-7b*)             _NL=16 ;;
        *opt-350M*|*opt-350m*|*roberta-large*)   _NL=24 ;;
        *) _NL=24 ;;   # safe default; override with NUM_LAYERS=...
    esac
fi
ALL_LAYERS=($(seq 0 $((_NL - 1))))

# ------------------------------------------------------------------ #
#  Logging                                                             #
# ------------------------------------------------------------------ #
LOG_DIR="logs/${TASK}/layer_selection_eps1"
mkdir -p "${LOG_DIR}"
RESULT_LOG_FILE="${LOG_DIR}/results.log"

num_gpus=${#GPU_LIST[@]}
num_thr=${#THRESH_LIST[@]}

echo "Task:               $TASK"
echo "Model:              $MODEL (${_NL} layers)"
echo "Using GPUs:         ${GPU_LIST[*]}"
echo "Sweeping threshold: ${THRESH_LIST[*]}"
echo "Activate groups:    ${#ACTIVATE_LIST[@]} group(s)"
echo "Mode:               $MODE (lora_r=$LORA_R lora_alpha=$LORA_ALPHA lora_experts=$LORA_EXPERTS lora_shared_expert=$LORA_SHARED_EXPERT)"
echo "Results ->          $RESULT_LOG_FILE"
echo

# ------------------------------------------------------------------ #
#  Optional DP-noising step (runs once, before the sweep)             #
# ------------------------------------------------------------------ #
if [[ "$DP_NOISE_HIST" == "True" ]]; then
    if [[ "$MOE_EXPERT_HIST_MODE" == "True" ]]; then
        echo "[dp-noise] skipped: MOE_EXPERT_HIST_MODE=True collects the histogram"
        echo "           in this run. Re-run with MOE_EXPERT_HIST_MODE=False"
        echo "           DP_NOISE_HIST=True to noise the .npy it just wrote."
    elif [[ ! -f "$DP_HIST_INPUT" ]]; then
        echo "[dp-noise] ERROR: histogram not found: $DP_HIST_INPUT" >&2
        exit 1
    else
        if [[ -n "$DP_HIST_OUT" ]]; then
            _dp_npy="$DP_HIST_OUT"
        else
            _dp_npy="${DP_HIST_INPUT%.npy}.dp_${DP_HIST_MECHANISM}_eps${DP_HIST_EPSILON}.npy"
        fi
        echo ">>> DP-noising ${DP_HIST_INPUT}"
        echo "    mechanism=${DP_HIST_MECHANISM} eps=${DP_HIST_EPSILON} \
delta=${DP_HIST_DELTA} seed=${DP_HIST_SEED}"
        python examples/inspect_expert_hist.py "$DP_HIST_INPUT" \
            --dp_epsilon "$DP_HIST_EPSILON" \
            --dp_mechanism "$DP_HIST_MECHANISM" \
            --dp_delta "$DP_HIST_DELTA" \
            --dp_seed "$DP_HIST_SEED" \
            --dp_out "$_dp_npy" || exit 1
        MOE_EXPERT_SELECT_META="${_dp_npy%.npy}.meta.json"
        echo ">>> MOE_EXPERT_SELECT_META=${MOE_EXPERT_SELECT_META}"
        echo
    fi
fi

# ------------------------------------------------------------------ #
#  Main sweep                                                          #
# ------------------------------------------------------------------ #
for act_group in "${ACTIVATE_LIST[@]}"; do
    read -ra act_layers <<< "$act_group"

    # Build freeze list = complement of activate list
    FREEZE_LAYERS=()
    for l in "${ALL_LAYERS[@]}"; do
        skip=0
        for a in "${act_layers[@]}"; do
            if [ "$l" -eq "$a" ]; then skip=1; break; fi
        done
        [ $skip -eq 0 ] && FREEZE_LAYERS+=("$l")
    done
    FREEZE_LAYER_INDEX="${FREEZE_LAYERS[*]}"

    echo "====== Activate layers [${act_group}] | Freeze: [${FREEZE_LAYER_INDEX}] ======"

    idx=0
    while [ $idx -lt $num_thr ]; do
        echo "=== New batch ==="

        for g in "${GPU_LIST[@]}"; do
            if [ $idx -ge $num_thr ]; then
                break
            fi

            thr=${THRESH_LIST[$idx]}
            echo ">>> GPU ${g} | threshold=${thr} | activate=[${act_group}]"

            CUDA_VISIBLE_DEVICES=${g} \
            MODEL=${MODEL} \
            TASK=${TASK} \
            NUM_GPU=1 \
            SEED=${SEED} \
            LR=${LR} \
            STEP=${STEP} \
            DPFO_PRIVACY_EPS=${DPFO_PRIVACY_EPS} \
            DP_SAMPLE_RATE=${DP_SAMPLE_RATE} \
            DP_TRAINABLE_FP32=${DP_TRAINABLE_FP32} \
            GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING} \
            OPTIMIZER=${OPTIMIZER} \
            MAX_LENGTH=${MAX_LENGTH} \
            MEM_CLEAN_EVERY=${MEM_CLEAN_EVERY} \
            DPFO_THRESHOLD=${thr} \
            ESTIMATE_CLIP=False \
            RANDOM_DIRECTION_SEED=${RANDOM_DIRECTION_SEED} \
            FO_SAT=${FO_SAT} \
            SAMPLER_SEED=${SAMPLER_SEED} \
            USE_SINGLE_LAYER_FREEZE=False \
            FREEZE_LAYER_INDEX="${FREEZE_LAYER_INDEX}" \
            TRAIN_ONLY_EXPERTS=${TRAIN_ONLY_EXPERTS} \
            FREEZE_EXPERTS=${FREEZE_EXPERTS} \
            FREEZE_ROUTER=${FREEZE_ROUTER} \
            FREEZE_SHARED_EXPERT=${FREEZE_SHARED_EXPERT} \
            TRUST_REMOTE_CODE=${TRUST_REMOTE_CODE} \
            MOE_PRINT_EXPERT_STEPS=${MOE_PRINT_EXPERT_STEPS} \
            MOE_TOP_K=${MOE_TOP_K} \
            MOE_NUM_SHARED_EXPERTS=${MOE_NUM_SHARED_EXPERTS} \
            MOE_EXPERT_HIST_MODE=${MOE_EXPERT_HIST_MODE} \
            MOE_EXPERT_HIST_OUTPUT=${MOE_EXPERT_HIST_OUTPUT} \
            MOE_EXPERT_HIST_RECORD_LEVEL=${MOE_EXPERT_HIST_RECORD_LEVEL} \
            MOE_EXPERT_HIST_TOKEN_K=${MOE_EXPERT_HIST_TOKEN_K} \
            MOE_EXPERT_HIST_RECORD_R=${MOE_EXPERT_HIST_RECORD_R} \
            MOE_EXPERT_HIST_PARTITION_PER_LAYER=${MOE_EXPERT_HIST_PARTITION_PER_LAYER} \
            MOE_EXPERT_HIST_PARTITION_SEED=${MOE_EXPERT_HIST_PARTITION_SEED} \
            MOE_EXPERT_SELECT_META="${MOE_EXPERT_SELECT_META}" \
            MOE_EXPERT_SELECT_RATIO=${MOE_EXPERT_SELECT_RATIO} \
            MOE_EXPERT_SELECT_HARD_ROUTE=${MOE_EXPERT_SELECT_HARD_ROUTE} \
            MOE_EXPERT_SELECT_RANDOM=${MOE_EXPERT_SELECT_RANDOM} \
            MOE_EXPERT_SELECT_RANDOM_SEED=${MOE_EXPERT_SELECT_RANDOM_SEED} \
            MOE_EXPERT_SELECT_DROP_FROZEN=${MOE_EXPERT_SELECT_DROP_FROZEN} \
            MODE=${MODE} \
            LORA_R=${LORA_R} \
            LORA_ALPHA=${LORA_ALPHA} \
            LORA_EXPERTS=${LORA_EXPERTS} \
            LORA_SHARED_EXPERT=${LORA_SHARED_EXPERT} \
            RESULT_LOG_FILE="${RESULT_LOG_FILE}" \
            bash examples/dpaggzo.sh &


            # CUDA_VISIBLE_DEVICES=${g} \
            # TASK=${TASK} \
            # SEED=${SEED} \
            # LR=${LR} \
            # STEP=${STEP} \
            # DPFO_PRIVACY_EPS=${DPFO_PRIVACY_EPS} \
            # DP_SAMPLE_RATE=${DP_SAMPLE_RATE} \
            # DPFO_THRESHOLD=${thr} \
            # ESTIMATE_CLIP=False \
            # RANDOM_DIRECTION_SEED=${RANDOM_DIRECTION_SEED} \
            # FO_SAT=${FO_SAT} \
            # SAMPLER_SEED=${SAMPLER_SEED} \
            # USE_SINGLE_LAYER_FREEZE=True \
            # FREEZE_LAYER_INDEX="${FREEZE_LAYER_INDEX}" \
            # RESULT_LOG_FILE="${RESULT_LOG_FILE}" \
            # bash examples/dpaggzo.sh &

            idx=$((idx + 1))
        done

        wait
        echo "=== Batch finished ==="
        echo
    done

    echo "====== Activate [${act_group}] all thresholds done ======"
    echo
done

echo ">>> All activate groups and thresholds finished."
