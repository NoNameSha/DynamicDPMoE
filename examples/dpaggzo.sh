#!/bin/bash
# DPAdamW training script for OPT models.
# Usage example (single GPU):
#   CUDA_VISIBLE_DEVICES=0 MODEL=facebook/opt-350M TASK=SST2 MODE=ft \
#     LR=1e-4 DPFO_THRESHOLD=1 DP_SAMPLE_RATE=0.064 DPFO_PRIVACY_EPS=6 \
#     STEP=1000 SEED=42 bash examples/dpaggzo.sh
#
# Usage example (multi-GPU):
#   CUDA_VISIBLE_DEVICES=0,1 NUM_GPU=2 MODEL=facebook/opt-6.7b TASK=SST2 MODE=lora \
#     LR=1e-4 DPFO_THRESHOLD=1 DP_SAMPLE_RATE=0.064 DPFO_PRIVACY_EPS=6 \
#     STEP=1000 SEED=42 bash examples/dpaggzo.sh

# ------------------------------------------------------------------ #
#  GPU count                                                           #
# ------------------------------------------------------------------ #
NUM_GPU=${NUM_GPU:-1}

# ------------------------------------------------------------------ #
#  Model / task                                                        #
# ------------------------------------------------------------------ #
MODEL=${MODEL:-facebook/opt-350M}
MODEL_NAME=(${MODEL//\// })
MODEL_NAME="${MODEL_NAME[-1]}"

TASK=${TASK:-SST2}

# Optional override of where each task loads from. Empty = use the per-task
# defaults under <repo>/data/. Point at e.g. data/generated_data for CSV tasks,
# or data/original/<task> for original-format tasks. User picks per run.
DATA_DIR=${DATA_DIR:-""}

# ------------------------------------------------------------------ #
#  Training hyper-parameters                                           #
# ------------------------------------------------------------------ #
LR=${LR:-1e-4}
EPS=${EPS:-1e-3}          # first_order_eps (only used for FO pre-training)
SEED=${SEED:-42}
TRAIN=${TRAIN:-2000}
DEV=${DEV:-500}
EVAL=${EVAL:-1000}
STEP=${STEP:-1000}
EVAL_STEP=${EVAL_STEP:-100}
WD=${WD:-0}
MAX_LENGTH=${MAX_LENGTH:-512}

# ------------------------------------------------------------------ #
#  DP parameters                                                       #
# ------------------------------------------------------------------ #
DPFO_PRIVACY_EPS=${DPFO_PRIVACY_EPS:-6.0}
DPFO_PRIVACY_DELTA=${DPFO_PRIVACY_DELTA:-1e-5}
DPFO_THRESHOLD=${DPFO_THRESHOLD:-1.0}
ESTIMATE_CLIP=${ESTIMATE_CLIP:-False}
DP_SAMPLE_RATE=${DP_SAMPLE_RATE:-0.064}

# ------------------------------------------------------------------ #
#  Memory optimisation                                                 #
# ------------------------------------------------------------------ #
# CUDA caching-allocator: avoid fragmentation OOMs by letting the allocator
# grow segments on demand instead of keeping fixed-size cached blocks. Cheap,
# always-safe on Linux+CUDA. Recovers the "reserved-but-unallocated" GiB that
# torch warns about in OOM messages.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# Keep trainable params in their loaded dtype (bf16) instead of upcasting to
# fp32. Critical for full-FT on large MoE checkpoints — halves weight+grad mem.
DP_TRAINABLE_FP32=${DP_TRAINABLE_FP32:-False}
# Activation checkpointing. Recomputes activations during backward to save mem.
GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING:-True}
# Periodic gc + empty_cache() interval (in optimizer steps) to defragment the
# CUDA caching allocator. MoE variable-shape activations otherwise leak ~GB
# into "reserved but unallocated" segments over a few hundred steps.
MEM_CLEAN_EVERY=${MEM_CLEAN_EVERY:-10}
# DP logical batch size (all per-sample grads clipped+summed before one
# noise-add + optimizer step). Was hardcoded to 64; now configurable.
DP_BATCH_SIZE=${DP_BATCH_SIZE:-64}
# Optional gradient accumulation: split each DP_BATCH_SIZE logical batch into
# physical micro-batches of this size (e.g. 16) to cut peak activation memory.
# Effective batch size / privacy accounting are unchanged -- only one noised
# optimizer step happens per DP_BATCH_SIZE samples either way. 0 = disabled
# (one forward/backward over the full DP_BATCH_SIZE, previous behavior).
DP_MICRO_BATCH_SIZE=${DP_MICRO_BATCH_SIZE:-0}

# ------------------------------------------------------------------ #
#  Optimizer / directions                                              #
# ------------------------------------------------------------------ #
N=${N:-64}                        # number of random directions (logged; n>1 only used for FO pretrain)
OPTIMIZER=${OPTIMIZER:-adam}

# ------------------------------------------------------------------ #
#  Layer freezing (space-separated indices; empty = train all)         #
# ------------------------------------------------------------------ #
FREEZE_LAYER_INDEX=${FREEZE_LAYER_INDEX:-""}   # e.g. "0 1 2 ... 11"
USE_SINGLE_LAYER_FREEZE=${USE_SINGLE_LAYER_FREEZE:-False}
USE_ATTENTION_FREEZE=${USE_ATTENTION_FREEZE:-False}
FIX_LAYERS=${FIX_LAYERS:-0}

# Build --freeze_layer_index flag array (only when explicitly set)
if [[ -n "$FREEZE_LAYER_INDEX" ]]; then
    read -ra _FLI_VALS <<< "$FREEZE_LAYER_INDEX"
    FREEZE_FLAG=("--freeze_layer_index" "${_FLI_VALS[@]}")
else
    FREEZE_FLAG=()
fi

# ------------------------------------------------------------------ #
#  Reproducibility seeds                                               #
# ------------------------------------------------------------------ #
RANDOM_DIRECTION_SEED=${RANDOM_DIRECTION_SEED:--1}
SAMPLER_SEED=${SAMPLER_SEED:--1}

# ------------------------------------------------------------------ #
#  SAT variant                                                         #
# ------------------------------------------------------------------ #
FO_SAT=${FO_SAT:-False}
SAT_RHO=${SAT_RHO:-2.0}

# ------------------------------------------------------------------ #
#  MoE-specific knobs                                                  #
#   Supported families (auto-detected from MODEL):                     #
#     mistralai/Mixtral-8x7B*, microsoft/Phi-3.5-MoE*,                 #
#     Qwen/Qwen3-30B-A3B (and other Qwen3*MoE), Qwen/Qwen1.5-MoE*,    #
#     deepseek-ai/deepseek-moe-16b*, openai/gpt-oss-20b,              #
#     allenai/OLMoE-1B-7B-0125 (16 layers x 64 experts, top-k=8,      #
#       no shared expert, no trust_remote_code needed)                #
# ------------------------------------------------------------------ #
TRAIN_ONLY_EXPERTS=${TRAIN_ONLY_EXPERTS:-False}
FREEZE_EXPERTS=${FREEZE_EXPERTS:-False}
FREEZE_ROUTER=${FREEZE_ROUTER:-False}
FREEZE_SHARED_EXPERT=${FREEZE_SHARED_EXPERT:-False}
TRUST_REMOTE_CODE=${TRUST_REMOTE_CODE:-False}

# MoE routing overrides. Leave unset (or set to a negative number) to keep the
# checkpoint default. Known defaults: Mixtral top-k=2, Phi-3.5-MoE top-k=2,
# Qwen1.5-MoE-A2.7B top-k=4, Qwen3-30B-A3B top-k=8, DeepSeek-MoE-16B top-k=6
# (n_shared_experts=2), gpt-oss top-k=4, OLMoE-1B-7B top-k=8.
# MOE_NUM_SHARED_EXPERTS has no effect on OLMoE (no shared expert).
MOE_TOP_K=${MOE_TOP_K:--1}
MOE_NUM_SHARED_EXPERTS=${MOE_NUM_SHARED_EXPERTS:--1}

# MoE router load-balancing aux loss. Default OFF.
# Only has an effect when the router is trainable (MODE=ft, no --freeze_router)
# AND not on the DP per-sample path. Supported families: mixtral, qwen2_moe
# (Qwen1.5-MoE shares this type), qwen3_moe, phimoe, olmoe. DeepSeek-MoE /
# gpt-oss use custom modeling code → wrapper logs a warning and skips.
# MOE_AUX_LOSS_COEF=-1 → use config.router_aux_loss_coef (usually 0.001 ~ 0.01).
MOE_AUX_LOSS=${MOE_AUX_LOSS:-False}
MOE_AUX_LOSS_COEF=${MOE_AUX_LOSS_COEF:--1.0}

# Print per-layer top-k expert pick counts every N steps. 0 = off.
MOE_PRINT_EXPERT_STEPS=${MOE_PRINT_EXPERT_STEPS:-100}

# Expert activation histogram mode. When True, runs ONE inference pass over the
# (private) train set, saves the per-layer expert activation matrix as .npy,
# and exits.
#   MOE_EXPERT_HIST_RECORD_LEVEL=True → the DP selection query: each record
#     contributes h[i,l,e] = (1/T_i) sum_t 1[e in TopM]/m_l  (T_i = non-padding
#     tokens), so every layer row sums to 1 regardless of length; the file holds
#     the average h_bar over records (float64). L2 sensitivity (replace-one) is
#     sqrt(2*sum_l 1/m_l)/N, written to the sidecar as l2_sensitivity.
#     Forces batch_size=1.
#   MOE_EXPERT_HIST_TOKEN_K (-1 = router default) overrides the per-token top-k
#     (m_l). MOE_EXPERT_HIST_RECORD_R is DEPRECATED and ignored.
MOE_EXPERT_HIST_MODE=${MOE_EXPERT_HIST_MODE:-False}
MOE_EXPERT_HIST_OUTPUT=${MOE_EXPERT_HIST_OUTPUT:-""}
MOE_EXPERT_HIST_RECORD_LEVEL=${MOE_EXPERT_HIST_RECORD_LEVEL:-False}
MOE_EXPERT_HIST_TOKEN_K=${MOE_EXPERT_HIST_TOKEN_K:--1}
MOE_EXPERT_HIST_RECORD_R=${MOE_EXPERT_HIST_RECORD_R:-1}   # deprecated, ignored
# Record-level only: round-robin each shuffled record to exactly ONE MoE layer.
# Layer ℓ then averages over ~N/L records and parallel composition gives the
# per-row sensitivity sqrt(2/m_l)/N_l instead of the concatenated bound.
# PARTITION_SEED=-1 → use SEED.
MOE_EXPERT_HIST_PARTITION_PER_LAYER=${MOE_EXPERT_HIST_PARTITION_PER_LAYER:-False}
MOE_EXPERT_HIST_PARTITION_SEED=${MOE_EXPERT_HIST_PARTITION_SEED:--1}

# Selective expert training. When MOE_EXPERT_SELECT_META is set AND
# MOE_EXPERT_SELECT_RATIO = p > 0, the trainer keeps S_l = TopK(h_tilde_l)
# trainable with k_l = max(1, ceil(p * E_l)) — ranked by dp_expert_ids in the
# DP meta.json, independently per layer. Everything else is frozen.
# Example: p=0.1 with 60 experts/layer → 6 trainable.
MOE_EXPERT_SELECT_META=${MOE_EXPERT_SELECT_META:-""}
MOE_EXPERT_SELECT_RATIO=${MOE_EXPERT_SELECT_RATIO:-0.0}
# Hard-routing: when True the router can ONLY send tokens to the selected
# experts (-inf mask on the rest, top_k capped to len(selected) if smaller).
# When False (default, and what the method specifies) the router stays
# unrestricted at train and inference time; experts outside S_l stay active
# but frozen (soft freeze).
MOE_EXPERT_SELECT_HARD_ROUTE=${MOE_EXPERT_SELECT_HARD_ROUTE:-False}
# Random baseline: when True, pick ceil(ratio*num_experts) experts per layer
# uniformly at random (seeded by MOE_EXPERT_SELECT_RANDOM_SEED; -1 = SEED),
# overriding the meta-driven DP top-r selection.
MOE_EXPERT_SELECT_RANDOM=${MOE_EXPERT_SELECT_RANDOM:-False}
MOE_EXPERT_SELECT_RANDOM_SEED=${MOE_EXPERT_SELECT_RANDOM_SEED:--1}
# Drop non-selected experts from GPU after hard-routing is installed.
# Requires MOE_EXPERT_SELECT_HARD_ROUTE=True. Irreversible within the run.
MOE_EXPERT_SELECT_DROP_FROZEN=${MOE_EXPERT_SELECT_DROP_FROZEN:-False}

# Auto-enable trust_remote_code for MoE checkpoints shipping custom modeling code
case "$MODEL" in
    *deepseek*moe*|*Phi-3.5-MoE*|*phi-3.5-moe*|*Qwen1.5-MoE*|*qwen1.5-moe*|*gpt-oss*|*gpt_oss*)
        TRUST_REMOTE_CODE=True
        ;;
esac

# ------------------------------------------------------------------ #
#  FO pre-training on public data (non-DP warmup; 0 = disabled)       #
# ------------------------------------------------------------------ #
FO_PRETRAIN_STEPS=${FO_PRETRAIN_STEPS:-0}

# ------------------------------------------------------------------ #
#  Result log file                                                     #
# ------------------------------------------------------------------ #
RESULT_LOG_FILE=${RESULT_LOG_FILE:-"log"}

# ------------------------------------------------------------------ #
#  Model mode (ft / prefix / lora)                                     #
# ------------------------------------------------------------------ #
MODE=${MODE:-lora}
LORA_R=${LORA_R:-8}
LORA_ALPHA=${LORA_ALPHA:-16}
# Expert LoRA (MODE=lora only, opt-in). False (default) = regular LoRA,
# attention only. True = also inject LoRA into every routed expert's FFN
# (w1/w2/w3 or gate_proj/up_proj/down_proj, depending on family). Not
# supported for gpt-oss (fused expert tensor, no per-expert nn.Linear).
LORA_EXPERTS=${LORA_EXPERTS:-False}
# Also LoRA the shared expert (qwen*_moe / deepseek only). Only consulted
# when LORA_EXPERTS=True.
LORA_SHARED_EXPERT=${LORA_SHARED_EXPERT:-False}
EXTRA_ARGS=""
if [ "$MODE" == "prefix" ]; then
    EXTRA_ARGS="--prefix_tuning --num_prefix 5 --no_reparam --prefix_init_by_real_act"
elif [ "$MODE" == "lora" ]; then
    EXTRA_ARGS="--lora --lora_r ${LORA_R} --lora_alpha ${LORA_ALPHA} --lora_experts ${LORA_EXPERTS} --lora_shared_expert ${LORA_SHARED_EXPERT}"
fi

# ------------------------------------------------------------------ #
#  Task-specific overrides                                             #
# ------------------------------------------------------------------ #
TASK_ARGS=""
case $TASK in
    CB)
        DEV=100
        ;;
    Copa)
        DEV=100
        TASK_ARGS="--train_as_classification False"
        ;;
    ReCoRD|DROP|SQuAD)
        TASK_ARGS="--train_as_classification False"
        ;;
esac

TAG=dpadamw-${MODE}-${STEP}-${DP_SAMPLE_RATE}-${LR}-${SEED}-${DPFO_PRIVACY_EPS}-${DPFO_THRESHOLD}

echo "=== DPAdamW Training ==="
echo "Model:         $MODEL"
echo "Task:          $TASK"
echo "Tag:           $TAG"
echo "LR:            $LR"
echo "Seed:          $SEED"
echo "Steps:         $STEP / eval $EVAL_STEP"
echo "DP epsilon:    $DPFO_PRIVACY_EPS"
echo "DP clip:       $DPFO_THRESHOLD"
echo "Sample rate:   $DP_SAMPLE_RATE"
echo "Batch size:    $DP_BATCH_SIZE (micro-batch: ${DP_MICRO_BATCH_SIZE:-off})"
echo "N directions:  $N"
echo "FO_SAT:        $FO_SAT"
echo "Freeze idx:    ${FREEZE_LAYER_INDEX:-none}"
echo "Rand seed:     $RANDOM_DIRECTION_SEED"
echo "========================"

ALL_ARGS=(
    --model_name $MODEL
    --task_name $TASK
    --output_dir result/$TASK-${MODEL_NAME}-$TAG
    --tag $TAG
    --train_set_seed $SEED
    --num_train $TRAIN
    --num_dev $DEV
    --num_eval $EVAL
    --logging_steps 10
    --max_steps $STEP
    --max_length $MAX_LENGTH
    --trainer fo
    --load_bfloat16
    --learning_rate $LR
    --fo_eps $EPS
    --lr_scheduler_type "constant"
    --load_best_model_at_end
    --eval_strategy steps
    --save_strategy steps
    --save_total_limit 1
    --eval_steps $EVAL_STEP
    --save_steps $EVAL_STEP
    --train_as_classification
    --dpfo
    --first_order_optim
    --optimizer $OPTIMIZER
    --dpfo_clip_threshold $DPFO_THRESHOLD
    --estimate_clip $ESTIMATE_CLIP
    --dp_epsilon $DPFO_PRIVACY_EPS
    --dp_delta $DPFO_PRIVACY_DELTA
    --dp_sample_rate $DP_SAMPLE_RATE
    --dp_batch_size $DP_BATCH_SIZE
    --dp_micro_batch_size $DP_MICRO_BATCH_SIZE
    --dp_trainable_fp32 $DP_TRAINABLE_FP32
    --gradient_checkpointing $GRADIENT_CHECKPOINTING
    --n $N
    --random_direction_seed $RANDOM_DIRECTION_SEED
    --sampler_seed $SAMPLER_SEED
    --fo_sat $FO_SAT
    --sat_rho $SAT_RHO
    --fo_pretrain_steps $FO_PRETRAIN_STEPS
    --use_single_layer_freeze $USE_SINGLE_LAYER_FREEZE
    --use_attention_freeze $USE_ATTENTION_FREEZE
    --fix_layers $FIX_LAYERS
    --train_only_experts $TRAIN_ONLY_EXPERTS
    --freeze_experts $FREEZE_EXPERTS
    --freeze_router $FREEZE_ROUTER
    --freeze_shared_expert $FREEZE_SHARED_EXPERT
    --moe_top_k $MOE_TOP_K
    --moe_num_shared_experts $MOE_NUM_SHARED_EXPERTS
    --moe_aux_loss $MOE_AUX_LOSS
    --moe_aux_loss_coef $MOE_AUX_LOSS_COEF
    --moe_print_expert_steps $MOE_PRINT_EXPERT_STEPS
    --moe_expert_hist_mode $MOE_EXPERT_HIST_MODE
    --moe_expert_hist_record_level $MOE_EXPERT_HIST_RECORD_LEVEL
    --moe_expert_hist_token_k $MOE_EXPERT_HIST_TOKEN_K
    --moe_expert_hist_record_r $MOE_EXPERT_HIST_RECORD_R
    --moe_expert_hist_partition_per_layer $MOE_EXPERT_HIST_PARTITION_PER_LAYER
    --moe_expert_hist_partition_seed $MOE_EXPERT_HIST_PARTITION_SEED
    --moe_expert_select_ratio $MOE_EXPERT_SELECT_RATIO
    --moe_expert_select_hard_route $MOE_EXPERT_SELECT_HARD_ROUTE
    --moe_expert_select_random $MOE_EXPERT_SELECT_RANDOM
    --moe_expert_select_random_seed $MOE_EXPERT_SELECT_RANDOM_SEED
    --moe_expert_select_drop_frozen $MOE_EXPERT_SELECT_DROP_FROZEN
    --mem_clean_every $MEM_CLEAN_EVERY
    --trust_remote_code $TRUST_REMOTE_CODE
    --log_file "$RESULT_LOG_FILE"
    "${FREEZE_FLAG[@]}"
)
[[ -n "$EXTRA_ARGS" ]] && ALL_ARGS+=( $EXTRA_ARGS )
[[ -n "$TASK_ARGS"  ]] && ALL_ARGS+=( $TASK_ARGS  )
[[ -n "$DATA_DIR"   ]] && ALL_ARGS+=( --data_dir "$DATA_DIR" )
[[ -n "$MOE_EXPERT_HIST_OUTPUT" ]] && ALL_ARGS+=( --moe_expert_hist_output "$MOE_EXPERT_HIST_OUTPUT" )
[[ -n "$MOE_EXPERT_SELECT_META" ]] && ALL_ARGS+=( --moe_expert_select_meta "$MOE_EXPERT_SELECT_META" )
[[ $# -gt 0          ]] && ALL_ARGS+=( "$@"        )

if [[ "$NUM_GPU" -gt 1 ]]; then
    PORT_ID=$((RANDOM + 10000))
    export OMP_NUM_THREADS=8
    echo "Launching distributed training with torchrun on $NUM_GPU GPUs, port=$PORT_ID"
    torchrun \
        --nproc-per-node="$NUM_GPU" \
        --master-port="$PORT_ID" \
        -- \
        run_dpaggzo.py "${ALL_ARGS[@]}"
else
    echo "Launching single-GPU training"
    python run_dpaggzo.py "${ALL_ARGS[@]}"
fi

echo "=== Done: $TAG ==="