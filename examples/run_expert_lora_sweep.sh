#!/bin/bash
# Sweep over Expert-LoRA / Shared-Expert-LoRA / expert-selection (soft vs
# hard) configurations -- a thin, round-robin wrapper around
# examples/dpaggzo.sh, same pattern as examples/run_threshold_sweep.sh but
# without its layer-freeze complement logic (irrelevant here). Covers
# exactly the run shapes discussed for DP MoE LoRA training:
#   1. plain attention-only LoRA                         (baseline)
#   2. + expert LoRA                                      (routed experts)
#   3. + shared-expert LoRA                                (qwen*_moe/deepseek only;
#                                                            a harmless no-op warning
#                                                            on families with no
#                                                            shared expert, e.g. OLMoE)
#   4. + soft expert selection, no shared-expert LoRA (hard_route=False, ratio>0)
#   5. + soft expert selection, WITH shared-expert LoRA (hard_route=False, ratio>0)
#   6. + hard expert selection + drop_frozen (hard_route=True)
#
# Usage:
#   GPU_LIST="0 1" bash examples/run_expert_lora_sweep.sh
#   MODEL=Qwen/Qwen1.5-MoE-A2.7B-Chat MOE_EXPERT_SELECT_META=logs/.../meta.json \
#     bash examples/run_expert_lora_sweep.sh
#
#   # Model too big for one GPU: pool several GPUs for ONE scenario slot via
#   # HF's device_map='auto' model-parallel sharding (NOT torchrun/DDP --
#   # NUM_GPU stays 1 below on purpose, see src/dp_trainer_aggzo.py's
#   # cross-device backprop-alignment fix for why that combo is DP-safe here).
#   # Each space-separated entry in GPU_LIST is one scenario slot; a
#   # comma-joined entry pools those GPUs' memory for that one slot instead
#   # of running one scenario per GPU.
#   GPU_LIST="0,1,2,3" MODEL=mistralai/Mixtral-8x7B-Instruct-v0.1 \
#     bash examples/run_expert_lora_sweep.sh
#
#   # Mixed: one big-model slot pooling GPUs 0-1, plus two independent
#   # single-GPU slots on 2 and 3, all three running in the same batch.
#   GPU_LIST="0,1 2 3" bash examples/run_expert_lora_sweep.sh

# ------------------------------------------------------------------ #
#  Hardware                                                            #
# ------------------------------------------------------------------ #
# Space-separated list of GPU groups, one group per scenario slot. A group
# is either a single id ("0") or a comma-joined set ("0,1,2,3") -- the
# latter is handed to CUDA_VISIBLE_DEVICES as-is, so with NUM_GPU=1 (always,
# below) dpaggzo.sh runs plain `python run_dpaggzo.py` (not torchrun), which
# is what makes Framework.load_model() take its device_map='auto' branch
# and shard the model across every GPU in that group instead of replicating
# it on each one (torchrun/DDP would require the WHOLE model to fit on
# every single GPU in the group -- the opposite of what pooling is for).
GPU_LIST=(${GPU_LIST:-0})

# ------------------------------------------------------------------ #
#  Model / task / common DP + LoRA settings                            #
# ------------------------------------------------------------------ #
MODEL=${MODEL:-allenai/OLMoE-1B-7B-0125}
MODEL_NAME=(${MODEL//\// })
MODEL_NAME="${MODEL_NAME[-1]}"
TASK=${TASK:-SST2}
SEED=${SEED:-42}
STEP=${STEP:-800}
LR=${LR:-1e-4}
DPFO_THRESHOLD=${DPFO_THRESHOLD:-1.0}
DPFO_PRIVACY_EPS=${DPFO_PRIVACY_EPS:-5.0}
DP_SAMPLE_RATE=${DP_SAMPLE_RATE:-0.032}
LORA_R=${LORA_R:-8}
LORA_ALPHA=${LORA_ALPHA:-16}

# Logical DP batch size (privacy accounting / effective batch, unchanged by
# the knob below) and optional gradient accumulation: split each logical
# batch into physical chunks of DP_MICRO_BATCH_SIZE for the forward/backward
# pass (Opacus's BatchMemoryManager accumulates per-sample clipped grads
# across chunks and only adds noise + steps once per logical batch -- same
# effective batch size and privacy accounting, lower peak activation memory;
# see src/dp_trainer_aggzo.py's micro-batching comment). 0 = disabled (one
# forward/backward over the full DP_BATCH_SIZE, previous behavior) -- this is
# the knob to reach for if a scenario OOMs (e.g. expert_lora+shared_lora+soft_select).
#   DP_BATCH_SIZE=64 DP_MICRO_BATCH_SIZE=8 bash examples/run_expert_lora_sweep.sh
DP_BATCH_SIZE=${DP_BATCH_SIZE:-64}
DP_MICRO_BATCH_SIZE=${DP_MICRO_BATCH_SIZE:-16}

# Per-scenario .log files keep only the run header and the final results --
# everything else (per-step training noise, tqdm, periodic [DP]/[MoE] info
# lines) is dropped. The complete, unfiltered output is never discarded,
# just kept in a sibling *.full.log for when you actually need to debug a
# specific run.
LOG_HEAD_LINES=${LOG_HEAD_LINES:-20}   # dpaggzo.sh's own config-echo header
LOG_TAIL_LINES=${LOG_TAIL_LINES:-60}   # eval results + "=== Done" footer

# Scenarios 4-5 need a real DP-noised expert-ranking sidecar (see
# examples/inspect_expert_hist.py --dp_epsilon). Leave empty to skip them
# automatically -- scenarios 1-3 never need it.
MOE_EXPERT_SELECT_META=${MOE_EXPERT_SELECT_META:-""}
SELECT_RATIO=${SELECT_RATIO:-1.0}

# ------------------------------------------------------------------ #
#  Scenarios: name | LORA_EXPERTS | LORA_SHARED_EXPERT | RATIO | HARD_ROUTE | DROP_FROZEN
# ------------------------------------------------------------------ #
SCENARIOS=(
    "attn_lora_only              | False | False | 0.0           | False | False"
    "expert_lora                 | True  | False | 0.0           | False | False"
    "expert_lora+shared_lora     | True  | True  | 0.0           | False | False"
    "expert_lora_only+soft_select         | True  | False | ${SELECT_RATIO} | False | False"
    "expert_lora+shared_lora+soft_select  | True  | True  | ${SELECT_RATIO} | False | False"
    "expert_lora+hard_select+drop         | True  | False | ${SELECT_RATIO} | True  | True"
)

# Only run one scenario: SCENARIO=<name> bash examples/run_expert_lora_sweep.sh
# <name> is the first field above with whitespace trimmed, e.g.
# SCENARIO=expert_lora or SCENARIO=expert_lora+hard_select+drop.
SCENARIO=${SCENARIO:-""}
if [[ -n "$SCENARIO" ]]; then
    _match=()
    for s in "${SCENARIOS[@]}"; do
        _name=$(echo "${s%%|*}" | xargs)
        [[ "$_name" == "$SCENARIO" ]] && _match+=("$s")
    done
    if [[ ${#_match[@]} -eq 0 ]]; then
        echo "ERROR: SCENARIO='$SCENARIO' matches none of:" >&2
        for s in "${SCENARIOS[@]}"; do echo "  - $(echo "${s%%|*}" | xargs)" >&2; done
        exit 1
    fi
    SCENARIOS=("${_match[@]}")
fi

LOG_DIR="logs/${TASK}/expert_lora_sweep"
mkdir -p "${LOG_DIR}"
RESULT_LOG_FILE="${LOG_DIR}/results.log"
# One timestamp per sweep invocation (not per scenario) -- groups one run's
# files together while still keeping two separate invocations from
# overwriting each other's logs.
RUN_TS=$(date +%m%d_%H%M)

echo "Model:   $MODEL"
echo "Task:    $TASK"
echo "GPUs:    ${GPU_LIST[*]}"
echo "Results -> $RESULT_LOG_FILE"
echo

num_gpus=${#GPU_LIST[@]}
idx=0
while [ $idx -lt ${#SCENARIOS[@]} ]; do
    echo "=== New batch ==="

    for g in "${GPU_LIST[@]}"; do
        if [ $idx -ge ${#SCENARIOS[@]} ]; then
            break
        fi

        IFS='|' read -ra _f <<< "${SCENARIOS[$idx]}"
        name=$(echo "${_f[0]}" | xargs)
        experts=$(echo "${_f[1]}" | xargs)
        shared=$(echo "${_f[2]}" | xargs)
        ratio=$(echo "${_f[3]}" | xargs)
        hard=$(echo "${_f[4]}" | xargs)
        drop=$(echo "${_f[5]}" | xargs)

        if [[ "$ratio" != "0.0" && -z "$MOE_EXPERT_SELECT_META" ]]; then
            echo ">>> SKIP [$name]: needs MOE_EXPERT_SELECT_META (see examples/inspect_expert_hist.py)"
            idx=$((idx + 1))
            continue
        fi

        IFS=',' read -ra _gids <<< "$g"
        _ngpu=${#_gids[@]}
        _pool_note=""
        [[ $_ngpu -gt 1 ]] && _pool_note=" (${_ngpu} GPUs pooled via device_map='auto')"
        echo ">>> GPU(s) ${g}${_pool_note} | ${name} (experts=${experts} shared=${shared} ratio=${ratio} hard_route=${hard} drop_frozen=${drop} batch=${DP_BATCH_SIZE} micro_batch=${DP_MICRO_BATCH_SIZE:-off})"

        # Encode the run's identifying parameters into the log filename
        # itself (not just the scenario name) -- otherwise two sweeps with
        # different MODEL/eps/ratio but the same scenario name silently
        # overwrite each other's logs, and you can't tell which run a saved
        # .log belongs to without re-reading the command that produced it.
        _tag="${name}__model-${MODEL_NAME}__eps${DPFO_PRIVACY_EPS}__ratio${ratio}__${RUN_TS}"
        _full_log="${LOG_DIR}/${_tag}.full.log"
        _trimmed_log="${LOG_DIR}/${_tag}.log"

        (
        # PYTHONUNBUFFERED=1: without it, Python fully-buffers stdout once it
        # detects it's not a tty (true here -- it's going through tee/sed),
        # so output would arrive in big delayed chunks instead of live.
        PYTHONUNBUFFERED=1 \
        CUDA_VISIBLE_DEVICES=${g} \
        MODEL=${MODEL} \
        TASK=${TASK} \
        NUM_GPU=1 \
        SEED=${SEED} \
        LR=${LR} \
        STEP=${STEP} \
        DPFO_THRESHOLD=${DPFO_THRESHOLD} \
        DPFO_PRIVACY_EPS=${DPFO_PRIVACY_EPS} \
        DP_SAMPLE_RATE=${DP_SAMPLE_RATE} \
        DP_BATCH_SIZE=${DP_BATCH_SIZE} \
        DP_MICRO_BATCH_SIZE=${DP_MICRO_BATCH_SIZE} \
        MODE=lora \
        LORA_R=${LORA_R} \
        LORA_ALPHA=${LORA_ALPHA} \
        LORA_EXPERTS=${experts} \
        LORA_SHARED_EXPERT=${shared} \
        MOE_EXPERT_SELECT_META="${MOE_EXPERT_SELECT_META}" \
        MOE_EXPERT_SELECT_RATIO=${ratio} \
        MOE_EXPERT_SELECT_HARD_ROUTE=${hard} \
        MOE_EXPERT_SELECT_DROP_FROZEN=${drop} \
        RESULT_LOG_FILE="${RESULT_LOG_FILE}" \
        bash examples/dpaggzo.sh 2>&1 | tee "${_full_log}" | sed "s/^/[${name}] /"

        # Full output already streamed live above; now that the run is
        # done, overwrite the saved .log with just the header + final
        # results (same trimming as before -- this only affects the saved
        # file, not what you just watched on screen).
        {
            head -n "${LOG_HEAD_LINES}" "${_full_log}"
            echo
            echo "... [trimmed -- intermediate training steps omitted; full log: ${_full_log}] ..."
            echo
            tail -n "${LOG_TAIL_LINES}" "${_full_log}"
        } > "${_trimmed_log}"
        ) &

        idx=$((idx + 1))
    done

    wait
    echo "=== Batch finished ==="
    echo
done

echo ">>> All scenarios done."
echo "    Trimmed logs (header + final results only): ${LOG_DIR}/<name>__model-<model>__eps<eps>__ratio<ratio>__${RUN_TS}.log"
echo "    Full, unfiltered logs:                       ${LOG_DIR}/<name>__model-<model>__eps<eps>__ratio<ratio>__${RUN_TS}.full.log"
echo "    Summary across all scenarios:                ${RESULT_LOG_FILE}"
