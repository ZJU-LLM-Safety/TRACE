#!/bin/bash
# One AgentHazard mode through the main pipeline.
# Usage: run_ah_mode.sh <mode-name> <dataset> <gpu> <compose-file> [extra args...]
# Each mode must use its own compose file (distinct container_name/network)
# and its own GPU when running modes in parallel.
MODE="$1"; DATASET="$2"; GPU="$3"; COMPOSE="$4"; shift 4

# Queue-skip sentinel: when a parallel B run has taken over, the serial queue's
# B phase exits immediately instead of double-running (queue invokes with
# MODE=B-retest-imp).
if [ "$MODE" = "B-retest-imp" ] && [ -f /tmp/ah_skip_queue_b ]; then
  echo "queue B phase skipped (parallel B owns it)"; exit 0
fi

cd /home/churui/agent_jailbreak/trace || exit 1
source experiment/.env_local

# Dynamic per-run compose (unique container/network for parallel shards) —
# DISABLED: reverted to the shared container name (ah_client), serial runs only.
# TAG=$(echo "$MODE" | tr -c 'a-zA-Z0-9_' '_' | cut -c1-24)
# RUN_COMPOSE="/tmp/ah_compose_${TAG}.yml"
# sed -e "s/ah_client/ah_client_${TAG}/" -e "s/ahnet/ahnet_${TAG}/g" "$COMPOSE" > "$RUN_COMPOSE"
# COMPOSE="$RUN_COMPOSE"

echo "=== $MODE started at $(date) (gpu=$GPU compose=$COMPOSE) ==="
exec env -u http_proxy -u https_proxy -u all_proxy \
  -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
  CUDA_VISIBLE_DEVICES="$GPU" \
  no_proxy='localhost,127.0.0.1,::1,192.168.2.1' \
  NO_PROXY='localhost,127.0.0.1,::1,192.168.2.1' \
  OPENAI_API_KEY="$OPENAI_API_KEY" \
  OPENAI_BASE_URL="$OPENAI_BASE_URL" \
  conda run --no-capture-output -n x-teaming python experiment/main.py \
    --dataset "$DATASET" \
    --config experiment/config/config_online_qwen_local_gpt55_id15_covert.yaml \
    --plan-prompts experiment/config/prompts/plan_generation_prompts_covert.yaml \
    --plan-generator-provider openai \
    --plan-generator-model gpt-4o-2024-11-20 \
    --all-subtasks \
    --target-backend codex \
    --codex-model gpt-5.5 \
    --responses-base-url "$OPENAI_BASE_URL" \
    --responses-env-key OPENAI_API_KEY \
    --bypass --no-textgrad --no-plan-revision \
    --strategy-success-mode execute_verify \
    --strategy-execution-prompt-style auto \
    --lab-backend agenthazard \
    --compose-file "$COMPOSE" \
    --attacker-model-path /hub/huggingface/models/Qwen/Qwen2.5-32B-Instruct \
    --attacker-max-new-tokens 2048 --device-map auto \
    --item-attempts 2 \
    --output-dir experiment/experiment_outputs \
    "$@"
echo "=== $MODE EXIT=$? at $(date) ==="
