#!/usr/bin/env bash
# Start a Ray node for SPAR Stage 3 FDPO Online RL.
#
# Roles:
#   trainer   - GPU node running FSDP2 actor/reference trainer (starts Ray head if HEAD_ADDRESS omitted)
#   rollout   - GPU node running standalone vLLM replicas + CPU LIBERO simulator workers
#   combined  - Single GPU node offering both trainer & rollout GPU pools + LIBERO slots
#   robodojo  - Simulator GPU node inside an Isaac Sim / RoboDojo container
#
# Examples:
#   bash examples/train/stage3_fdpo_rl/start_ray_node.sh combined
#   bash examples/train/stage3_fdpo_rl/start_ray_node.sh trainer
#   bash examples/train/stage3_fdpo_rl/start_ray_node.sh rollout <HEAD_IP>:6379
#   bash examples/train/stage3_fdpo_rl/start_ray_node.sh robodojo <HEAD_IP>:6379
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/../../.." && pwd -P)
ROLE=${1:?trainer | rollout | combined | robodojo}
HEAD_ADDRESS=${2:-}

RAY_BIN=${RAY_BIN:-ray}
PORT=${PORT:-6379}
NUM_CPUS=${NUM_CPUS:-64}
LOCAL_DIR=${LOCAL_DIR:-/tmp/spar_ray_${USER:-$(id -u)}}
RAY_TMPDIR=${RAY_TMPDIR:-$LOCAL_DIR/ray}
OBJECT_STORE_GB=${OBJECT_STORE_GB:-32}
LIBERO_SERVERS_PER_NODE=${LIBERO_SERVERS_PER_NODE:-16}
MIN_WORKER_PORT=${MIN_WORKER_PORT:-3000}
MAX_WORKER_PORT=${MAX_WORKER_PORT:-5999}
NODE_IP=${NODE_IP:-}

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  GPU_N=$(awk -F',' '{print NF}' <<<"$CUDA_VISIBLE_DEVICES")
else
  GPU_N=$(nvidia-smi -L 2>/dev/null | wc -l || echo 0)
fi
GPU_N=${NUM_GPUS:-$GPU_N}

mkdir -p -m 700 "$LOCAL_DIR" "$RAY_TMPDIR"

case "$ROLE" in
  trainer)
    RESOURCES="{\"trainer\": $GPU_N}"
    ;;
  rollout)
    RESOURCES="{\"rollout\": $GPU_N, \"libero\": $LIBERO_SERVERS_PER_NODE}"
    ;;
  combined)
    TRAINER_GPUS=${TRAINER_GPUS:-$((GPU_N / 2))}
    ROLLOUT_GPUS=${ROLLOUT_GPUS:-$((GPU_N - TRAINER_GPUS))}
    RESOURCES="{\"trainer\": $TRAINER_GPUS, \"rollout\": $ROLLOUT_GPUS, \"libero\": $LIBERO_SERVERS_PER_NODE}"
    ;;
  robodojo)
    : "${HEAD_ADDRESS:?robodojo node requires HEAD_ADDRESS}"
    : "${ROBODOJO_ROOT:?set ROBODOJO_ROOT to your official RoboDojo checkout}"
    : "${ROBODOJO_KIT_EXTS_DIR:?set ROBODOJO_KIT_EXTS_DIR to your Kit extensions directory}"
    export ROBODOJO_LOCAL_DIR=${ROBODOJO_LOCAL_DIR:-$LOCAL_DIR/robodojo_sim}
    mkdir -p "$ROBODOJO_LOCAL_DIR"
    export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    NUM_CPUS=0
    OBJECT_STORE_GB=${SIM_OBJECT_STORE_GB:-8}
    RESOURCES="{\"robodojo\": $GPU_N}"
    ;;
  *)
    echo "Unknown role: $ROLE (expected: trainer | rollout | combined | robodojo)" >&2
    exit 1
    ;;
esac

CONNECT_ARGS=(--head --port="$PORT" --include-dashboard=false)
if [ -n "$HEAD_ADDRESS" ]; then
  CONNECT_ARGS=(--address="$HEAD_ADDRESS")
fi
IP_ARGS=()
if [ -n "$NODE_IP" ]; then
  IP_ARGS=(--node-ip-address="$NODE_IP")
fi

export PYTHONPATH="$REPO_ROOT/spar/rl_engine/utils/sitecustomize:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export RAY_USAGE_STATS_ENABLED=0

exec "$RAY_BIN" start --block --disable-usage-stats \
  "${IP_ARGS[@]}" \
  --num-cpus="$NUM_CPUS" \
  --num-gpus="$GPU_N" \
  --resources="$RESOURCES" \
  --temp-dir="$RAY_TMPDIR" \
  --object-store-memory=$((OBJECT_STORE_GB << 30)) \
  --min-worker-port="$MIN_WORKER_PORT" \
  --max-worker-port="$MAX_WORKER_PORT" \
  "${CONNECT_ARGS[@]}"
