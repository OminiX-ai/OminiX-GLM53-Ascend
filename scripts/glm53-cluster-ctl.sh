#!/usr/bin/env bash
# Lifecycle helper for multi-node 2x8x Ascend 910B1 RoCE HCCL GLM-5.3 serving.
#
# Modes:
#   cluster-perf       : DP1 / TP16 / EP16 (~25 GiB weights/card, >350K KV token pool)
#   cluster-throughput : DP2 / TP8 / EP16  (intra-node HCCS TP8 per DP replica + cross-node RoCE EP16)
#
# Example (Node 0 — Master + OpenAI/OASP HTTP server on :8000):
#   GLM53_MODEL_DIR=/path/to/GLM-5.3-W4A8 \
#   GLM53_MODE=cluster-perf \
#   GLM53_NODE_RANK=0 \
#   GLM53_MASTER_ADDR=10.0.0.1:29500 \
#   HCCL_IF_IP=10.0.0.1 \
#   HCCL_SOCKET_IFNAME=eth0 \
#   ./scripts/glm53-cluster-ctl.sh start
#
# Example (Node 1 — Lockstep RoCE worker daemon, no HTTP port):
#   GLM53_MODEL_DIR=/path/to/GLM-5.3-W4A8 \
#   GLM53_MODE=cluster-perf \
#   GLM53_NODE_RANK=1 \
#   GLM53_MASTER_ADDR=10.0.0.1:29500 \
#   HCCL_IF_IP=10.0.0.2 \
#   HCCL_SOCKET_IFNAME=eth0 \
#   ./scripts/glm53-cluster-ctl.sh start

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BIN="${GLM53_BIN:-$ROOT_DIR/target/release/glm53-ascend-serve}"
MODEL_DIR="${GLM53_MODEL_DIR:-}"
MODE="${GLM53_MODE:-cluster-perf}"
NNODES="${GLM53_NNODES:-2}"
NODE_RANK="${GLM53_NODE_RANK:-0}"
MASTER_ADDR="${GLM53_MASTER_ADDR:-}"
HOST="${GLM53_HOST:-0.0.0.0}"
PORT="${GLM53_PORT:-8000}"
SPEC_K="${GLM53_SPEC_K:-3}"
SERVED_NAME="${GLM53_MODEL_NAME:-glm-5.3}"
CONNECT_TIMEOUT="${GLM53_CLUSTER_TIMEOUT_SECS:-300}"
PID_FILE="${GLM53_PID_FILE:-/tmp/glm53-cluster-node${NODE_RANK}.pid}"
LOG_FILE="${GLM53_LOG_FILE:-/tmp/glm53-cluster-node${NODE_RANK}.log}"

ASCEND_HOME="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
export ASCEND_HOME_PATH="$ASCEND_HOME"
export ASCEND_OPP_PATH="$ASCEND_HOME/opp"
export ASCEND_AICPU_PATH="$ASCEND_HOME"
export LD_LIBRARY_PATH="$ASCEND_HOME/aarch64-linux/lib64:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}"

# Cross-node RoCE HCCL defaults (override via env for your NIC/fabric)
export HCCL_DETERMINISTIC="${HCCL_DETERMINISTIC:-true}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1800}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-1800}"
export HCCL_WHITELIST_DISABLE="${HCCL_WHITELIST_DISABLE:-1}"
if [[ -n "${HCCL_IF_IP:-}" ]]; then
  export HCCL_IF_IP
fi
if [[ -n "${HCCL_SOCKET_IFNAME:-}" ]]; then
  export HCCL_SOCKET_IFNAME
fi

cmd="${1:-status}"
shift || true

case "$cmd" in
  start)
    if [[ -z "$MODEL_DIR" ]]; then
      echo "ERROR: set GLM53_MODEL_DIR=/path/to/GLM-5.3-W4A8" >&2
      exit 1
    fi
    if [[ -z "$MASTER_ADDR" ]]; then
      echo "ERROR: set GLM53_MASTER_ADDR=<node0-ip>:29500" >&2
      exit 1
    fi
    if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
      echo "glm53 cluster node $NODE_RANK already running (PID $(cat "$PID_FILE"))"
      exit 0
    fi
    echo "Starting glm53-ascend-serve cluster node ${NODE_RANK}/${NNODES} (mode=${MODE}, master=${MASTER_ADDR}, spec_k=${SPEC_K})..."
    nohup "$BIN" \
      --model "$MODEL_DIR" \
      --mode "$MODE" \
      --nnodes "$NNODES" \
      --node-rank "$NODE_RANK" \
      --master-addr "$MASTER_ADDR" \
      --connect-timeout-secs "$CONNECT_TIMEOUT" \
      --host "$HOST" \
      --port "$PORT" \
      --spec-k "$SPEC_K" \
      --served-model-name "$SERVED_NAME" \
      "$@" > "$LOG_FILE" 2>&1 &
    echo $! > "$PID_FILE"
    echo "PID=$(cat "$PID_FILE") | log=$LOG_FILE"
    ;;
  stop)
    if [[ -f "$PID_FILE" ]]; then
      pid="$(cat "$PID_FILE")"
      if kill -0 "$pid" 2>/dev/null; then
        echo "Stopping glm53 cluster node $NODE_RANK (PID $pid)..."
        kill "$pid" || true
        for _ in $(seq 1 30); do
          kill -0 "$pid" 2>/dev/null || break
          sleep 1
        done
        kill -9 "$pid" 2>/dev/null || true
      fi
      rm -f "$PID_FILE"
      echo "Stopped."
    else
      echo "Not running."
    fi
    ;;
  status)
    if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
      echo "RUNNING node ${NODE_RANK}/${NNODES} (PID $(cat "$PID_FILE"))"
      if [[ "$NODE_RANK" == "0" ]]; then
        curl -sS "http://127.0.0.1:$PORT/health" 2>/dev/null || true
        echo ""
      fi
    else
      echo "STOPPED (node ${NODE_RANK})"
    fi
    ;;
  *)
    echo "Usage: $0 {start|stop|status} [extra args]"
    exit 1
    ;;
esac
