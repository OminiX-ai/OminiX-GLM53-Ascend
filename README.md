# OminiX GLM-5.3 Ascend

Pure-Rust + standalone Ascend C (`dav-c220-vec`) native CANN `9.3.0` inference and serving engine for **GLM-5.3 (`753B` `GlmMoeDsaForCausalLM`, `372.30 GiB` W4A8/W4A16)** on **single-node 8×** and **multi-node 2×8× (RoCE HCCL)** **Huawei Ascend 910B1** (Atlas 800T A2) clusters — **zero Python runtime, zero PyTorch, zero Triton, zero `llama.cpp` / `ggml`**.

The standalone GLM-5.3 sibling to [OminiX-ds4f-ascend](https://github.com/OminiX-ai/OminiX-ds4f-ascend), with native **OASP/1.0** (`oasp.core.v1`, `oasp.kv.v1`, `oasp.group.v1`) serving integration for [OminiX-API](https://github.com/OminiX-ai/OminiX-API) and [octos](https://github.com/octos-org/octos).

- **Crate guide:** [glm53-ascend/README.md](glm53-ascend/README.md)
- **Architecture & 13 Custom AIV Kernels:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **127-Task Coding Agent Sweep & 3-Way OASP Group Race Results:** [docs/benchmarks/AGENT_FULL_SUITE_RESULTS.md](docs/benchmarks/AGENT_FULL_SUITE_RESULTS.md)
  - Baseline CSVs (`perf`, Native OASP, `effort=low`): [TB2.1](docs/benchmarks/glm53-perf-oasp-tb21-low-20261213-0519.csv) · [Algo20](docs/benchmarks/glm53-perf-oasp-algo20-low-20261213-0519.csv) · [FCS20](docs/benchmarks/glm53-perf-oasp-fcs20-low-20261213-0519.csv)
  - 3-Way OASP Group Race JSONs: [TB2.1 Race](docs/benchmarks/tb21-race-20261214-race3.json) · [Algo20 Race](docs/benchmarks/algo20-race-20261214-race3.json) · [FCS20 Race](docs/benchmarks/fcs20-race-20261214-race3.json)
- **3-Way OASP Group Race Coordinator:** [scripts/oasp_group_race.py](scripts/oasp_group_race.py)

---

## Key Capabilities

- **13 custom standalone Ascend C (`dav-c220-vec`) AIV fused kernels** ([`glm53_aiv_kernels.cpp`](glm53-ascend/kernels/glm53_aiv_kernels.cpp)), compiled at build time via `ccec` + `ld.lld` and embedded directly into the Rust binary via `include_bytes!`.
- **Native FP16 Routed MoE (`aclnnGroupedMatmulV5` Group-128 W4A16) + FP16 `FRACTAL_NZ` Router** (`1.0000000` cosine vs CPU FP64) with `aux_stream` overlap hiding shared-expert and KV/Indexer scatter latency.
- **Absorbed MLA (`H=64, D_nope=512, D_rope=64`) + 21-Layer IndexShare DSA** (`aclnnSparseFlashAttention(attentionMode=2)` + `aclnnQuantLightningIndexerV3`), delivering near-flat `O(1)` decode latency (`40.66 ms` @ 4K, `43.72 ms` @ 12K) and exact needle recall up to `12,584` tokens.
- **Lossless Layer 78 Recursive MTP (`K=3`)** for **both greedy (`T=0`) and stochastic (`T>0, top_p, top_k`) sampling**, with post-norm hidden alignment and right-aligned fixed-pad `CapturedMtpGraph`:
  - **`48.63 tok/s`** single-user decode in `perf` (`DP1/TP8/EP8`, `1.78×` over `K=0`, `mean_accept=3.05`, `128/128` byte-exact)
  - **`45.92 tok/s`** single-user decode in `throughput` (`DP2/TP4/EP8`, **`2.59×`** over `K=0`, `mean_accept=3.49`, `128/128` byte-exact)
- **4 Parallelism Topologies (Single-Node 8× HCCS + Cross-Node 16× RoCE HCCL)**:
  - `perf` (**8×910B1**, `DP1/TP8/EP8`, **live-verified**): lowest single-node latency, `~50.8 GiB` weights/card, `92.9K` KV tokens.
  - `throughput` (**8×910B1**, `DP2/TP4/EP8`, **live-verified**): 2× DP replicas, up to **`765.3 tok/s`** HTTP `C=128`, `111.1K` cluster KV tokens.
  - `cluster-perf` (**2×8×910B1 RoCE HCCL**, `DP1/TP16/EP16`): pure-Rust TCP rendezvous + `HcclCommInitRootInfo` (`src/cluster.rs`), halves routed experts/card (`32 → 16`) and halves TP weights (`~27 GiB`/card) to unlock a **`>350K`-token KV pool** (full `202K` GLM-5.3 context + multi-session concurrency).
  - `cluster-throughput` (**2×8×910B1 RoCE HCCL**, `DP2/TP8/EP16`): **Node 0 = DP0 (`TP8` 100% intra-node over HCCS)**, **Node 1 = DP1 (`TP8` 100% intra-node over HCCS)**, cross-node RoCE used **solely** for `EP16` MoE `AllGather`/`ReduceScatter` (`>700K` aggregate KV tokens across DP0+DP1).
  - *(Hardware note: single-node `perf` & `throughput` are hardware-verified end-to-end on 8× Ascend 910B1; 2-node `cluster-perf` & `cluster-throughput` sharding, `HcclRootInfo` bootstrap, KV min-negotiation, and lockstep binary control-plane are unit/TCP-loopback verified and ready for 2-node Atlas 800T A2 RoCE deployment.)*
- **Full Native OASP + Streaming XML Tool Calls + Priority Scheduling**:
  - OpenAI-compatible `/v1/chat/completions` (real-time incremental streaming `<tool_call>` JSON deltas, schema-aware string argument preservation, `<think>` `reasoning_content`), `/v1/completions`, `/v1/models`, `/health`, `/metrics`.
  - Native OASP `/v1/oasp/{warm,pin,unpin,reprioritize,chat,kv/stats}` with zero-retransmission `parent_ctx_id` + `delta_messages`, atomic `tool_wait` HBM pinning, priority-aware admission & LIFO KV preemption (`straggler_boost` protection), and sub-50 ms stream-drop cancellation for `oasp.group.v1` racing.

---

## Live 8× Ascend 910B1 Benchmarks

All numbers below were measured live on **8× Huawei Ascend 910B1 (`64 GiB` HBM/card, CANN `9.3.0`)** running the full 753B `GLM-5.3-W4A8` checkpoint with `HCCL_DETERMINISTIC=true` and `MTP K=3`.

### 1. Throughput & Latency Sweeps (`glm53-ascend-serve` + `glm53-bench`, `max_tokens=128`)

| Concurrency | `perf` Cold (`APC=0%`) | `throughput` Cold (`APC=0%`) | `perf` Shared OASP (`4.6K`, `97.5%` hit) | `throughput` Shared OASP (`4.6K`, `97.5%` hit) |
| ---: | :---: | :---: | :---: | :---: |
| **C=1** | **40.1 user / 38.6 agg** (`154.5 ms` TTFT) | 35.0 / 33.7 tok/s (`161.4 ms`) | **43.7 user / 40.6 agg** (`248.2 ms` TTFT) | 29.1 / 27.0 tok/s (`380.2 ms`) |
| **C=4** | **22.1 / 81.3 tok/s** (`171.2 ms`) | 21.5 / 82.9 tok/s (`192.7 ms`) | 20.5 / 74.1 tok/s (`341.0 ms`) | **20.4 / 75.3 tok/s** (`338.3 ms`) |
| **C=8** | **18.9 / 143.0 tok/s** (`206.0 ms`) | 17.7 / 131.1 tok/s (`206.0 ms`) | **16.9 / 123.2 tok/s** (`514.5 ms`) | 15.7 / 117.5 tok/s (`340.3 ms`) |
| **C=16** | **15.8 / 233.5 tok/s** (`218.3 ms`) | 15.0 / 224.8 tok/s (`254.3 ms`) | 13.0 / 187.1 tok/s (`585.1 ms`) | **13.5 / 190.3 tok/s** (`700.1 ms`) |
| **C=32** | **12.8 / 377.6 tok/s** (`333.6 ms`) | 12.4 / 363.2 tok/s (`395.8 ms`) | 9.6 / 279.3 tok/s (`584.3 ms`) | **10.5 / 304.1 tok/s** (`733.3 ms`) |
| **C=64** | **10.7 / 623.2 tok/s** (`334.4 ms`) | 10.6 / 602.7 tok/s (`498.8 ms`) | *(720-tok shared: 480.2 tok/s)* | *(720-tok shared: 556.4 tok/s)* |
| **C=128** | *(DP1 max 64)* | **6.1 / 765.3 tok/s** (`485.2 ms`) | *(DP1 max 64)* | *(720-tok shared: 698.9 tok/s)* |

- **Native OASP Warm+Pin (`~5K` agent context, `perf`)**: TTFT dropped from `2,783.7 ms` (cold) → **`253.7 ms`** (**`10.97×` TTFT**, **`3.31×` end-to-end wall**, `97.5%` cached).
- **Live `octos` `C=8` Coding Suite**: **`8 / 8 (100%)`** in `145.6 s` (`91.3%` cache hit, `3.56 tok/step` MTP, `0` timeouts, `0` leaked pins).

### 2. Full 127-Task Coding Agent Suite (`octos 2.1.0` + Harbor 0.24, Native OASP, `perf`, `effort=low`)

| Stage | Benchmark Suite | Trials | Wall Runtime | Headline Score | Infra / Backend Errors |
| :---: | :--- | :---: | :---: | :--- | :---: |
| **1/3** | **Terminal-Bench 2.1** (`N=4`) | **87 / 87** | `3h 56m 42s` | **`41 / 87` (`47.13%`)** (`15` timeouts) | **0** |
| **2/3** | **AlgoTune `algo20`** (`N=1`) | **20 / 20** | `4h 16m 12s` | **Mean `2.9127×`**, **`17/20` valid (`>=1×`)**, **`9/20` faster (`>1×`)**, Max **`21.00×`** | **0** |
| **3/3** | **Frontier-CS `fcs20`** (`N=2`, `NO_WEB=1`) | **20 / 20** | `4h 24m 30s` | **`8 / 20` non-zero**, Mean **`0.1549`** (`0.1631` over 19 scored; `0.2817` on 11 non-CoT-capped tasks), Max **`0.5646`** | **0** |

**12h 38m Continuous Soak Telemetry:** `31.25M` prompt tokens (**`92.77%` APC hit**, `1,913 / 1,914` prefix queries hit), `1.88M` decode tokens (`2.633 tok/step` MTP `K=3`), `16` lossless LIFO preemptions, **`0` errors**, **`0` leaked KV pins**.

### 3. 3-Way OASP Group Race (`oasp.group.v1`) A/B Highlights

- **Live 5.4K Shared-Prefix 3-Way Fan-Out (`T=0.0 / 0.65 / 0.90`)**: all 3 racers hit **`98.8%` shared KV cache** (`5,376 / 5,444` tokens) and finished concurrently in `1.57–1.61 s`; live `policy: "race"` cancelled 2 siblings mid-decode on `group.satisfied`; live `straggler_boost` promoted the trailing branch to `priority: 210` via `/v1/oasp/reprioritize`.
- **TB2.1 5-Task Baseline-Failed Subset (`first-pass` early `group.cancel`)**: **`0 / 5` (`0%`) → `5 / 5` (`100%`)** flipped (`bn-fit-modify` via `deep-reasoner` `high/T=0.35`; `build-cython-ext`, `cancel-async-tasks`, `count-dataset-tokens` via `fast-greedy` `low/T=0.0`; `financial-document-processor` via `shared-explorer` `low/T=0.65`), with **`95.13%` APC KV hit**, **`2.71 tok/step`** mixed greedy+stochastic MTP `K=3`, `16` clean mid-flight `group.cancel` aborts, and `0` KV preemptions across `36` Harbor Docker trials (`2h 55m`).

Full per-task breakdowns and analysis: [docs/benchmarks/AGENT_FULL_SUITE_RESULTS.md](docs/benchmarks/AGENT_FULL_SUITE_RESULTS.md).

---

## Quickstart

### 1. Build & Verify (8× Ascend 910B1, CANN 9.3.0)

```bash
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
export ASCEND_OPP_PATH="${ASCEND_HOME_PATH}/opp"
export ASCEND_AICPU_PATH="${ASCEND_HOME_PATH}"
export LD_LIBRARY_PATH="${ASCEND_HOME_PATH}/aarch64-linux/lib64:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common"
export HCCL_DETERMINISTIC=true

# Unit tests (no NPU required) & release build (compiles all 13 Ascend C AIV kernels via ccec)
cargo test --lib
cargo build --release

# Hardware kernel & 8-NPU model parity verification
./target/release/glm53-op-test
./target/release/glm53-parity-check --model /path/to/GLM-5.3-W4A8 --mode perf --spec-k 3 --long-ctx 8192
```

### 2. Serve (Single-Node 8×910B1, Horizontal 2×8× Cluster, or Cross-Node 16× RoCE HCCL)

```bash
# (A) Single-node 8x910B1 (`perf` = DP1/TP8/EP8, `throughput` = DP2/TP4/EP8)
./target/release/glm53-ascend-serve \
  --model /path/to/GLM-5.3-W4A8 \
  --mode perf \
  --port 8000 \
  --spec-k 3

# Or via lifecycle helper
GLM53_MODEL_DIR=/path/to/GLM-5.3-W4A8 GLM53_MODE=perf ./scripts/glm53-ctl.sh start

# (B) Cross-node 2x8x910B1 RoCE HCCL (`cluster-perf` = DP1/TP16/EP16, `cluster-throughput` = DP2/TP8/EP16)
# Node 0 (Master + HTTP/OASP server on :8000):
GLM53_MODEL_DIR=/path/to/GLM-5.3-W4A8 GLM53_MODE=cluster-perf GLM53_NODE_RANK=0 \
  GLM53_MASTER_ADDR=10.0.0.1:29500 HCCL_IF_IP=10.0.0.1 HCCL_SOCKET_IFNAME=eth0 \
  ./scripts/glm53-cluster-ctl.sh start

# Node 1 (Lockstep RoCE worker daemon — no HTTP port):
GLM53_MODEL_DIR=/path/to/GLM-5.3-W4A8 GLM53_MODE=cluster-perf GLM53_NODE_RANK=1 \
  GLM53_MASTER_ADDR=10.0.0.1:29500 HCCL_IF_IP=10.0.0.2 HCCL_SOCKET_IFNAME=eth0 \
  ./scripts/glm53-cluster-ctl.sh start

# (C) Front with OminiX-API for full OASP/1.0 WebSocket/UDS + group.* orchestration
source config/ominix-api-glm53.env           # single 8x910B1 node
# source config/ominix-api-glm53-cluster.env # horizontal 2x 8x910B1 replicas (OminiX-API AscendClusterRouter)
# source config/ominix-api-glm53-roce-16x.env # unified 16x910B1 RoCE HCCL cluster (202K context)
ominix-api
```

### 3. Run 3-Way OASP Group Racing (`oasp.group.v1`)

```bash
# Built-in mock-UDS end-to-end self-test
python3 scripts/oasp_group_race.py self-test

# Live single-turn 3-way race with shared_ctx_id eager warmup
python3 scripts/oasp_group_race.py turn-race \
  --endpoint ws://127.0.0.1:8088/v1/oasp/ws \
  --model glm-5.3 \
  --policy race \
  --prompt "Implement an efficient sparse CSR SpMV kernel in NumPy."
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
