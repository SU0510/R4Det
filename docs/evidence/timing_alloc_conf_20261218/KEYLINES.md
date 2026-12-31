# Timing slowdown root cause (2026-12-18): PYTORCH_CUDA_ALLOC_CONF max_split_size_mb:128

Symptom: Stage A/B and even old baseline tree ran 3.1-3.5 s/iter on GPU7 vs historical 2.1-2.2 s/iter.

## Probes on GPU7 (RTX 4090 D, same snapshot/config, OMP/MKL=4, all CPUs)

| probe | iter50 | iter100 | iter150 |
|---|---:|---:|---:|
| old8d baseline (8d00793, Dec9 config) WITH alloc conf | 3.703 | 3.504 | 3.554 |
| Dec 9 original trunk log (same config) | 2.418 | 2.176 | 2.196 |
| StageB snapshot WITH alloc conf | 3.435 | 3.378 | 3.390 |
| StageB OMP/MKL=8 / 16 / 64 (iter100) | - | 3.370 / 3.425 / 3.488 | - |
| StageB pinned 4 idle physical cores node1 (iter100) | - | 3.413 | - |
| StageB NO PYTORCH_CUDA_ALLOC_CONF | 2.124 | **2.008** | - |
| old8d NO PYTORCH_CUDA_ALLOC_CONF | 2.380 | **2.149** | - |
| StageB garbage_collection_threshold:0.6 ONLY | 2.169 | **2.047** | - |
| StageB max_split_size_mb:128 ONLY | 3.579 | **3.465** | - |
| StageA v3 config garbage_collection_threshold ONLY | 2.004 | **1.923** | - |

Root cause: `max_split_size_mb:128` alone; `garbage_collection_threshold:0.6` harmless.
Mechanism: near-full GPU memory (23.9/24.0 GiB) + no splitting of >128MB cached blocks -> per-iter cudaMalloc/cudaFree sync (~+1.45 s/iter).

## Ruled out

- Memory: memory PSI 0, IO PSI 0, 183 GiB available, swap si/so 0, GPU memory stable, no OOM.
- CPU contention/affinity/NUMA: pinning to 4 idle physical cores on NUMA node1 gave 3.413 (no gain); CPU PSI 1.5-4.7%.
- Thread count: OMP/MKL 4/8/16/64 all 3.37-3.49.
- GPU: clock steady 2670 MHz (no active throttle), 205-216 W; microbench fp16 matmul 142 TFLOPS, fp32 49.3 TFLOPS, D2D copy 852 GB/s at 2655 MHz.
- Code regression: old 8d00793 tree matches Dec 9 (2.149 vs 2.176-2.196) once bad env removed.

## Fix applied

- 4 systemd user units (`predpretrain-gpu6`, `predpretrain-v2-gpu5`, `predpretrain-v3-gpu5`, `predpretrainB-gpu6`):
  `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6` (removed `max_split_size_mb:128`); `daemon-reload` done.
- Stage A v3 restarted at 2026-12-18 10:08 UTC (no checkpoint yet, fresh epoch1; old log 20261218_080839.log kept):
  new log 20261218_100826.log, MainPID 1084482, env fixed, receipt running, **iter50 time 1.993 s/iter** (was 3.090; losses match).
- Stage B: watcher unit `allocfix-stageB-restart` polls for `Epoch(val) [3][2040]` (or epoch4 start), then restarts
  `predpretrainB-gpu6.service`; it resumes from `latest.pth=epoch_3.pth` at epoch 4 with fixed env. Watcher log:
  `/data/lurui/tmp/speed_probe_20261218/stageB_restart_watcher.log`.

Evidence work dirs: `/data/lurui/tmp/speed_probe_20261218/` (all probe logs + gpu.csv + scripts).
