# MtechDEServer execution environment

Observed 2026-11-24 on MtechDEServer1 at 192.168.3.30.

- Operating system: Linux x86_64; kernel release 4.15.0-76-generic.
- Python: CPython 3.12.15 in the repository .venv.
- PyTorch: 2.5.1+cu121; built CUDA 12.1; torchvision 0.20.1+cu121.
- GPU: Tesla V100-PCIE-32GB; driver 530.30.02; CUDA driver interface 12.1. GPU was idle before calibration launch.
- RAM: 125 GiB total, about 122 GiB available at last observation; swap 2 GiB.
- Filesystem: shared 11 TB root volume. It fluctuated from 26 GB available to 1.1 TB available during this review; recheck dynamically.
- Dataset cache: repository data contains MNIST raw train/test images and labels and CIFAR-10 Python batches. No dataset download is needed for these streams.
- Historical v5 results occupy about 1.8 GB; essential_67 about 1.6 GB. Preserve both.
- Other users and projects run processes on this shared host. Several rclone mounts and unrelated project jobs were visible. Do not stop them or infer their ownership from the repository location. No GPU training process was present before the calibration launch.
- Existing BGD tmux sessions include numerous dead panes and two idle shells from old essential_67 work. They were not attached to or modified. The new calibration session is bgd-research-calibrate-20261124.

## Completed diagnostic scheduler throughput observation (2026-11-24)

A completed 36-run B128/MC10 diagnostic cohort was reconstructed from results/research_recovery/calibration_diagnostics/rng_stability_10seed_scheduler.jsonl and its frozen manifest/results. The scheduler ran for 1,365.4 seconds, launched 36 fresh cells, reached 36 simultaneously active workers in the sampled event stream, and sampled a minimum 4,325 MiB free VRAM. It ended at 32,497 MiB free. The 36 workers recorded 25,161 prequential minibatches (3,220,608 example presentations), or 2,358.8 observed presentations/second averaged over total scheduler wall time, including launch, validation, and numerical failures. This is aggregate campaign throughput, not isolated model training throughput. The cohort had 25 validated completions and 11 numerical failures. It used 1,000-step B128 stationary cells with MC=10; failures reduced total presentations.

The event log did not record GPU utilization, peak allocated memory per process, CPU bottlenecks, data-loader timing, per-step training-only latency, or separate prediction/evaluation/checkpoint overhead. Those Stage 8B measurements remain incomplete. The next 40-cell sampler diagnostic uses the same dynamic VRAM-only admission approach and will provide a fresh cohort observation after completion.


### Track A campaign concurrency observation (2026-11-24 15:48:24 Asia/Kolkata)

The Tesla V100-PCIE-32GB reported 29,610 MiB allocated and 2,891 MiB free while three independent VRAM-admitted original-BGD study queues were active. Two queues had launched 40 jobs total; the third had launched 15 of 130 and retained 115 queued for dynamic refill. The schedulers estimate 1,000 MiB per worker and preserve 1,500 MiB free headroom. This is a shared-GPU snapshot, not per-process peak allocation; no inference about GPU utilization or training-only throughput is made from memory alone.


### Track A VRAM admission snapshot (2026-11-24 15:58:56 Asia/Kolkata)

The V100 had 31,834 MiB used and 667 MiB free with 31 worker processes active across three queues. The recurrence/transient scheduler had 109 jobs queued and the remaining rate/severity scheduler had all 60 queued. Both wait for measured free VRAM to clear their admission threshold before launching or refilling. This snapshot records current shared-GPU pressure; it is not a per-process allocation measurement.
