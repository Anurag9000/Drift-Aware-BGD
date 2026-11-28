# Static review of the Track A VRAM queue

Review scope: source and frozen manifest inspection only. This does not verify that the dispatcher is live or report current queue counts.

- Dispatcher: scripts/research_recovery/run_track_a_vram_process_initialized_queue_v3.py
- Dispatcher SHA-256: 480c93050865e8f847963abc9be20e226046078ab9693881cafa35ff6d44857b
- Frozen manifest: results/research_recovery/track_a_vram_process_initialized_queue_manifest_20261124_v3.json
- Manifest dispatcher SHA-256 matches current script: True
- Queue plan rows in manifest: 296
- Admission estimate: 1,000 MiB per job, 500 MiB reserved headroom; launch only when reported free memory is at least 1,500 MiB.
- Initialization gate: one process must report at least 700 MiB for a PID within 600 seconds; check every 5 seconds.
- Dispatcher loop interval: 2 seconds.

## Behavior visible in the source

- It admits one new job at a time, checks free VRAM before launch, waits for that process to initialize, then tries the next queued job. Multiple workers can remain concurrent.
- It reaps worker exits before each new admission, preventing an immediate OOM from being misread as available memory.
- Successful exits are recorded. Failures are classified by log text as resource, scientific-numerical, or other.
- Scientific-numerical failures are recorded and the dispatcher continues the queue; resource and other failures set a halt reason. The script itself does not repair or exact-config retry a failed job. Retry/recovery must be handled by the separate recovery workflow.
- It writes append-only scheduler events and refuses to start if the event log already exists, preventing accidental duplicate use of this queue instance.

## Operational interpretation

The 500 MiB reserve is a VRAM headroom policy. At the 2026-11-24 19:18:47 IST GPU snapshot, only 619 MiB was free and each visible process reported 1,028 MiB, so the current occupancy was below the next admission threshold and another worker with that footprint would not fit.

This is a source-level admission review, not evidence of live dispatcher health, completion count, scientific validity, or automatic recovery. Check the dispatcher process and event log on a later permitted status snapshot.
