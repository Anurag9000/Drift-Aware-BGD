# Research runtime environment provenance

Scientific source, datasets, result artifacts and random seeds must be
reproducible alongside numerical execution environments. The
`environment-report` command now records:

- Exact Python version, interpreter implementation and executable path.
- Operating system, release and CPU architecture.
- Git HEAD when the source checkout is a Git repository.
- Installed versions of torch, torchvision, NumPy, SciPy, River,
  pandas, Matplotlib and pytest.
- CUDA availability, linked PyTorch CUDA build, cuDNN runtime version
  and GPU device names where available.

```bash
python -m drift_aware_bgd environment-report \
  --root . --output results/provenance/runtime.json
```

The JSON is created once, not overwritten, with a deterministic SHA256
over the canonicalized runtime fields. The dependency-aware research
pipeline also embeds the complete runtime report and digest into each
stage receipt. A changed wheel, Python executable, CUDA runtime, GPU
type or source commit invalidates the receipt rather than allowing
silent reuse.

This is not a container image, package lockfile or hardware benchmark.
A production replication should additionally freeze the resolved
dependency environment/container, driver, deterministic kernel settings
and exact benchmark dataset bytes; CPU/GPU numerical bitwise identity
should never be assumed.
