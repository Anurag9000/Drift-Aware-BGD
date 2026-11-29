"""Exact tensor-content provenance for scientific train/validation/test splits."""
from __future__ import annotations

import hashlib
import json
import torch


def split_content_sha256(name: str, dataset: tuple[torch.Tensor, torch.Tensor]) -> str:
    """Hash the ordered tensor bytes, shapes, dtypes and split name.

    Operates before any training and does not consume random numbers. A hash
    of the dataset name/path is NOT a content fingerprint. Tensor conversion
    is done on CPU without mutating the inputs.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("Split name must be nonempty")
    if not isinstance(dataset, (tuple, list)) or len(dataset) != 2:
        raise ValueError("Dataset must contain images and labels")
    images, labels = dataset
    if (not isinstance(images, torch.Tensor) or
            not isinstance(labels, torch.Tensor) or
            images.ndim < 1 or labels.ndim < 1 or
            images.shape[0] != labels.shape[0]):
        raise ValueError("Inconsistent dataset tensor pair")
    digest = hashlib.sha256()
    digest.update(b"drift-bgd-dataset-split-v1\x00")
    digest.update(name.encode("utf-8"))
    digest.update(b"\x00")
    for field, tensor in (("images", images), ("labels", labels)):
        raw = tensor.detach().cpu().contiguous().numpy()
        meta = json.dumps({"field": field, "shape": list(raw.shape),
                           "dtype": str(raw.dtype)},
                          sort_keys=True, separators=(",", ":")).encode("utf-8")
        # NumPy rejects a byte cast for some empty multidimensional arrays
        # (for example an empty validation split shaped [0, C, H, W]).  The
        # metadata above already records its shape and dtype, and its content
        # is exactly zero bytes.
        view = memoryview(raw).cast("B") if raw.size else memoryview(b"")
        digest.update(len(meta).to_bytes(8, "little"))
        digest.update(meta)
        digest.update(len(view).to_bytes(8, "little"))
        digest.update(view)
    return digest.hexdigest()


def dataset_fingerprints(train, validation, test) -> dict[str, str]:
    """Return separate hashes so independently modified splits are identified."""
    return {
        name: split_content_sha256(name, split)
        for name, split in (("train", train), ("validation", validation),
                            ("test", test))
    }
