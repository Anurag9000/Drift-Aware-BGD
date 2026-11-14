"""Single-process dataset preparation and provenance for frozen job plans.

Download/prepare each distinct raw train/validation/test data split once,
before parallel workers start. On each run, train_run still independently
hashes the actual dataset bytes before accepting scientific results.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path

from .data import load_mnist,load_cifar10,make_synthetic
from .data_integrity import dataset_fingerprints
from .experiments import read_plan
from .exposure_validation import expected_training_pool_size
from .gaussian_benchmark import load_gaussian
from .provenance import source_fingerprint


def _digest(value: dict) -> str:
    raw=json.dumps(value,sort_keys=True,separators=(",",":"),
                   allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def dataset_preparation_key(stream) -> dict:
    """Only data-creation/split fields, NOT domain transform or run identity."""
    stream.validate()
    family=(
        "synthetic" if stream.name in {"synthetic","synthetic_rotation"}
        else "mnist" if stream.name in {"permuted","rotated","continuous_rotation"}
        else stream.name)
    if family=="synthetic":
        options={"generator":"fixed_prototypes_seed_123456"}
    elif family=="gaussian":
        options={
            "training_seed":stream.training_seed,
            "gaussian_dim":stream.gaussian_dim,
            "gaussian_train_size":stream.gaussian_train_size,
            "gaussian_test_size":stream.gaussian_test_size,
            "gaussian_class_separation":stream.gaussian_class_separation,
            "gaussian_std":stream.gaussian_std,
            "validation_size":stream.validation_size,
        }
    elif family in {"mnist","cifar10"}:
        options={"training_seed":stream.training_seed,
                 "validation_size":stream.validation_size}
    else:
        raise ValueError("Unsupported source dataset preparation family")
    return {"family":family,"options":options}


def expected_dataset_split_counts(stream) -> dict[str,int]:
    """Independent public source and synthetic-generator sample counts."""
    group=dataset_preparation_key(stream)["family"]
    if group=="synthetic":
        train,validation,test=1000,200,200
    elif group=="gaussian":
        train=stream.gaussian_train_size
        validation=stream.validation_size
        test=stream.gaussian_test_size
    elif group=="mnist":
        train=60000-stream.validation_size
        validation=stream.validation_size
        test=10000
    elif group=="cifar10":
        train=50000-stream.validation_size
        validation=stream.validation_size
        test=10000
    else:
        raise ValueError("Unknown dataset split-cardinality source contract")
    if train!=expected_training_pool_size(stream):
        raise AssertionError("Training count disagrees with independently declared pool")
    return {"train":train,"validation":validation,"test":test}


def _load_dataset(stream,root:Path,*,download:bool):
    key=dataset_preparation_key(stream)
    family=key["family"]
    if family=="synthetic":
        return make_synthetic(stream)
    if family=="gaussian":
        return load_gaussian(stream)
    if family=="mnist":
        return load_mnist(stream,root,download=download)
    if family=="cifar10":
        return load_cifar10(stream,root,download=download)
    raise ValueError("Dataset family not implemented")


def prepare_plan_datasets(
    plan_path: str | Path, *,data_root: str | Path="data",
    output: str | Path,download:bool=True,
) -> dict:
    """Create a source+plan-bound receipt, no learning or evaluation leakage."""
    plan=Path(plan_path).resolve()
    target=Path(output)
    if target.exists():
        raise FileExistsError(f"Dataset preparation receipt exists: {target}")
    if not isinstance(download,bool):
        raise ValueError("download must be boolean")
    jobs=read_plan(plan)
    if not jobs:
        raise ValueError("Dataset preparation cannot use an empty plan")
    groups={}
    membership=defaultdict(list)
    for index,job in enumerate(jobs):
        job.validate()
        desc=dataset_preparation_key(job.stream)
        key=_digest(desc)
        membership[key].append(index)
        if key not in groups:
            groups[key]=(desc,job.stream)
        elif groups[key][0]!=desc:
            raise AssertionError("Dataset split key collision")
    root=Path(data_root).resolve()
    root.mkdir(parents=True,exist_ok=True)
    results=[]
    for key,(desc,stream) in sorted(groups.items()):
        train,validation,test=_load_dataset(stream,root,download=download)
        expected=expected_dataset_split_counts(stream)
        observed={"train":len(train[1]),
                  "validation":len(validation[1]),
                  "test":len(test[1])}
        if observed!=expected:
            raise ValueError(
                f"Source dataset split cardinalities disagree with protocol: "
                f"{desc['family']} observed={observed}, expected={expected}")
        if any(len(x)!=len(y) for x,y in (train,validation,test)):
            # Each dataset is (images,labels); check both tensor dimensions.
            raise ValueError("Images and labels have inconsistent split sizes")
        fingerprints=dataset_fingerprints(train,validation,test)
        results.append({
            "dataset_group_sha256":key,
            "dataset":desc,
            "train_examples":observed["train"],
            "validation_examples":observed["validation"],
            "test_examples":observed["test"],
            "dataset_fingerprints":fingerprints,
            "planned_job_indices":membership[key],
        })
    receipt={
        "schema":"drift-bgd-dataset-preparation-v1",
        "plan_sha256":hashlib.sha256(plan.read_bytes()).hexdigest(),
        "plan_path":str(plan),
        "source_fingerprint":source_fingerprint(),
        "data_root":str(root),
        "download_enabled":download,
        "plan_job_count":len(jobs),
        "prepared_group_count":len(results),
        "prepared_groups":results,
        "complete":True,
        "important_caveat":(
            "Receipt proves dataset bytes at preparation time. Workers "
            "independently recompute dataset hashes at training time; "
            "this report does not lock the filesystem or model training"),
    }
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open("x",encoding="utf-8") as stream:
        stream.write(json.dumps(receipt,sort_keys=True,indent=2,
                                allow_nan=False)+"\n")
    return receipt


def verify_dataset_preparation(
    plan_path: str | Path,receipt_path: str | Path, *,
    data_root: str | Path="data"
) -> dict:
    """Check complete, source-matched plan coverage; does not rehash data."""
    plan=Path(plan_path).resolve()
    receipt_file=Path(receipt_path)
    raw=receipt_file.read_bytes()
    receipt=json.loads(raw)
    if (receipt.get("schema")!="drift-bgd-dataset-preparation-v1" or
            receipt.get("complete") is not True or
            receipt.get("plan_sha256")!=hashlib.sha256(plan.read_bytes()).hexdigest()
            or receipt.get("source_fingerprint")!=source_fingerprint()
            or receipt.get("data_root")!=str(Path(data_root).resolve())):
        raise ValueError("Dataset preparation evidence is stale or mismatched")
    jobs=read_plan(plan)
    if not jobs or len(jobs)!=receipt.get("plan_job_count"):
        raise ValueError("Dataset receipt job count is inconsistent")
    expected=defaultdict(set)
    for index,job in enumerate(jobs):
        expected[_digest(dataset_preparation_key(job.stream))].add(index)
    observed={}
    for group in receipt.get("prepared_groups",[]):
        key=group.get("dataset_group_sha256")
        if key in observed or key not in expected:
            raise ValueError("Duplicate or unknown dataset-preparation group")
        indices=group.get("planned_job_indices")
        if (not isinstance(indices,list) or
                any(type(x) is not int for x in indices) or
                set(indices)!=expected[key] or len(indices)!=len(set(indices))):
            raise ValueError("Incomplete or duplicated dataset-preparation job coverage")
        if group.get("dataset")!=dataset_preparation_key(
                jobs[indices[0]].stream):
            raise ValueError("Dataset preparation group metadata mismatch")
        expected_counts=expected_dataset_split_counts(
            jobs[indices[0]].stream)
        if any(group.get(name+"_examples")!=size
               for name,size in expected_counts.items()):
            raise ValueError("Dataset preparation split cardinality mismatch")
        fingerprints=group.get("dataset_fingerprints")
        if (not isinstance(fingerprints,dict) or
                set(fingerprints)!={"train","validation","test"} or
                any(not isinstance(v,str) or len(v)!=64 or
                    any(ch not in "0123456789abcdef" for ch in v)
                    for v in fingerprints.values())):
            raise ValueError("Invalid prepared dataset byte fingerprints")
        observed[key]=indices
    if set(observed)!=set(expected) or len(observed)!=receipt.get("prepared_group_count"):
        raise ValueError("Missing frozen dataset group preparation")
    return {
        "valid":True,
        "plan_sha256":receipt["plan_sha256"],
        "dataset_receipt_sha256":hashlib.sha256(raw).hexdigest(),
        "prepared_groups":len(observed),
        "planned_jobs":len(jobs),
    }
