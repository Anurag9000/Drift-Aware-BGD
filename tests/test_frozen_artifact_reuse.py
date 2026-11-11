"""Re-derive frozen scientific evidence without silent mutation."""
from pathlib import Path
import json
import pytest
from drift_aware_bgd.frozen_artifacts import write_or_revalidate


def producer(body: dict):
    def write(path: str):
        file=Path(path)
        file.parent.mkdir(parents=True,exist_ok=True)
        with file.open("x") as stream:
            stream.write(json.dumps(body,sort_keys=True,indent=2)+"\n")
        return dict(body)
    return write


def test_first_write_then_byte_identical_reuse(tmp_path):
    path=str(tmp_path/"frozen.json")
    value={"calibration":"same", "runs": [9701,9703,9704]}
    first=write_or_revalidate(producer(value),path)
    before=Path(path).read_bytes()
    second=write_or_revalidate(producer(value),path,reuse_if_valid=True)
    assert first==value
    assert second["reused_byte_identical"] is True
    assert Path(path).read_bytes()==before


def test_reusing_modified_source_or_parameters_is_rejected(tmp_path):
    path=str(tmp_path/"frozen.json")
    write_or_revalidate(producer({"checksum":"first"}),path)
    prior=Path(path).read_bytes()
    with pytest.raises(ValueError,match="differs from current"):
        write_or_revalidate(producer({"checksum":"changed"}),path,
                            reuse_if_valid=True)
    assert Path(path).read_bytes()==prior


def test_reuse_requires_explicit_opt_in(tmp_path):
    path=str(tmp_path/"frozen.json")
    write_or_revalidate(producer({"status":"passed"}),path)
    with pytest.raises(FileExistsError,match="Refusing to overwrite"):
        write_or_revalidate(producer({"status":"passed"}),path)


def test_existing_directory_is_not_a_frozen_file(tmp_path):
    with pytest.raises(ValueError,match="not a file"):
        write_or_revalidate(producer({}),str(tmp_path),reuse_if_valid=True)


def test_rederived_document_must_actually_exist(tmp_path):
    path=str(tmp_path/"frozen.json")
    write_or_revalidate(producer({"a":1}),path)
    with pytest.raises(RuntimeError,match="did not create"):
        write_or_revalidate(lambda unused: {"a":1},path,reuse_if_valid=True)


def test_missing_existing_file_still_fails_closed_on_producer_exception(tmp_path):
    def fails(path):
        raise RuntimeError("upstream trace integrity failed")
    with pytest.raises(RuntimeError,match="upstream trace integrity"):
        write_or_revalidate(fails,str(tmp_path/"not_created.json"),
                            reuse_if_valid=True)
    assert not (tmp_path/"not_created.json").exists()



def test_first_publication_is_atomic_on_partial_producer_failure(tmp_path):
    destination=tmp_path/"nested"/"frozen.json"
    def writes_then_fails(path):
        Path(path).write_text('{"incomplete":')
        raise RuntimeError("Unexpected calibration exception")
    with pytest.raises(RuntimeError,match="calibration exception"):
        write_or_revalidate(writes_then_fails,str(destination))
    assert not destination.exists()
    assert destination.parent.exists()
    assert not list(destination.parent.glob(".drift_bgd_atomic_freeze_*"))


def test_first_publication_rejects_missing_producer_output(tmp_path):
    destination=tmp_path/"new.json"
    with pytest.raises(RuntimeError,match="did not create"):
        write_or_revalidate(lambda _: {"x":1},str(destination))
    assert not destination.exists()
