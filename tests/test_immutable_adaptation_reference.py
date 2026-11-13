"""An adaptation target artifact is immutable and atomically published."""
from pathlib import Path
import pytest
from drift_aware_bgd.frozen_artifacts import write_or_revalidate

def test_adaptation_reference_freeze_is_no_clobber(tmp_path):
    output=tmp_path/"frozen_targets.json"
    def emit(text):
        def producer(candidate):
            Path(candidate).write_text(text)
            return {"kind":"adaptation_targets"}
        return producer
    write_or_revalidate(emit('{"targets":{"0":0.8}}\n'),
                        str(output),reuse_if_valid=True)
    assert output.read_text()=='{"targets":{"0":0.8}}\n'
    report=write_or_revalidate(emit('{"targets":{"0":0.8}}\n'),
                               str(output),reuse_if_valid=True)
    assert report["reused_byte_identical"]
    with pytest.raises(ValueError,match="differs"):
        write_or_revalidate(emit('{"targets":{"0":0.4}}\n'),
                            str(output),reuse_if_valid=True)
    assert output.read_text()=='{"targets":{"0":0.8}}\n'
