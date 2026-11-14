from dataclasses import replace
from drift_aware_bgd.config import DetectorConfig
from drift_aware_bgd.proposal_detector import ThreeSignalCUSUM


def _cfg(instantaneous=False):
    cal={k:{"median":0.,"mad":1.,"scale_floor":1e-6}
         for k in ("surprise","kl","conflict")}
    return DetectorConfig(mode="proposal_cusum",enabled=True,
        calibration=cal,cusum_weights=(1.,0.,0.),
        warmup_steps=0,cusum_low=0.,cusum_high=1.,
        cusum_max=10.,cusum_kappa=.05,
        cusum_instantaneous=instantaneous)


def test_instantaneous_evidence_resets_without_persistence():
    persistent=ThreeSignalCUSUM(_cfg())
    instant=ThreeSignalCUSUM(_cfg(True))
    assert persistent.observe(3.).alarm
    assert instant.observe(3.).alarm
    assert persistent.observe(0.).active
    assert not instant.observe(0.).active
    assert instant.cusum==0


def test_detector_variants_remain_checkpoint_replayable():
    instant=ThreeSignalCUSUM(_cfg(True))
    instant.observe(3.)
    state=instant.state_dict()
    restored=ThreeSignalCUSUM(_cfg(True))
    restored.load_state_dict(state)
    assert restored.state_dict()==state
    assert restored.observe(0.).active is False


def test_persistence_setting_changes_scientific_configuration_identity():
    from drift_aware_bgd.config import RunConfig
    from dataclasses import replace
    base=RunConfig()
    instant=replace(base,detector=replace(base.detector,cusum_instantaneous=True))
    assert instant.digest()!=base.digest()
