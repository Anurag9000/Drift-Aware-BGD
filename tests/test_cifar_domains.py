"""CIFAR source transforms are label-preserving and deterministic."""
from dataclasses import replace
import pytest
import torch
from drift_aware_bgd.config import RunConfig,StreamConfig,ModelConfig
from drift_aware_bgd.data import DomainTransformer,TaskFreeStream,build_eval_sets
from drift_aware_bgd.models import CIFARSmallCNN
from drift_aware_bgd.training import train_run
from drift_aware_bgd.experiments import validate_run


def _cfg(corruption="brightness"):
    return StreamConfig(name="cifar10",num_domains=2,total_steps=6,
        batch_size=4,transition_steps=2,validation_size=20,
        max_eval_examples=10,cifar_corruption=corruption)


@pytest.mark.parametrize("method",[
    "brightness","contrast","blur","color_shift","fixed_noise","none"])
def test_transform_is_repeatable_and_preserves_image_shape(method):
    cfg=_cfg(method)
    x=torch.randint(0,256,(12,32,32,3),dtype=torch.uint8)
    a=DomainTransformer(cfg)
    b=DomainTransformer(cfg)
    assert torch.equal(a(x,1),b(x,1))
    assert a(x,1).shape==(12,3,32,32)
    assert a(x,1).dtype==torch.float32
    assert torch.all((a(x,1)>=0)&(a(x,1)<=1))
    assert torch.equal(a(x,0),x.permute(0,3,1,2).float()/255.)


def test_cnn_forward_shared_ten_outputs():
    model=CIFARSmallCNN(ModelConfig(input_dim=3072,backbone="small_cnn"))
    assert model(torch.rand(2,3,32,32)).shape==(2,10)


def test_cifar_pipeline_with_offline_dataset_fixture(monkeypatch,tmp_path):
    from drift_aware_bgd import training
    rng=torch.Generator().manual_seed(99)
    def mock_cifar(cfg,root="data",*,download=True):
        def sample(n):
            images=torch.randint(0,256,(n,32,32,3),
                                 dtype=torch.uint8,generator=rng)
            y=(torch.arange(n)%10).long()
            return images,y
        return (sample(50_000-cfg.validation_size),
                sample(cfg.validation_size),sample(10_000))
    monkeypatch.setattr(training,"load_cifar10",mock_cifar)
    base=RunConfig()
    cfg=replace(base,model=replace(base.model,input_dim=3072,backbone="small_cnn"),
                stream=_cfg(),bgd=replace(base.bgd,mc_samples=1,prediction_samples=1),
                detector=replace(base.detector,warmup_steps=2),device="cpu",
                output_dir=str(tmp_path/"cifar"),
                checkpoint_interval=3,evaluation_interval=3)
    report=train_run(cfg)
    assert report["status"]=="completed"
    audit=validate_run(cfg.output_dir)
    assert audit["valid"],audit


def test_invalid_cifar_architecture_is_rejected():
    base=RunConfig()
    with pytest.raises(ValueError):
        replace(base,stream=_cfg()).validate()
    with pytest.raises(ValueError):
        replace(base,model=replace(base.model,input_dim=3072,backbone="small_cnn"),
                stream=_cfg(),bgd=replace(base.bgd,optimizer="foo_vb")).validate()
