import json
import numpy as np
import torch
import pytest
from scipy.io import savemat
from mssnet.data import DatasetConfig, load_scene
from mssnet.physics import A, At, shift, shift_back
from mssnet.cli import main


def test_data(tmp_path):
    x = np.ones((64,64,28), dtype=np.float32)
    for name,key,value in [('scene1','img',x),('scene1_gap','scene1',x),('mask_3d_shift','mask_3d_shift',np.ones((64,118,28)))]:
        savemat(tmp_path/(name+'.mat'), {key:value})
    cfg = tmp_path/'dataset.json'
    cfg.write_text(json.dumps({'root':'.','scenes':['scene1']}))
    assert load_scene(DatasetConfig.read(cfg),'scene1')[0].shape == x.shape
    assert main(['--dataset',str(cfg),'--validate-only']) == 0


def test_physics():
    rng = np.random.default_rng(12)
    x = rng.random((5,7,3)); mask = rng.random((5,11,3)); y = rng.random((5,11))
    np.testing.assert_allclose(shift_back(shift(x,2),2),x)
    np.testing.assert_allclose(np.sum(A(shift(x,2),mask)*y), np.sum(shift(x,2)*At(y,mask)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Native Mamba requires CUDA")
def test_model():
    from mssnet.models import MSSNet
    model = MSSNet(input_channels=28, output_channels=7, guide_channels=7, features_channels=8).cuda()
    x = model(torch.randn(1, 7, 64, 64, device="cuda"), torch.randn(1, 28, 2, 2, device="cuda"))
    assert x.shape == (1, 7, 64, 64)
    (x.square().mean() + model.pce.auxiliary_loss).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
