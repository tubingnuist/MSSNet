import json
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest
from dataclasses import replace

import numpy as np
import torch
from torch import nn
from scipy.io import savemat, loadmat

from mssnet.config import ReconstructionConfig
from mssnet.data import Scene, load_array
from mssnet.operators import DDCASSIOperator
from mssnet.reconstruction import reconstruct
from mssnet.models.network import MSSNet, transfer_parameters
from mssnet.subspace import adaptive_swop_svd
from mssnet.metrics import evaluate
from mssnet.noise import add_measurement_noise
from mssnet.cli import parser, run


class FakeMamba(nn.Module):
    def __init__(self, d_model, d_state=32, **kwargs):
        super().__init__()
        self.d_state=d_state
        self.proj=nn.Linear(d_model,d_model)
    def forward(self,x):
        return self.proj(x)


class TestMSSNet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.rng=np.random.default_rng(13)

    def config(self, **kwargs):
        defaults=dict(stages=2,ranks=(2,3),budgets=(2,2),features=8,early_stop=False,log_every=100)
        defaults.update(kwargs)
        return ReconstructionConfig(**defaults)

    def scene(self, shape=(33,35,4), reference=True):
        x=self.rng.random(shape)
        mask=self.rng.random(shape)
        op=DDCASSIOperator(mask,shape)
        y=op.forward_numpy(x)
        return Scene('demo',y,op,initial=x*.8,reference=x if reference else None)

    def test_default_schedules(self):
        root=Path(__file__).parents[1]
        c=ReconstructionConfig.from_json(root/'configs/dd15.json')
        self.assertEqual(c, ReconstructionConfig())
        self.assertEqual(c.stages,15); self.assertEqual(c.ranks[-1],16)
        self.assertEqual(sum(c.budgets),23400); self.assertEqual(c.lr,.005); self.assertEqual(c.d_state,32)
        extended=ReconstructionConfig.from_json(root/'configs/dd18.json')
        self.assertEqual(extended.stages,18); self.assertEqual(sum(extended.budgets),28800)
        self.assertEqual(extended.ranks[:15],c.ranks); self.assertEqual(extended.budgets[:15],c.budgets)

    def test_config_validation(self):
        with self.assertRaises(ValueError): self.config(stages=3)
        with self.assertRaises(ValueError): self.config(ranks=(3,2))

    def test_operator_adjoint_dd(self):
        scene=self.scene()
        op=scene.operator; x=scene.reference
        y=self.rng.normal(size=op.measurement_shape)
        a=op.forward_numpy(x); at=op.adjoint_numpy(y)
        np.testing.assert_allclose(np.sum(a*y),np.sum(x*at),rtol=1e-10,atol=1e-10)
        xt=torch.tensor(x.transpose(2,0,1)[None],dtype=torch.float32,requires_grad=True)
        yt=torch.tensor(y[None],dtype=torch.float32)
        output=op(xt)
        np.testing.assert_allclose(output.detach().numpy()[0],a,rtol=1e-5,atol=1e-5)
        (output*yt).sum().backward()
        torch.testing.assert_close(xt.grad,op.adjoint(yt))

    def test_mask_validation(self):
        shape=(33,35,4)
        for invalid in (np.ones(shape[:2]),np.ones(shape),np.ones((33,41,4)),np.full(shape,2.0)):
            with self.assertRaises(ValueError): DDCASSIOperator(invalid,shape)

    def test_aperture_conversion(self):
        from mssnet.masks import effective_mask_from_aperture
        a=self.rng.integers(0,2,(8,14))
        m=effective_mask_from_aperture(a,8,[0,2,6])
        np.testing.assert_array_equal(m[...,1],a[:,2:10])
        with self.assertRaises(ValueError): effective_mask_from_aperture(a,8,[7])

    def test_full_size_dd_operator(self):
        shape=(512,512,31)
        x=self.rng.random(shape,dtype=np.float32)
        mask=self.rng.integers(0,2,shape,dtype=np.uint8)
        op=DDCASSIOperator(mask,shape)
        expected=np.sum(x*mask,axis=-1)
        np.testing.assert_allclose(op.forward_numpy(x),expected,rtol=1e-6,atol=1e-6)
        self.assertEqual(expected.shape,(512,512))
        y=torch.as_tensor(expected[None])
        self.assertEqual(op.adjoint(y).shape,(1,31,512,512))
        np.testing.assert_allclose(op.forward_numpy(op.adjoint_numpy(expected)),expected*np.sum(mask**2,axis=-1),rtol=1e-6,atol=1e-5)

    def test_subspace(self):
        x=np.ones((17,19,4),dtype=np.float64)
        recovered=adaptive_swop_svd(x)
        np.testing.assert_allclose(recovered,x,atol=2e-5)

    def test_external_initializer_required(self):
        s=self.scene(); s.initial=None
        with self.assertRaisesRegex(ValueError, 'external GAP-TV'):
            reconstruct(s,self.config(),'cpu',mamba_factory=FakeMamba)

    def test_odd_image_network_and_gradients(self):
        model=MSSNet(4,2,2,features=8,mamba_factory=FakeMamba)
        g=torch.randn(1,2,65,67); n=torch.randn(1,4,3,3)
        z=model(g,n); self.assertEqual(z.shape,(1,2,65,67))
        self.assertEqual(model.dsm.mamba_fwd.d_state,32)
        (z.square().mean()+model.pce.auxiliary_loss).backward()
        for parameter in (model.pce.detail_projection.weight,model.pce.spatial_gate.weight,model.dsm.mamba_fwd.proj.weight,model.fusion[-1].spatial_map[0].weight):
            self.assertIsNotNone(parameter.grad); self.assertTrue(torch.isfinite(parameter.grad).all()); self.assertGreater(float(parameter.grad.abs().sum()),0)

    def test_cave_512_network(self):
        model=MSSNet(31,7,7,features=4,mamba_factory=FakeMamba).eval()
        with torch.no_grad(): z=model(torch.randn(1,7,512,512),torch.randn(1,31,16,16))
        self.assertEqual(z.shape,(1,7,512,512)); self.assertTrue(torch.isfinite(z).all())

    def test_parameter_transfer(self):
        a=MSSNet(4,2,2,features=8,mamba_factory=FakeMamba)
        b=MSSNet(4,3,3,features=8,mamba_factory=FakeMamba)
        transfer_parameters(a,b)
        torch.testing.assert_close(a.guide_stem[0].weight,b.guide_stem[0].weight[:,:2])
        torch.testing.assert_close(a.output.weight,b.output.weight[:2]); torch.testing.assert_close(a.dsm.out_proj.weight,b.dsm.out_proj.weight)

    def test_paper_end_to_end_no_reference(self):
        s=self.scene(reference=False); records=[]
        r=reconstruct(s,self.config(),device='cpu',callback=lambda info,x:records.append((info,x)),mamba_factory=FakeMamba)
        self.assertEqual(r.reconstruction.shape,s.operator.shape)
        self.assertEqual(len(records),2); self.assertEqual(r.stages[-1].rank,3)
        self.assertEqual(r.stages[-1].guide_channels,3)
        np.testing.assert_array_equal(r.reconstruction,records[-1][1])
        np.testing.assert_allclose(r.coefficients@r.basis.T,r.reconstruction,atol=1e-5)
        self.assertTrue(np.isfinite(r.reconstruction).all())

    def test_reference_does_not_change_reconstruction(self):
        s=self.scene(); c=self.config()
        a=reconstruct(s,c,'cpu',mamba_factory=FakeMamba).reconstruction
        s.reference=np.zeros(s.operator.shape)
        b=reconstruct(s,c,'cpu',mamba_factory=FakeMamba).reconstruction
        np.testing.assert_array_equal(a,b)

    def test_early_stop(self):
        s=self.scene(); cfg=self.config(stages=1,ranks=(2,),budgets=(5,),early_stop=True,tolerance=1e10,patience=1)
        r=reconstruct(s,cfg,'cpu',mamba_factory=FakeMamba)
        self.assertEqual(r.stages[0].updates,2); self.assertTrue(r.stages[0].stopped_early)

    def test_io_and_cli(self):
        s=self.scene(); cfg=self.config(stages=1,ranks=(2,),budgets=(1,))
        module=types.ModuleType('mamba_ssm'); module.Mamba=FakeMamba
        old=sys.modules.get('mamba_ssm'); sys.modules['mamba_ssm']=module
        try:
            with tempfile.TemporaryDirectory() as d:
                root=Path(d); savemat(root/'ref.mat',{'img':s.reference}); savemat(root/'mask.mat',{'mask':s.operator.mask_numpy}); savemat(root/'init.mat',{'coarse':s.initial}); savemat(root/'y.mat',{'y':s.measurement}); (root/'cfg.json').write_text(json.dumps(cfg.as_dict()))
                base=['--config',str(root/'cfg.json'),'--mask',str(root/'mask.mat'),'--mask-key','mask','--initial',str(root/'init.mat'),'--initial-key','coarse','--device','cpu']
                run(parser().parse_args(base+['--reference',str(root/'ref.mat'),'--output-dir',str(root/'sim'),'--save-model','--save-stages','--save-tiff']))
                self.assertEqual(loadmat(root/'sim/scene1/reconstruction.mat')['recon'].shape,s.operator.shape)
                self.assertTrue((root/'sim/scene1/model_state.pt').exists()); self.assertTrue((root/'sim/scene1/stages.csv').exists()); self.assertTrue((root/'sim/scene1/reconstruction.tif').exists())
                run(parser().parse_args(base+['--mode','real','--measurement',str(root/'y.mat'),'--measurement-key','y','--output-dir',str(root/'real')]))
                info=json.loads((root/'real/scene1/summary.json').read_text()); self.assertNotIn('psnr_db',info['final']); self.assertEqual(info['selection'],'final_stage')
                with self.assertRaisesRegex(ValueError, 'Provide --initial'):
                    run(parser().parse_args(['--mask',str(root/'mask.mat'),'--reference',str(root/'ref.mat'),'--validate-only']))
                with self.assertRaisesRegex(ValueError, 'Simulation requires'):
                    run(parser().parse_args(base+['--validate-only']))
                self.assertEqual(load_array(root/'ref.mat','img').shape,s.operator.shape)
        finally:
            if old is None: sys.modules.pop('mamba_ssm',None)
            else: sys.modules['mamba_ssm']=old

    def test_explicit_batch_paths(self):
        s=self.scene(); cfg=self.config(stages=1,ranks=(2,),budgets=(1,))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); cubes=root/'arbitrary cubes'; estimates=root/'arbitrary estimates'
            cubes.mkdir(); estimates.mkdir()
            for name in ('a','b'):
                savemat(cubes/f'cube_{name}.mat',{'img':s.reference})
                savemat(estimates/f'prior_{name}.mat',{'coarse':s.initial})
            savemat(root/'mask.mat',{'mask':s.operator.mask_numpy})
            (root/'cfg.json').write_text(json.dumps(cfg.as_dict()))
            args=parser().parse_args(['--config',str(root/'cfg.json'),'--mask',str(root/'mask.mat'),
                '--data-dir',str(cubes),'--initial-dir',str(estimates),'--scene-pattern','cube_{scene}.mat',
                '--initial-pattern','prior_{scene}.mat','--scenes','a','b','--validate-only'])
            run(args)
            (estimates/'prior_b.mat').unlink()
            with self.assertRaises(FileNotFoundError): run(args)
            defaults=parser().parse_args(['--mask',str(root/'mask.mat')])
            self.assertIsNone(defaults.data_dir); self.assertIsNone(defaults.initial_dir)

    def test_noise(self):
        y=np.ones((32,64));
        for kind in ("gaussian", "poisson", "read"):
            a=add_measurement_noise(y,kind,seed=8888); b=add_measurement_noise(y,kind,seed=8888)
            np.testing.assert_array_equal(a,b); self.assertTrue(np.isfinite(a).all()); self.assertFalse(np.array_equal(y,a))

    def test_metrics(self):
        x=self.rng.random((9,11,3)); scores=evaluate(x,x)
        self.assertGreater(scores['psnr_db'],100); self.assertAlmostEqual(scores['ssim'],1.0); self.assertAlmostEqual(scores['ergas'],0.0)


if __name__=='__main__': unittest.main()
