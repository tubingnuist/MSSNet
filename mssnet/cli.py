import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import json
import logging
from pathlib import Path
import re

import numpy as np
import torch
from scipy.io import savemat

from .config import ReconstructionConfig
from .data import Scene, load_array
from .operators import DDCASSIOperator
from .metrics import evaluate
from .noise import add_measurement_noise
from .reconstruction import reconstruct

LOG = logging.getLogger(__name__)


def parser():
    p = argparse.ArgumentParser(description='MSSNet dual-disperser CASSI reconstruction')
    p.add_argument('--config', type=Path, default=None, help='JSON configuration; default is DD-CASSI 15-stage paper configuration')
    p.add_argument('--mode', choices=['simulated', 'real'], default='simulated')
    p.add_argument('--mask', type=Path, required=True)
    p.add_argument('--mask-key', default=None)
    p.add_argument('--array-layout', choices=['hwc','chw'], default='hwc', help='Default cube layout')
    p.add_argument('--reference-layout', choices=['hwc','chw'], default=None)
    p.add_argument('--initial-layout', choices=['hwc','chw'], default=None)
    p.add_argument('--mask-array-layout', choices=['hwc','chw'], default=None)
    p.add_argument('--data-dir', type=Path, help='Directory containing reference cubes for batch simulation')
    p.add_argument('--initial-dir', type=Path, help='Directory containing externally prepared GAP-TV estimates')
    p.add_argument('--scenes', nargs='+', default=['scene1'])
    p.add_argument('--scene-pattern', default='{scene}.mat')
    p.add_argument('--initial-pattern', default='{scene}_gap.mat')
    p.add_argument('--reference', type=Path, help='Single reference cube (simulation or optional real-data evaluation)')
    p.add_argument('--reference-key', default=None, help='MAT variable name; inferred for files with one variable')
    p.add_argument('--initial', type=Path, help='Single external GAP-TV estimate')
    p.add_argument('--initial-key', default=None, help='MAT variable name; inferred for files with one variable')
    p.add_argument('--measurement', type=Path, help='Acquired measurement in real mode')
    p.add_argument('--measurement-key', default=None)
    p.add_argument('--shape', nargs=3, type=int, metavar=('H','W','C'), help='Optional expected cube shape; otherwise inferred from effective mask')
    p.add_argument('--normalization', choices=['max','none'], default='none', help='Simulation reference normalization; real measurement never rescaled')
    p.add_argument('--noise', choices=['none','gaussian','poisson','read'], default='none', help='Synthetic measurement noise; simulated mode only')
    p.add_argument('--noise-seed', type=int, default=8888)
    p.add_argument('--snr-db', type=float, default=30.0)
    p.add_argument('--poisson-peak', type=float, default=1000.0)
    p.add_argument('--read-ratio', type=float, default=0.005)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--output-dir', type=Path, default=None)
    p.add_argument('--save-stages', action='store_true')
    p.add_argument('--save-model', action='store_true')
    p.add_argument('--save-tiff', action='store_true', help='Export final cube as C x H x W TIFF')
    p.add_argument('--validate-only', action='store_true', help='Validate files, dimensions and rank schedule without training')
    p.add_argument('--overwrite', action='store_true')
    return p


def _json(path, value):
    def clean(v):
        if isinstance(v, dict): return {k:clean(x) for k,x in v.items()}
        if isinstance(v, (list,tuple)): return [clean(x) for x in v]
        if isinstance(v, (float,np.floating)) and not np.isfinite(v): return None
        return v
    path.write_text(json.dumps(clean(value), indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def _scene(args, name, mask):
    ref_path = args.reference
    if args.mode == 'simulated' and ref_path is None:
        if args.data_dir is None:
            raise ValueError('Simulation requires --reference or --data-dir.')
        ref_path = args.data_dir.expanduser()/args.scene_pattern.format(scene=name)
    ref = load_array(ref_path, args.reference_key, args.reference_layout or args.array_layout) if ref_path is not None else None
    init_path = args.initial
    if init_path is None and args.initial_dir is not None:
        init_path = args.initial_dir.expanduser()/args.initial_pattern.format(scene=name)
    if init_path is None:
        raise ValueError(f'{name}: provide an external GAP-TV estimate via --initial or --initial-dir. See docs/GAP_TV.md.')
    initial = load_array(init_path, args.initial_key, args.initial_layout or args.array_layout)
    if args.mode == 'simulated':
        if ref is None or ref.ndim != 3: raise ValueError('Simulation requires an HWC reference cube')
        if args.normalization == 'max':
            maximum = float(ref.max())
            if maximum <= 0: raise ValueError('Cannot normalize nonpositive reference maximum')
            ref = ref/maximum
            if initial is not None:
                LOG.warning('%s: supplied GAP-TV estimate must already match the max-normalized simulation measurement.', name)
        if ref.min() < 0 or ref.max() > 1:
            raise ValueError(f'{name}: reference must be normalized to [0,1]; use --normalization max if appropriate')
        shape = ref.shape
    else:
        if args.measurement is None: raise ValueError('Real mode requires --measurement')
        shape = tuple(args.shape) if args.shape else mask.shape
    if args.shape and tuple(args.shape) != tuple(shape):
        raise ValueError(f'{name}: supplied shape does not match reference')
    operator = DDCASSIOperator(mask, shape)
    if args.mode == 'simulated':
        y = add_measurement_noise(operator.forward_numpy(ref), args.noise, seed=args.noise_seed,
                                  snr_db=args.snr_db, poisson_peak=args.poisson_peak, read_ratio=args.read_ratio)
        if args.noise != 'none' and initial is not None:
            LOG.warning('%s: verify the supplied initial estimate was generated from this same noisy measurement.', name)
    else:
        if args.noise != 'none': raise ValueError('Synthetic noise is not applied to real measurements.')
        if ref is not None and (ref.min() < 0 or ref.max() > 1):
            raise ValueError('Evaluation reference must be normalized to [0,1].')
        y = load_array(args.measurement, args.measurement_key)
    return Scene(name, y, operator, initial, ref).validate()


def run(args):
    if args.reference is not None and args.data_dir is not None:
        raise ValueError('Choose --reference or --data-dir, not both.')
    if args.initial is not None and args.initial_dir is not None:
        raise ValueError('Choose --initial or --initial-dir, not both.')
    if args.initial is None and args.initial_dir is None:
        raise ValueError('Provide --initial or --initial-dir. See docs/GAP_TV.md.')
    if args.mode == 'simulated' and args.reference is None and args.data_dir is None:
        raise ValueError('Simulation requires --reference or --data-dir.')
    if args.mode == 'real' and args.data_dir is not None:
        raise ValueError('Use --reference for optional real-measurement evaluation.')
    cfg = ReconstructionConfig.from_json(args.config.expanduser()) if args.config else ReconstructionConfig()
    if len(args.scenes)>1 and (args.mode=='real' or args.reference or args.initial):
        raise ValueError('Single-file inputs require exactly one scene name')
    if len(set(args.scenes)) != len(args.scenes): raise ValueError('Scene names must be unique')
    if any(not re.fullmatch(r'[A-Za-z0-9_-]+',s) for s in args.scenes): raise ValueError('Use safe alphanumeric scene names')
    mask = load_array(args.mask, args.mask_key, args.mask_array_layout or args.array_layout)
    if mask.ndim != 3:
        raise ValueError('Supply an effective HWC DD mask; use prepare_mask.py for a raw extended aperture.')
    LOG.info('DD mask shape=%s, mean transmission=%.4f, binary=%s', mask.shape, mask.mean(), bool(np.all((mask==0)|(mask==1))))
    if args.validate_only:
        for name in args.scenes:
            scene = _scene(args,name,mask)
            h,w,c = scene.operator.shape
            if max(cfg.ranks) > min(c,h*w) or min(h,w)<cfg.patch_size:
                raise ValueError(f'{name}: rank/patch schedule incompatible with cube shape')
            LOG.info('VALID %s: cube=%s measurement=%s initializer=%s',name,scene.operator.shape,scene.operator.measurement_shape,'external')
        return
    root = (args.output_dir or Path('results')/('dd_cassi_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any((root/name).exists() and not args.overwrite for name in args.scenes):
        raise FileExistsError('Scene output already exists; choose a new output directory or --overwrite')
    _json(root/'config.json',cfg.as_dict())
    import hashlib
    _json(root/'mask_info.json', {'shape':list(mask.shape), 'mean_transmission':float(mask.mean()), 'binary':bool(np.all((mask==0)|(mask==1))), 'source_sha256':hashlib.sha256(args.mask.expanduser().read_bytes()).hexdigest()})
    _json(root/'run_arguments.json',{k:str(v.resolve()) if isinstance(v,Path) else v for k,v in vars(args).items()})
    summary = []
    for name in args.scenes:
        scene = _scene(args,name,mask)
        out = root/name
        if out.exists() and args.overwrite:
            import shutil
            shutil.rmtree(out)
        out.mkdir(parents=True,exist_ok=True)
        savemat(out/'measurement.mat', {'measurement':scene.measurement.astype(np.float32)})
        rows = []
        def completed(stage, x):
            row = asdict(stage)
            if scene.reference is not None:
                row.update(evaluate(scene.reference,x))
            rows.append(row)
            with (out/'stages.csv').open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
            if args.save_stages:
                savemat(out/f'stage_{stage.stage:02d}.mat',{'recon':x.astype(np.float32)})
            LOG.info('%s stage %02d/%02d rank=%d residual=%.6g%s',name,stage.stage,cfg.stages,stage.rank,stage.relative_residual,
                     f' PSNR={row["psnr_db"]:.3f} dB' if 'psnr_db' in row else '')
        result = reconstruct(scene,cfg,args.device,completed)
        savemat(out/'reconstruction.mat',{'recon':result.reconstruction.astype(np.float32),
                 'basis':result.basis.astype(np.float32),'coefficients':result.coefficients.astype(np.float32)})
        if args.save_tiff:
            import tifffile
            tifffile.imwrite(out/'reconstruction.tif',result.reconstruction.transpose(2,0,1).astype(np.float32),photometric='minisblack',metadata={'axes':'CYX'})
        if args.save_model:
            torch.save({'state_dict':result.model.state_dict(),'config':cfg.as_dict(),
                        'input_channels':scene.operator.shape[-1], 'guide_channels':result.stages[-1].guide_channels,
                        'rank':result.stages[-1].rank},out/'model_state.pt')
        info={'scene':name,'shape':list(scene.operator.shape),'measurement_shape':list(scene.operator.measurement_shape),
              'architecture':'dd','stages':len(rows),'total_updates':sum(r['updates'] for r in rows),
              'elapsed_seconds':result.elapsed_seconds,'final':rows[-1], 'selection':'final_stage'}
        if scene.reference is not None:
            best=max(rows,key=lambda r:r['psnr_db'])
            info['diagnostic_best_psnr_db']=best['psnr_db']; info['diagnostic_best_stage']=best['stage']
        _json(out/'summary.json',info); summary.append(info)
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig,ax=plt.subplots(figsize=(7,4)); ax.plot([r['stage'] for r in rows],[r.get('psnr_db',r['relative_residual']) for r in rows],marker='o'); ax.set(xlabel='Stage',ylabel='PSNR (dB)' if scene.reference is not None else 'Relative measurement residual'); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(out/'convergence.png',dpi=150); plt.close(fig)
            band=scene.operator.shape[-1]//2
            fig,axes=plt.subplots(1,2 if scene.reference is not None else 1,figsize=(8,4),squeeze=False)
            if scene.reference is not None:
                axes[0,0].imshow(scene.reference[...,band],cmap='gray',vmin=0,vmax=1); axes[0,0].set_title('Reference')
            axes[0,-1].imshow(result.reconstruction[...,band],cmap='gray',vmin=0,vmax=1); axes[0,-1].set_title(f'Final stage · band {band+1}')
            for ax in axes.flat: ax.axis('off')
            fig.tight_layout(); fig.savefig(out/'preview.png',dpi=150); plt.close(fig)
        except ImportError:
            LOG.warning('Matplotlib unavailable; CSV records are still saved.')
        del result
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    _json(root/'summary.json',summary)
    if summary and all('psnr_db' in s['final'] for s in summary):
        means={key:float(np.mean([s['final'][key] for s in summary])) for key in ('psnr_db','ssim','sam_deg','ergas')}
        _json(root/'mean_metrics.json',means)
        LOG.info('Mean final PSNR: %.3f dB',means['psnr_db'])
    LOG.info('Results: %s',root)


def main():
    logging.basicConfig(level=logging.INFO,format='%(asctime)s | %(levelname)s | %(message)s')
    args=parser().parse_args()
    run(args)
