"""Command-line interface for Round08."""
import argparse
from pathlib import Path
from datetime import datetime
import json


def parser():
    p = argparse.ArgumentParser(description='MSSNet Round08 FixedInput reconstruction (18 stages)')
    p.add_argument('--dataset', required=True, type=Path, help='Path to a single dataset JSON configuration')
    p.add_argument('--scenes', nargs='+', help='Override scene names in the dataset configuration')
    p.add_argument('--device', default='cuda:0', help='CUDA device, e.g. cuda:0 or cuda:1')
    p.add_argument('--output-dir', type=Path, default=Path('results'), help='Parent directory for timestamped run')
    p.add_argument('--validate-only', action='store_true', help='Validate MAT inputs without running optimization')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    from .data import DatasetConfig, load_scene
    dataset = DatasetConfig.read(args.dataset, args.scenes)
    for scene in dataset.scenes:
        truth, gap, mask = load_scene(dataset, scene)
        print(f'VALID {scene}: truth={truth.shape}, GAP={gap.shape}, shifted mask={mask.shape}', flush=True)
    if args.validate_only:
        return 0
    import torch
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('Reconstruction requires a CUDA-enabled PyTorch installation and NVIDIA GPU.')
    if device.index is not None and device.index >= torch.cuda.device_count():
        raise ValueError(f'CUDA device unavailable: {device}')
    device = torch.device("cuda", device.index if device.index is not None else torch.cuda.current_device())
    torch.cuda.set_device(device)
    from mamba_ssm import Mamba
    # Exercise the actual native kernels before starting the long experiment.
    with torch.cuda.device(device), torch.random.fork_rng(devices=[device]):
        probe = Mamba(d_model=16, d_state=16, d_conv=4, expand=2).to(device)
        sample = torch.randn(1, 64, 16, device=device, requires_grad=True)
        probe(sample).square().mean().backward()
        torch.cuda.synchronize(device)
    del probe, sample
    from .engine.reconstruction import reconstruct
    run_dir = args.output_dir.resolve() / (args.dataset.stem + '_round08_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    run_dir.mkdir(parents=True, exist_ok=False)
    metadata = {'dataset_config': str(args.dataset.resolve()), 'dataset_root': str(dataset.root), 'scenes': list(dataset.scenes), 'device': str(device), 'mamba_backend': 'native', 'torch_version': torch.__version__, 'cuda_version': torch.version.cuda, 'seed': 8888, 'stages': 18, 'iterations': [min(1000+100*i,1800) for i in range(18)]}
    (run_dir/'run.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Round08 FixedInput | {device} | Mamba=native | {run_dir}', flush=True)
    reconstruct(dataset, device, run_dir)
    return 0
