import os
import json
import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tifffile as tiff
from ..metrics import psnr_block

def save_scene_results(output_dirs, name, X_ori, X_gap, x, stage_psnrs, best_psnr_overall, best_x_overall):
    sio.savemat(output_dirs['mat'] / f'{name}_final_recon.mat', {'recon': x})
    (output_dirs['logs'] / f'{name}_summary.json').write_text(json.dumps({'initial_psnr': float(psnr_block(X_ori, X_gap)), 'final_psnr': float(stage_psnrs[-1]), 'best_psnr': float(best_psnr_overall), 'best_stage': int(np.argmax(stage_psnrs)+1), 'stage_psnr': stage_psnrs}, indent=2))
    print(f'Final stage PSNR: {stage_psnrs[-1]:.3f} dB')
    print(f'>> {name} 重建完成 | 最佳 PSNR: {best_psnr_overall:.3f} dB')

    log_txt_path = os.path.join(output_dirs['logs'], f'{name}_psnr_log.txt')
    np.savetxt(log_txt_path, stage_psnrs, fmt='%.4f', header=f'{name} ADMM Stages PSNR (dB)')

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, 19), stage_psnrs, marker='o', linestyle='-', color='b', linewidth=2)
    plt.title(f'{name} PSNR Convergence Curve', fontsize=14)
    plt.xlabel('ADMM Iteration Stage', fontsize=12)
    plt.ylabel('PSNR (dB)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    curve_save_path = os.path.join(output_dirs['logs'], f'{name}_psnr_curve.png')
    plt.savefig(curve_save_path, dpi=300)
    plt.close()

    mat_save_path = os.path.join(output_dirs['mat'], f'{name}_best_recon.mat')
    sio.savemat(mat_save_path, {'recon': best_x_overall})

    tif_save_path = os.path.join(output_dirs['tif'], f'{name}_best_recon.tif')
    tiff.imwrite(tif_save_path, best_x_overall.astype(np.float32))

    vis_band = X_ori.shape[2] // 2
    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.imshow(np.clip(X_ori[:, :, vis_band], 0, 1), cmap='gray')
    plt.title(f'{name} Ground Truth (Band {vis_band})', fontsize=14)
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(np.clip(best_x_overall[:, :, vis_band], 0, 1), cmap='gray')
    plt.title(f'{name} BEST Recon (Band {vis_band})\nPSNR: {best_psnr_overall:.2f} dB', fontsize=14)
    plt.axis('off')

    vis_save_path = os.path.join(output_dirs['vis'], f'{name}_best_vis.png')
    plt.tight_layout()
    plt.savefig(vis_save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f'>> {name} 的最佳结果、PSNR日志及曲线图已保存。')

