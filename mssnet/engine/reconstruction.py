"""Round08 fixed-input, 18-stage ADMM reconstruction."""
import numpy as np
import scipy.io as sio
from numpy import linalg as la, random
import torch
from ..data import load_scene
from ..physics import A, At, shift, shift_back
from ..metrics import psnr_block
from ..priors import adaptive_swop_svd
from .optimization import get_noise, load_model, net
from .reporting import save_scene_results

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f'已全局应用随机种子: {seed}')


def reconstruct(dataset, device, run_dir):
    GLOBAL_SEED = 8888
    output_dirs = {key: run_dir / key for key in ('mat', 'tif', 'vis', 'logs')}
    for path in output_dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    psnr_all_scenes = []

    for name in dataset.scenes:
        print(f"\n{'=' * 20} 开始处理 {name} {'=' * 20}")

        set_seed(GLOBAL_SEED)
        lam = 1.0
        mu = 0.003
        step = dataset.step
        rank = 7  # 初始全局 rank
        r_up = 3  # 全局 rank 递增步长

        X_ori, X_gap, Phi = load_scene(dataset, name)

        X_ori_shift = shift(X_ori, step=step)
        y = A(X_ori_shift, Phi)

        Phi_tensor = torch.unsqueeze(torch.from_numpy(np.transpose(Phi, (2, 0, 1))), 0).to(device).float()
        y_tensor = torch.unsqueeze(torch.from_numpy(y), 0).to(device).float()
        truth_tensor = torch.from_numpy(np.transpose(X_ori, (2, 0, 1))).to(device).float()

        noise_shape = [0, 0, 0]
        for i in range(3):
            if i != 2:
                noise_shape[i] = int(X_ori.shape[i] / 32)
            else:
                noise_shape[i] = int(X_ori.shape[i])
        net_input = get_noise(noise_shape, device)
        fixed_generator = torch.Generator(device=net_input.device)
        fixed_generator.manual_seed(GLOBAL_SEED)
        net_input = torch.randn(net_input.shape, device=net_input.device, dtype=net_input.dtype, generator=fixed_generator)

        Phi_sum = np.sum(Phi ** 2, axis=2)
        Phi_sum[Phi_sum == 0] = 1

        b = np.zeros_like(X_ori)
        x = np.copy(X_gap)

        # ---------------- 核心修改 1：解耦初始化 ----------------
        print("  -> 正在使用 SWOP-SVD (Local Rank=2) 净化初始数据...")
        x_clean = adaptive_swop_svd(x, patch_size=8, stride=4, energy_threshold=0.95, min_rank=2, max_rank=15)

        # 在全局尺度上提取动态 Rank (此时 rank=7)
        rec_clean = x_clean.transpose(2, 0, 1).reshape(X_ori.shape[2], X_ori.shape[0] * X_ori.shape[1])
        u_global, sigma, vt = la.svd(rec_clean, full_matrices=False)
        e = u_global[:, 0:rank]

        # 生成干净的 Guide Image
        g_t = np.matmul(x_clean, e)
        # --------------------------------------------------------

        guide_torch = torch.unsqueeze(torch.from_numpy(np.transpose(g_t, (2, 0, 1))), 0).to(device).float()
        g_depth = rank

        stage_psnrs = []
        print(f'GAP initial PSNR: {psnr_block(X_ori, X_gap):.3f} dB', flush=True)
        if X_ori.shape != X_gap.shape or Phi.shape != (X_ori.shape[0], X_ori.shape[1]+step*(X_ori.shape[2]-1), X_ori.shape[2]):
            raise ValueError('MAT shapes do not match')
        best_psnr_overall = -float("inf")
        best_x_overall = None

        for i in range(18):
            if i % 4 == 0 and i != 0:
                if i < 17:
                    rank = rank + r_up

                # ---------------- 核心修改 2：解耦更新先验 ----------------
                print(f"  -> 更新阶段先验 (Local Rank=2, Global Rank={rank})...")
                # 先对当前的 x 进行局部去噪
                x_clean = adaptive_swop_svd(x, patch_size=8, stride=4, energy_threshold=0.95, min_rank=2, max_rank=15)

                # 再从干净的 x_clean 中提取全局基底 E
                rec_clean = x_clean.transpose(2, 0, 1).reshape(X_ori.shape[2], X_ori.shape[0] * X_ori.shape[1])
                u_global, sigma, vt = la.svd(rec_clean, full_matrices=False)
                e = u_global[:, 0:rank]
                # ------------------------------------------------------------

            iterl = min(1000 + 100 * i, 1800)

            g_tensor = torch.unsqueeze(torch.from_numpy(x - b), 0).to(device).float()
            e_torch = torch.from_numpy(e.transpose()).to(device).float()
            inp = net_input
            input_depth = inp.shape[1]
            out_depth = rank

            model, optimizer, loss_fn = load_model(i, input_depth, out_depth, g_depth, device, run_dir / "model.pth")

            out, loss_y_iter = net(truth_tensor, inp, Phi_tensor, y_tensor, model, optimizer, loss_fn, guide_torch,
                                   iterl, e_torch, g_tensor, lam, mu, step, model_path=run_dir / "model.pth")

            x_t = np.squeeze(torch.matmul(out.transpose(1, 2).transpose(2, 3), e_torch).detach().cpu().numpy())
            c = x_t + b

            c_shift = shift(c, step=step)
            yb = A(c_shift, Phi)

            residual = np.divide(y - yb, Phi_sum + mu)
            At_res_shifted = At(residual, Phi)
            x = c + shift_back(At_res_shifted, step=step)

            b = b - (x - x_t)
            mu = mu * 1.1
            guide_torch = out.detach()
            g_depth = rank

            current_psnr = psnr_block(X_ori, x)
            stage_psnrs.append(current_psnr)
            sio.savemat(output_dirs['mat'] / f'{name}_stage_{i+1:02d}.mat', {'recon': x})
            np.savetxt(output_dirs['logs'] / f'{name}_psnr_log.txt', stage_psnrs, fmt='%.4f')
            print(f"  --> 阶段 {i + 1}/18 结束 | 当前重建 PSNR: {current_psnr:.3f} dB")

            if current_psnr > best_psnr_overall:
                best_psnr_overall = current_psnr
                best_x_overall = np.copy(x)

        save_scene_results(output_dirs, name, X_ori, X_gap, x, stage_psnrs, best_psnr_overall, best_x_overall)
        psnr_all_scenes.append(best_psnr_overall)

    if len(psnr_all_scenes) > 0:
        avg_psnr = np.mean(psnr_all_scenes)
        print(f"\n{'=' * 20} 批量处理完毕 {'=' * 20}")
        print(f"共处理 {len(psnr_all_scenes)} 个数据集")
        print(f"所有数据集的平均最佳 PSNR 为: {avg_psnr:.3f} dB")
    else:
        print("\n未成功处理任何数据集，请检查数据路径是否正确。")


