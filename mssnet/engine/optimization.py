import torch
from ..models import MSSNet
from ..losses import SpectralSpatialLaplacianLoss
from ..physics import A_torch, shift_torch
from ..metrics import psnr_torch

def load_model(index, input_depth, out_depth, g_depth, device, model_path):
    # 此处逻辑保持不变，但修改了内部调用的 model_load
    if index < 8:
        if index % 4 == 2:
            model, optimizer, loss_fn = model_load(input_depth, out_depth, g_depth, device, model_1='none')
        elif index % 4 == 3:
            model_S = torch.load(model_path, map_location="cpu", weights_only=False).type(torch.FloatTensor).to(device)
            model, optimizer, loss_fn = model_load(input_depth, out_depth, g_depth, device, model_1=model_S)
        else:
            model, optimizer, loss_fn = model_load(input_depth, out_depth, g_depth, device, model_1='none')
    elif index < 19:
        if index % 4 == 1:
            model, optimizer, loss_fn = model_load(input_depth, out_depth, g_depth, device, model_1='none')
        elif index % 4 == 2:
            model_S = torch.load(model_path, map_location="cpu", weights_only=False).type(torch.FloatTensor).to(device)
            model, optimizer, loss_fn = model_load(input_depth, out_depth, g_depth, device, model_1=model_S)
        elif index % 4 == 3:
            model_S = torch.load(model_path, map_location="cpu", weights_only=False).type(torch.FloatTensor).to(device)
            model, optimizer, loss_fn = model_load(input_depth, out_depth, g_depth, device, model_1=model_S)
        else:
            model, optimizer, loss_fn = model_load(input_depth, out_depth, g_depth, device, model_1='none')
    else:
        model_S = torch.load(model_path, map_location="cpu", weights_only=False).type(torch.FloatTensor).to(device)
        model, optimizer, loss_fn = model_load(input_depth, out_depth, g_depth, device, model_1=model_S)

    # 动态学习率衰减：越往后的 ADMM 阶段，DIP 越容易拟合噪声，需要降低学习率
    lr = 0.005 * (0.9 ** (index // 4))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    return model, optimizer, loss_fn


def model_load(input_depth, out_depth, g_depth, device, model_1='none'):
    if model_1 == 'none':
        model = MSSNet(
            input_channels=input_depth,
            output_channels=out_depth,
            guide_channels=g_depth,
            features_channels=64
        ).type(torch.FloatTensor).to(device)
    else:
        model = model_1

    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    # 使用升级后的损失函数
    loss_fn = SpectralSpatialLaplacianLoss(alpha=0.15, beta=0.1, gamma=0.05).to(device)

    return model, optimizer, loss_fn


def get_noise(data_size, device, noise_type='u', var=1. / 10):
    shape = [1, data_size[2], data_size[0], data_size[1]]
    net_input = torch.zeros(shape)
    if noise_type == 'u':
        net_input = net_input.uniform_() * var
    elif noise_type == 'n':
        net_input = net_input.normal_() * var
    else:
        assert False
    return net_input.to(device).float()


def net(truth_tensor, net_input, Phi_tensor, y_tensor, model, optimizer, loss_fn, guide_torch, net_iter, e_torch,
        g_tensor, lam, mu, step=2, *, model_path):
    loss_min = torch.tensor([float('inf')], device=net_input.device).float()
    output = None

    # ================= 核心创新：引入 EMA (指数移动平均) =================
    ema_decay = 0.98  # EMA 动量参数，越大越平滑 (通常在 0.95 - 0.99 之间)
    ema_output = None  # 用于存储平滑后的输出
    # =====================================================================

    for i in range(net_iter):
        # 引入微小的噪声扰动，防止 DIP 陷入局部最优并过度平滑
        reg_noise = net_input
        model_out = model(guide_torch, reg_noise)
        optimizer.zero_grad()

        out_x = torch.matmul(model_out.transpose(1, 2).transpose(2, 3), e_torch)
        out = out_x.transpose(2, 3).transpose(1, 2)

        out_shifted = shift_torch(out, step)
        y_hat = A_torch(out_shifted, Phi_tensor)

        y_loss = loss_fn(y_hat, y_tensor)
        g_loss = loss_fn(g_tensor.transpose(2, 3).transpose(1, 2), out)

        pce_loss = model.pce.auxiliary_loss
        loss = y_loss * lam + g_loss * mu + 0.3 * pce_loss

        # 更新历史最小 Loss 对应的输出
        if y_loss < loss_min:
            loss_min = y_loss.detach()
            output = model_out.detach()

        loss.backward()
        optimizer.step()

        # ================= EMA 动量更新逻辑 =================
        # 从迭代周期的中后段开始介入 EMA（避免早期未收敛时就开始平均）
        if i > int(net_iter * 0.2):
            if ema_output is None:
                ema_output = model_out.detach().clone()
            else:
                ema_output = ema_decay * ema_output + (1.0 - ema_decay) * model_out.detach().clone()
        # ===================================================

        if (i + 1) % 100 == 0:
            torch.save(model, model_path)
            PSNR = psnr_torch(truth_tensor, torch.squeeze(out_x).transpose(1, 2).transpose(0, 1))
            print('net_iter {}, y_loss:{:.7f}, g_loss:{:.7f}, PSNR:{:.3f}'.format(i + 1, y_loss.item(),
                                                                                  g_loss.item(), PSNR))

    # ================= 最终输出选择 =================
    # 如果 EMA 成功积攒了平滑特征，则输出 EMA 结果；否则回退到最小 loss 结果
    if ema_output is not None:
        final_output = ema_output
    else:
        final_output = output if output is not None else model_out.detach()

    return final_output, loss_min.detach().cpu().numpy()
