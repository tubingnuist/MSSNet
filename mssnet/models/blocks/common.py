import torch.nn as nn


def act(act_fun='Swish'):
    '''
    修改点：高光谱/压缩成像更推荐使用平滑且无死区的激活函数
    '''
    if isinstance(act_fun, str):
        if act_fun == 'LeakyReLU':
            # 提高斜率至 0.2，更好保留光谱的负向特征梯度
            return nn.LeakyReLU(0.2, inplace=True)
        elif act_fun == 'tanh':
            return nn.Tanh()
        elif act_fun == 'Swish':
            # 使用 PyTorch 原生 SiLU (即 Swish)，比自定义版本更省显存且计算更快
            return nn.SiLU(inplace=True)
        elif act_fun == 'ELU':
            return nn.ELU(inplace=True)
        elif act_fun == 'none':
            return nn.Sequential()
        else:
            assert False
    else:
        return act_fun()


def bn(num_features):
    # 修改点：Batch Size = 1 时 BatchNorm 会失效并产生伪影
    # 替换为 InstanceNorm2d，在每个通道独立计算归一化统计量，完美适配单图重建
    return nn.InstanceNorm2d(num_features, affine=True)


def conv(in_f, out_f, kernel_size, stride=1, bias=True, pad='zero', downsample_mode='stride'):
    downsampler = None
    if stride != 1 and downsample_mode != 'stride':
        if downsample_mode == 'avg':
            downsampler = nn.AvgPool2d(stride, stride)
        elif downsample_mode == 'max':
            downsampler = nn.MaxPool2d(stride, stride)
        else:
            raise ValueError(f"Unsupported downsample mode: {downsample_mode}")
        stride = 1

    padder = None
    to_pad = int((kernel_size - 1) / 2)
    if pad == 'reflection':
        padder = nn.ReflectionPad2d(to_pad)
        to_pad = 0

    convolver = nn.Conv2d(in_f, out_f, kernel_size, stride, padding=to_pad, bias=bias)

    layers = filter(lambda x: x is not None, [padder, convolver, downsampler])
    return nn.Sequential(*layers)