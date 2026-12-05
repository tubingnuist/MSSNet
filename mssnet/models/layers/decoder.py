"""Upsampling and refinement layers."""
import torch.nn as nn
from ..blocks.common import act, bn, conv


def make_dec_block(ch, upsample_mode='bilinear', align_corners=True,
                   need_bias=True, pad='reflection', act_fun='LeakyReLU'):
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode=upsample_mode, align_corners=align_corners),
        conv(ch, ch, 3, 1, bias=need_bias, pad=pad),
        bn(ch), act(act_fun)
    )


def make_dc_conv(ch, need_bias=True, pad='reflection', act_fun='LeakyReLU'):
    return nn.Sequential(
        conv(ch, ch, 3, 1, bias=need_bias, pad=pad),
        bn(ch), act(act_fun)
    )
