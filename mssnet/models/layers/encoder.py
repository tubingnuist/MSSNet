"""Multiscale encoder layers."""
import torch.nn as nn
from ..blocks.common import act, bn, conv


def make_enc_block(in_ch, out_ch, need_bias=True, pad='reflection',
                   downsample_mode='avg', act_fun='LeakyReLU'):
    """Build an encoder stage with optional average-pooling downsampling."""
    return nn.Sequential(
        conv(in_ch, out_ch, 3, 2, bias=need_bias, pad=pad, downsample_mode=downsample_mode),
        bn(out_ch), act(act_fun),
        conv(out_ch, out_ch, 1, bias=need_bias, pad=pad),
        bn(out_ch), act(act_fun)
    )
