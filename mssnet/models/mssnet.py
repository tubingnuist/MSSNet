"""MSSNet network assembly and forward pass."""
import torch.nn as nn
from .blocks import (PriorConsistencyExtractor, SpatialAttention, DualStreamMamba,
                     DualGuidedUpsamplingFusionBlock, SAM, LightSkip)
from .blocks.common import act, bn, conv
from .layers.encoder import make_enc_block
from .layers.decoder import make_dec_block, make_dc_conv


class MSSNet(nn.Module):
    """Round08 guide-conditioned multiscale subspace reconstruction network."""
    def __init__(self, input_channels=31, output_channels=10, guide_channels=7,
                 features_channels=64, need_bias=True, pad='reflection',
                 upsample_mode='bilinear', align_corners=True,
                 downsample_mode='avg', act_fun='LeakyReLU'):
        super().__init__()
        fc = features_channels
        # Assemble only the active MSSNet modules.

        self.g_enc0 = nn.Sequential(
            conv(guide_channels, fc, 3, bias=need_bias, pad=pad),
            bn(fc), act(act_fun)
        )
        self.g_enc1 = make_enc_block(fc, fc, need_bias, pad, downsample_mode, act_fun)
        self.g_enc2 = make_enc_block(fc, fc, need_bias, pad, downsample_mode, act_fun)
        self.g_enc3 = make_enc_block(fc, fc, need_bias, pad, downsample_mode, act_fun)
        self.g_enc4 = make_enc_block(fc, fc, need_bias, pad, downsample_mode, act_fun)
        self.g_enc5 = make_enc_block(fc, fc, need_bias, pad, downsample_mode, act_fun)

        self.g_dc1 = make_dec_block(fc, upsample_mode, align_corners, need_bias, pad, act_fun)
        self.g_dc2 = make_dec_block(fc, upsample_mode, align_corners, need_bias, pad, act_fun)
        self.g_dc3 = make_dec_block(fc, upsample_mode, align_corners, need_bias, pad, act_fun)
        self.g_dc4 = make_dec_block(fc, upsample_mode, align_corners, need_bias, pad, act_fun)
        self.g_dc5 = make_dec_block(fc, upsample_mode, align_corners, need_bias, pad, act_fun)

        self.lat4 = LightSkip(fc, act_fun)
        self.lat3 = LightSkip(fc, act_fun)
        self.lat2 = DualStreamMamba(fc, d_state=16, alpha_flow=0.3)
        self.lat1 = DualStreamMamba(fc, d_state=16, alpha_flow=0.3)

        self.g_bn1 = bn(fc)
        self.g_bn2 = bn(fc)
        self.g_bn3 = bn(fc)
        self.g_bn4 = bn(fc)

        self.enc_ew0 = nn.Sequential(
            conv(input_channels, fc, 3, 1, bias=need_bias, pad=pad),
            bn(fc), act(act_fun)
        )

        self.sam0 = SAM(fc, act_fun)
        self.sam1 = SAM(fc, act_fun)
        self.sam2 = SAM(fc, act_fun)
        self.sam3 = SAM(fc, act_fun)
        self.sam4 = SAM(fc, act_fun)
        self.sam5 = SAM(fc, act_fun)

        self.dufb1 = DualGuidedUpsamplingFusionBlock(fc, upsample_mode, align_corners)
        self.dufb2 = DualGuidedUpsamplingFusionBlock(fc, upsample_mode, align_corners)
        self.dufb3 = DualGuidedUpsamplingFusionBlock(fc, upsample_mode, align_corners)
        self.dufb4 = DualGuidedUpsamplingFusionBlock(fc, upsample_mode, align_corners)
        self.dufb5 = DualGuidedUpsamplingFusionBlock(fc, upsample_mode, align_corners)

        self.dc_conv1 = make_dc_conv(fc, need_bias, pad, act_fun)
        self.dc_conv2 = make_dc_conv(fc, need_bias, pad, act_fun)
        self.dc_conv3 = make_dc_conv(fc, need_bias, pad, act_fun)
        self.dc_conv4 = make_dc_conv(fc, need_bias, pad, act_fun)
        self.dc_conv5 = make_dc_conv(fc, need_bias, pad, act_fun)

        self.output = nn.Sequential(conv(fc, output_channels, 1, bias=need_bias, pad=pad))

        self.pce = PriorConsistencyExtractor(fc, alpha_hf=0.5)
        self.spa = SpatialAttention(fc)

    def forward(self, guide, noise):

        g0 = self.g_enc0(guide)  # H
        g0 = self.pce(g0)
        g0 = self.spa(g0)
        g1 = self.g_enc1(g0)  # H/2
        g2 = self.g_enc2(g1)  # H/4
        g3 = self.g_enc3(g2)  # H/8
        g4 = self.g_enc4(g3)  # H/16
        g5 = self.g_enc5(g4)  # H/32

        gd1 = self.g_dc1(g5)
        gd2 = self.g_dc2(self.g_bn1(self.lat4(g4) + gd1))
        gd3 = self.g_dc3(self.g_bn2(self.lat3(g3) + gd2))
        gd4 = self.g_dc4(self.g_bn3(self.lat2(g2) + gd3))
        gd5 = self.g_dc5(self.g_bn4(self.lat1(g1) + gd4))

        x = self.enc_ew0(noise)
        x = self.sam0(g5, x)

        x = self.dufb1(g4, x)
        x = self.dc_conv1(x)
        x = self.sam1(gd1, x)

        x = self.dufb2(g3, x)
        x = self.dc_conv2(x)
        x = self.sam2(gd2, x)

        x = self.dufb3(g2, x)
        x = self.dc_conv3(x)
        x = self.sam3(gd3, x)

        x = self.dufb4(g1, x)
        x = self.dc_conv4(x)
        x = self.sam4(gd4, x)

        x = self.dufb5(g0, x)
        x = self.dc_conv5(x)
        x = self.sam5(gd5, x)

        return self.output(x)
