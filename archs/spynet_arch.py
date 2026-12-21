import math
import torch
from torch import nn as nn
from torch.nn import functional as F

from .arch_util import flow_warp


class BasicModule(nn.Module):
    """Basic Module for SpyNet.
    """

    def __init__(self):
        super(BasicModule, self).__init__()

        self.basic_module = nn.Sequential(
            nn.Conv2d(in_channels=8, out_channels=32, kernel_size=7, stride=1, padding=3), nn.ReLU(inplace=False),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=7, stride=1, padding=3), nn.ReLU(inplace=False),
            nn.Conv2d(in_channels=64, out_channels=32, kernel_size=7, stride=1, padding=3), nn.ReLU(inplace=False),
            nn.Conv2d(in_channels=32, out_channels=16, kernel_size=7, stride=1, padding=3), nn.ReLU(inplace=False),
            nn.Conv2d(in_channels=16, out_channels=2, kernel_size=7, stride=1, padding=3))

    def forward(self, tensor_input):
        return self.basic_module(tensor_input)

class SpyNet(nn.Module):
    """SpyNet architecture.

    Args:
        load_path (str): path for pretrained SpyNet. Default: None.
    """

    def __init__(self, load_path=None):
        super(SpyNet, self).__init__()
        self.basic_module = nn.ModuleList([BasicModule() for _ in range(6)])
        if load_path:
            self.load_state_dict(torch.load(load_path, map_location=lambda storage, loc: storage)['params'])

        self.register_buffer('mean', torch.Tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.Tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def preprocess(self, tensor_input):
        tensor_output = (tensor_input - self.mean) / self.std
        return tensor_output

    def build_levels(self, frames):
        """Build the normalized image pyramid for a batch of frames [N,C,H,W]."""
        W = frames.shape[-1]
        levels = [self.preprocess(frames)]
        r = 5 if W > 2**5 else int(math.log2(W) - 1)
        for _ in range(r):
            levels.append(
                F.avg_pool2d(
                    input=levels[-1], kernel_size=2, stride=2, count_include_pad=False
                )
            )
        levels.reverse()
        return levels

    def run_levels(self, ref_levels, supp_levels):
        """Run SpyNet's coarse-to-fine process on precomputed pyramids."""
        flow = ref_levels[0].new_zeros(
            [ref_levels[0].size(0), 2,
             int(math.floor(ref_levels[0].size(2) / 2.0)),
             int(math.floor(ref_levels[0].size(3) / 2.0))])
        for level in range(len(ref_levels)):
            upsampled_flow = F.interpolate(
                input=flow, scale_factor=2, mode='bilinear', align_corners=True
            ) * 2.0
            rl = ref_levels[level]
            sl = supp_levels[level]
            if upsampled_flow.size(2) != rl.size(2):
                upsampled_flow = F.pad(input=upsampled_flow, pad=[0, 0, 0, 1], mode='replicate')
            if upsampled_flow.size(3) != rl.size(3):
                upsampled_flow = F.pad(input=upsampled_flow, pad=[0, 1, 0, 0], mode='replicate')
            flow = self.basic_module[level](torch.cat([
                rl,
                flow_warp(
                    sl, upsampled_flow.permute(0, 2, 3, 1),
                    interp_mode='bilinear', padding_mode='border'),
                upsampled_flow
            ], 1)) + upsampled_flow
        return flow

    def process(self, ref, supp):
        return self.run_levels(self.build_levels(ref), self.build_levels(supp))

    def forward_sequence(self, x):
        """Estimate flows for every consecutive pair in x [B,T,C,H,W].

        Each frame's resize/preprocess/pyramid is computed once and reused as
        both ``supp`` and ``ref`` of adjacent pairs.
        """
        B, T, C, H, W = x.shape
        if T < 2:
            return x.new_zeros((B, 0, 2, H, W))
        h_floor = math.floor(math.ceil(H / 32.0) * 32.0)
        w_floor = math.floor(math.ceil(W / 32.0) * 32.0)
        frames = F.interpolate(
            input=x.reshape(B * T, C, H, W),
            size=(h_floor, w_floor), mode='bilinear', align_corners=False,
        )
        levels = self.build_levels(frames)
        P = B * (T - 1)
        ref_levels = []
        supp_levels = []
        for lv in levels:
            hl, wl = lv.shape[-2], lv.shape[-1]
            lv = lv.reshape(B, T, C, hl, wl)
            ref_levels.append(lv[:, 1:].reshape(P, C, hl, wl))
            supp_levels.append(lv[:, :-1].reshape(P, C, hl, wl))
        flow = self.run_levels(ref_levels, supp_levels)
        flow = F.interpolate(input=flow, size=(H, W), mode='bilinear', align_corners=False)
        flow = flow.reshape(B, T - 1, 2, H, W)
        flow[:, :, 0].mul_(float(W) / float(w_floor))
        flow[:, :, 1].mul_(float(H) / float(h_floor))
        return flow

    def forward(self, ref, supp):
        assert ref.size() == supp.size()

        h, w = ref.size(2), ref.size(3)
        w_floor = math.floor(math.ceil(w / 32.0) * 32.0)
        h_floor = math.floor(math.ceil(h / 32.0) * 32.0)

        ref = F.interpolate(input=ref, size=(h_floor, w_floor), mode='bilinear', align_corners=False)
        supp = F.interpolate(input=supp, size=(h_floor, w_floor), mode='bilinear', align_corners=False)

        flow = F.interpolate(input=self.process(ref, supp), size=(h, w), mode='bilinear', align_corners=False)

        flow[:, 0, :, :] *= float(w) / float(w_floor)
        flow[:, 1, :, :] *= float(h) / float(h_floor)

        return flow
    
    def get_flow(self, x):
        b, n, c, h, w = x.size()

        x_1 = x[:, :-1, :, :, :].reshape(-1, c, h, w)
        x_2 = x[:, 1:, :, :, :].reshape(-1, c, h, w)

        flows_backward = self.forward(x_1, x_2).view(b, n - 1, 2, h, w)

        flows_forward = self.forward(x_2, x_1).view(b, n - 1, 2, h, w)

        return flows_forward, flows_backward

