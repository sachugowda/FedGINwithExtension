"""
gin_3d.py — 3D adaptation of GIN (Global Intensity Non-linear augmentation)
for WHS combined CT+MRI training.

Reference:
  Shit et al. / Ouyang et al., Causality-based domain generalization
  augmentation family.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradlessGCReplayNonlinBlock3D(nn.Module):
    def __init__(self, out_channel=32, in_channel=1, scale_pool=[1, 3], layer_id=0,
                 use_act=True, requires_grad=False, device='cpu', **kwargs):
        super().__init__()
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.scale_pool = scale_pool
        self.layer_id = layer_id
        self.use_act = use_act
        self.requires_grad = requires_grad
        self.device = device
        assert requires_grad is False

    def forward(self, x_in):
        x_in = x_in.to(self.device, dtype=x_in.dtype)
        nb, nc, nd, nh, nw = x_in.shape

        if nc != self.in_channel:
            raise ValueError(f"Expected {self.in_channel} channels, but got {nc}")

        idx_k = torch.randint(high=len(self.scale_pool), size=(1,), dtype=torch.long, device=self.device)
        k = self.scale_pool[idx_k.item()]

        dtype = x_in.dtype
        ker = torch.randn([self.out_channel, self.in_channel, k, k, k],
                           requires_grad=self.requires_grad, device=self.device, dtype=dtype)
        shift = torch.randn([self.out_channel, 1, 1, 1],
                             requires_grad=self.requires_grad, device=self.device, dtype=dtype) * 1.0

        x_conv = F.conv3d(x_in, ker, stride=1, padding=k // 2, dilation=1, groups=1)
        x_conv = x_conv + shift

        if self.use_act:
            x_conv = F.leaky_relu(x_conv)

        x_conv = x_conv.view(nb, self.out_channel, nd, nh, nw)
        return x_conv


class GINGroupConv3D(nn.Module):
    def __init__(self, out_channel=1, in_channel=1, interm_channel=2, scale_pool=[1, 3],
                 n_layer=4, out_norm='frob', device='cpu'):
        super().__init__()
        self.scale_pool = scale_pool
        self.n_layer = n_layer
        self.out_norm = out_norm
        self.out_channel = out_channel
        self.device = device

        self.layers = nn.ModuleList()
        self.layers.append(
            GradlessGCReplayNonlinBlock3D(out_channel=interm_channel, in_channel=in_channel,
                                           scale_pool=scale_pool, layer_id=0, device=device).to(device)
        )
        for ii in range(n_layer - 2):
            self.layers.append(
                GradlessGCReplayNonlinBlock3D(out_channel=interm_channel, in_channel=interm_channel,
                                               scale_pool=scale_pool, layer_id=ii + 1, device=device).to(device)
            )
        self.layers.append(
            GradlessGCReplayNonlinBlock3D(out_channel=out_channel, in_channel=interm_channel,
                                           scale_pool=scale_pool, layer_id=n_layer - 1,
                                           use_act=False, device=device).to(device)
        )

    def forward(self, x_in):
        x_in = x_in.to(self.device)

        if isinstance(x_in, list):
            x_in = torch.cat(x_in, dim=0)

        nb, nc, nd, nh, nw = x_in.shape
        alphas = torch.rand(nb, device=self.device).view(-1, 1, 1, 1, 1)

        x = self.layers[0](x_in)
        for blk in self.layers[1:]:
            x = blk(x)

        x = x.to(self.device)
        mixed = torch.lerp(x_in, x, alphas)

        if self.out_norm == 'frob':
            _in_frob = torch.norm(x_in.view(nb, nc, -1), dim=(-1, -2), p='fro', keepdim=False) \
                .view(nb, 1, 1, 1, 1).to(self.device)
            _self_frob = torch.norm(mixed.view(nb, self.out_channel, -1), dim=(-1, -2), p='fro', keepdim=False) \
                .view(nb, 1, 1, 1, 1).to(self.device)
            mixed = mixed * (1.0 / (_self_frob + 1e-5)) * _in_frob

        return mixed


class GIN3D(nn.Module):
    def __init__(self, device="cuda"):
        super().__init__()
        self.device = torch.device(device) if not isinstance(device, torch.device) else device
        self.gin = GINGroupConv3D(
            out_channel=1, in_channel=1, interm_channel=2,
            scale_pool=[1, 3], n_layer=4, out_norm="frob", device=self.device,
        )

    def forward(self, x):
        return self.gin(x.to(self.device))
