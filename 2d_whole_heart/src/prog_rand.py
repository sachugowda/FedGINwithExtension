# =============================================================================
# src/prog_rand.py - 2D CuRC (Curriculum Random Convolutions) for WHS
# =============================================================================
import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ====================== CuRC: Curriculum Random Convolutions ====================== #
class RandConvBlock2D(nn.Module):
    """
    2D Random Convolution Block with standardization + affine + tanh.
    Random weights are regenerated each forward pass for maximum diversity.
    """

    def __init__(self, in_channels=1, out_channels=1, kernel_size=3,
                 stride=1, padding=1, device='cpu'):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.device = device
        self.sigma_w = 1.0 / np.sqrt(kernel_size**2 * in_channels)

    def _generate_random_weights(self, dtype):
        weight = torch.normal(
            mean=0.0, std=self.sigma_w,
            size=(self.out_channels, self.in_channels,
                  self.kernel_size, self.kernel_size),
            dtype=dtype, device=self.device,
        )
        b_g = 1.0
        epsilon = 1e-2
        sigma_g = np.random.uniform(epsilon, b_g)
        coords = torch.arange(self.kernel_size, dtype=torch.float32, device=self.device)
        coords = coords - (self.kernel_size - 1) / 2.0
        g_1d = torch.exp(-(coords**2) / (2 * sigma_g**2))
        g_2d = torch.einsum('i,j->ij', g_1d, g_1d)
        g_2d = g_2d / (g_2d.sum() + 1e-8)
        weight = weight * g_2d.unsqueeze(0).unsqueeze(0)
        return weight

    def forward(self, x):
        weight = self._generate_random_weights(x.dtype)
        x_conv = F.conv2d(x, weight, stride=self.stride, padding=self.padding)

        mean = x_conv.mean(dim=(2, 3), keepdim=True)
        std = x_conv.std(dim=(2, 3), keepdim=True) + 1e-8
        standardized = (x_conv - mean) / std

        gamma = torch.normal(mean=0.0, std=0.25, size=(), dtype=x.dtype, device=self.device)
        beta = torch.normal(mean=0.0, std=0.25, size=(), dtype=x.dtype, device=self.device)
        affined = standardized * gamma + beta

        return torch.tanh(affined)


class CuRC(nn.Module):
    """
    Curriculum Random Convolutions (CuRC) — our proposed approach.

    Progressive strength increases during training (curriculum learning):
    - Early epochs: weak/no augmentation (model learns basic features)
    - Later epochs: full-strength augmentation (model learns robustness)
    """

    def __init__(self, in_channels=1, out_channels=1, kernel_size=3,
                 l_max=10, device='cpu', max_strength=1.0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.l_max = l_max
        self.device = device
        self.max_strength = max_strength

        self.current_epoch = 0
        self.total_epochs = 100

        self.rand_conv_block = RandConvBlock2D(
            in_channels=in_channels, out_channels=out_channels,
            kernel_size=kernel_size, device=device,
        ).to(device)

    def set_epoch(self, epoch, total_epochs):
        """Update curriculum strength based on training epoch."""
        self.current_epoch = epoch
        self.total_epochs = total_epochs

    def forward(self, x_in):
        x_in = x_in.to(self.device)
        nb = x_in.shape[0]

        progress = min(1.0, self.current_epoch / max(1, self.total_epochs * 0.5))
        strength = self.max_strength * progress

        n_layers = random.randint(1, self.l_max)

        x = x_in
        for _ in range(n_layers):
            x_conv = self.rand_conv_block(x)
            alpha = torch.rand(nb, 1, 1, 1, device=self.device, dtype=x_in.dtype) * strength
            x = torch.lerp(x, x_conv, alpha)

        final_alpha = torch.rand(nb, 1, 1, 1, device=self.device, dtype=x_in.dtype) * strength
        x_out = torch.lerp(x_in, x, final_alpha)

        in_frob = torch.norm(x_in.view(nb, -1), dim=1, keepdim=True).view(nb, 1, 1, 1)
        out_frob = torch.norm(x_out.view(nb, -1), dim=1, keepdim=True).view(nb, 1, 1, 1)
        x_out = x_out * (in_frob / (out_frob + 1e-5))

        return x_out


__all__ = ["RandConvBlock2D", "CuRC"]

