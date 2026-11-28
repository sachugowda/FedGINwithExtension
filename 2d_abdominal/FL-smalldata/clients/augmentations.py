import random
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.ops as ops


class FreeSDG:
    """
    FreeSDG augmentation

    Step 1: frequency views via Gaussian smoothing removal
    Step 2: local frequency mixing with binary masks
    """

    def __init__(
        self,
        device: str = "cuda",
        num_views: int = 3,
        patch_size_range: tuple[int, int] = (32, 128),
        max_patches_per_img: int = 3,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.num_views = num_views
        self.patch_size_range = patch_size_range
        self.max_patches_per_img = max_patches_per_img

    def _gaussian_filter(self, radius: int, sigma: float, channels: int, device: torch.device) -> torch.Tensor:
        k = int(2 * radius + 1)
        coords = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
        X, Y = torch.meshgrid(coords, coords, indexing="ij")
        kernel2d = torch.exp(-(X ** 2 + Y ** 2) / (2.0 * (sigma ** 2)))
        kernel2d = kernel2d / kernel2d.sum()
        kernel = kernel2d.view(1, 1, k, k).expand(channels, 1, k, k).contiguous()
        return kernel

    def _extract_frequency_views(self, x: torch.Tensor) -> List[torch.Tensor]:
        B, C, _, _ = x.shape
        device = x.device
        views: List[torch.Tensor] = []
        for _ in range(self.num_views):
            radius = int(torch.randint(5, 51, (1,), device=device).item())
            sigma = float(torch.empty(1, device=device).uniform_(2.0, 22.0).item())
            kernel = self._gaussian_filter(radius, sigma, C, device)
            padding = radius
            x_blur = F.conv2d(x, kernel, padding=padding, groups=C)
            views.append(x - x_blur)
        return views

    def _binary_masks_per_sample(self, B: int, H: int, W: int, patch_size: int, device: torch.device) -> torch.Tensor:
        mask = torch.zeros(B, 1, H, W, device=device)
        num_patches = torch.randint(1, self.max_patches_per_img + 1, (B,), device=device)
        for b in range(B):
            for _ in range(int(num_patches[b].item())):
                ph_max = max(1, H - patch_size + 1)
                pw_max = max(1, W - patch_size + 1)
                ph = int(torch.randint(0, ph_max, (1,), device=device).item())
                pw = int(torch.randint(0, pw_max, (1,), device=device).item())
                mask[b, 0, ph : ph + patch_size, pw : pw + patch_size] = 1.0
        return mask

    def _frequency_mixed_augmentation(self, views: List[torch.Tensor]) -> torch.Tensor:
        if not views:
            raise ValueError("FreeSDG requires at least one frequency view.")
        if len(views) == 1:
            return views[0]

        device = views[0].device
        B, C, H, W = views[0].shape
        idxs = torch.randperm(len(views), device=device)[:2]
        xi, xj = views[int(idxs[0].item())], views[int(idxs[1].item())]

        ps_lo, ps_hi = self.patch_size_range
        ps_hi_safe = max(ps_lo, min(ps_hi, H // 2 if H >= 2 else 1, W // 2 if W >= 2 else 1))
        patch_size = int(torch.randint(ps_lo, ps_hi_safe + 1, (1,), device=device).item())
        mask = self._binary_masks_per_sample(B, H, W, patch_size, device)
        return mask * xi + (1.0 - mask) * xj

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        views = self._extract_frequency_views(x)
        return self._frequency_mixed_augmentation(views)


class RaffeSDGFreeAug:
    """
    RaffeSDG FreeAug

    Step 1: Random Frequency Filtering (Butterworth high-pass) in shifted spectrum
    Step 2: Homologous Sample Blending with continuous radial mask
    """

    def __init__(
        self,
        d0_max_ratio: float = 0.04,
        n_max: int = 3,
        num_filters: int = 2,
        clamp: bool = True,
        eps: float = 1e-6,
    ):
        if d0_max_ratio <= 0:
            raise ValueError("d0_max_ratio must be positive.")
        if n_max < 1:
            raise ValueError("n_max must be >= 1.")
        if num_filters < 1:
            raise ValueError("num_filters must be >= 1.")

        self.d0_max_ratio = float(d0_max_ratio)
        self.n_max = int(n_max)
        self.num_filters = int(num_filters)
        self.clamp = bool(clamp)
        self.eps = float(eps)

    @staticmethod
    def _radial_grid(H: int, W: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        u = torch.arange(W, device=device, dtype=dtype)
        v = torch.arange(H, device=device, dtype=dtype)
        U, V = torch.meshgrid(u, v, indexing="xy")
        D = torch.sqrt((U - W / 2) ** 2 + (V - H / 2) ** 2)
        return D.unsqueeze(0).unsqueeze(0)

    @staticmethod
    def _image_diag_max(H: int, W: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.sqrt(torch.tensor(H * H + W * W, device=device, dtype=dtype))

    def _build_hp_filters(self, B: int, C: int, H: int, W: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        D = torch.clamp(self._radial_grid(H, W, device, dtype), min=self.eps)
        r = min(H, W) / 2.0

        D0 = torch.empty((B, C, 1, 1), device=device, dtype=dtype)
        n_orders = torch.empty((B, C, 1, 1), device=device, dtype=dtype)

        for b in range(B):
            for c in range(C):
                d0_ratio = random.uniform(1e-4, self.d0_max_ratio)
                n_order = random.randint(1, self.n_max)
                D0[b, c, 0, 0] = d0_ratio * r
                n_orders[b, c, 0, 0] = float(2 * n_order)

        ratio = D0 / D
        eta = 1.0 / (1.0 + torch.pow(ratio, n_orders))
        return eta

    def _apply_frequency_filter_once(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError("Input must be [B, C, H, W].")
        B, C, H, W = x.shape
        device, dtype = x.device, x.dtype

        X = torch.fft.fft2(x, dim=(-2, -1))
        X_shift = torch.fft.fftshift(X, dim=(-2, -1))
        filters = self._build_hp_filters(B, C, H, W, device, dtype)
        Xf_shift = X_shift * filters
        Xf = torch.fft.ifftshift(Xf_shift, dim=(-2, -1))
        x_filt = torch.fft.ifft2(Xf, dim=(-2, -1)).real

        if self.clamp:
            x_filt = torch.clamp(x_filt, 0.0, 1.0)
        return x_filt

    def _continuous_mask_batch(self, B: int, C: int, H: int, W: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        a = torch.arange(H, device=device, dtype=dtype)[:, None]
        b = torch.arange(W, device=device, dtype=dtype)[None, :]
        Dmax = self._image_diag_max(H, W, device, dtype)
        masks = []
        for _ in range(B):
            ch = random.randint(0, H - 1)
            cw = random.randint(0, W - 1)
            dist = torch.sqrt((a - ch) ** 2 + (b - cw) ** 2) / Dmax
            masks.append(dist)
        mask = torch.stack(masks, dim=0)
        mask = mask.unsqueeze(1).expand(-1, C, -1, -1)
        return mask

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError("Input must be [B, C, H, W].")
        B, C, H, W = x.shape
        device, dtype = x.device, x.dtype
        variants = [self._apply_frequency_filter_once(x) for _ in range(self.num_filters)]
        if len(variants) >= 2:
            x_m, x_n = variants[0], variants[1]
            mask = self._continuous_mask_batch(B, C, H, W, device, dtype)
            x_aug = mask * x_m + (1.0 - mask) * x_n
        else:
            x_aug = variants[0]
        if self.clamp:
            x_aug = torch.clamp(x_aug, 0.0, 1.0)
        return x_aug


# ======================== Progressive Random Convolutions (Pro-RandConv) ======================== #
# Based on: Progressive Random Convolutions for Single Domain Generalization (arXiv:2304.00424)
class RandConvBlock(nn.Module):
    """
    Random Convolution Block with deformable offsets and affine transformation.
    All parameters are sampled per forward pass (per mini-batch) as per paper.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1,
                 dilation=1, offset_scale_max=0.2, device='cuda'):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.offset_scale_max = offset_scale_max  # b^Δ in paper (0.2 for small images, 0.5 for large)
        self.device = device
        
        # Hyperparameters from paper Section 6.2
        self.sigma_w = 1.0 / np.sqrt(kernel_size ** 2 * in_channels)  # Weight initialization
        self.b_g = 1.0  # Gaussian smoothing upper bound
        self.epsilon = 1e-2  # Small value for uniform sampling
        self.sigma_gamma = 0.5  # σ^γ for contrast diversification
        self.sigma_beta = 0.5   # σ^β for contrast diversification

    def _sample_gaussian_smoothed_weight(self, device):
        """Sample weight with Gaussian smoothing (per batch as per paper)."""
        # Sample base weight
        weight = torch.normal(
            mean=0.0,
            std=self.sigma_w,
            size=(self.out_channels, self.in_channels, self.kernel_size, self.kernel_size),
            device=device,
        )
        
        # Sample Gaussian smoothing scale per batch (σ^g ~ U(ε, b^g))
        sigma_g = torch.empty((), device=device).uniform_(self.epsilon, self.b_g)
        
        # Create Gaussian filter
        center = self.kernel_size // 2
        gaussian_filter = torch.zeros(
            (self.kernel_size, self.kernel_size),
            device=device,
            dtype=torch.float32
        )
        for i in range(self.kernel_size):
            for j in range(self.kernel_size):
                gaussian_filter[i, j] = torch.exp(
                    -((i - center) ** 2 + (j - center) ** 2) / (2 * sigma_g ** 2)
                )
        
        # Apply Gaussian smoothing to weight
        weight = weight * gaussian_filter.unsqueeze(0).unsqueeze(0)
        return weight

    def forward(self, x):
        """
        Forward pass with all parameters sampled per batch.
        
        Args:
            x: (B, C, H, W) input image tensor
        sachindu
        Returns:
            augmented_image: (B, C, H, W) augmented image tensor
        """
        device = x.device
        b, c, h, w = x.shape

        # 1. Sample weight with Gaussian smoothing (per batch)
        weight = self._sample_gaussian_smoothed_weight(device)

        # 2. Sample deformable offsets (per batch)
        # Offset scale: U(ε, b^Δ) as per paper Section 6.2
        offset_std = torch.empty((), device=device).uniform_(self.epsilon, self.offset_scale_max)
        offsets = torch.randn(
            b,
            2 * self.kernel_size * self.kernel_size,
            h,
            w,
            device=device,
        ) * offset_std

        # 3. Deformable convolution (texture diversification) - applies geometric transform
        deform_out = ops.deform_conv2d(
            x,
            offsets,
            weight,
            padding=self.padding,
            dilation=self.dilation,
            stride=self.stride,
        )

        # 4. Standardization
        standardized = (deform_out - deform_out.mean(dim=(2, 3), keepdim=True)) / (
            deform_out.std(dim=(2, 3), keepdim=True) + 1e-8
        )

        # 5. Affine transformation (contrast diversification)
        # γ ~ N(0, 0.5²), β ~ N(0, 0.5²) as per paper
        gamma = torch.normal(mean=0.0, std=self.sigma_gamma, size=(), device=device)
        beta = torch.normal(mean=0.0, std=self.sigma_beta, size=(), device=device)
        affined = standardized * gamma + beta

        # 6. Non-linearity
        x_aug = torch.tanh(affined)
        
        return x_aug


class ProgRandConvBlock(nn.Module):
    """
    Progressive Random Convolution Block.
    Recursively stacks random convolution layers (1 to L_max) with same structure.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, l_max=10, 
                 offset_scale_max=0.2, device='cuda'):
        """
        Args:
            in_channels: Input channels
            out_channels: Output channels  
            kernel_size: Convolution kernel size (default 3)
            l_max: Maximum number of progressive layers (paper recommends 10)
            offset_scale_max: Maximum offset scale (0.2 for small images, 0.5 for large)
            device: Device to run on
        """
        super().__init__()
        self.l_max = l_max
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.offset_scale_max = offset_scale_max
        self.device = device
        
        # Create block (will be used with same structure, but weights re-sampled each forward)
        self.block = RandConvBlock(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            offset_scale_max=offset_scale_max,
            device=device,
        )

    def forward(self, x):
        """
        Progressive forward: stack 1 to L_max layers with same structure.
        Each layer re-samples all parameters (weights, offsets, gamma, beta).
        
        Args:
            x: (B, C, H, W) input image tensor
        
        Returns:
            augmented_image: (B, C, H, W) augmented image tensor
        """
        # Sample number of layers uniformly from [1, L_max]
        n_layers = np.random.randint(1, self.l_max + 1)
        
        # Progressive stacking: same structure, but parameters re-sampled each layer
        for _ in range(n_layers):
            x = self.block(x)
        
        return x


# ======================== SSC Descriptor (Smoothing) ======================== #
class SSCDescriptor(nn.Module):
    """
    SSC (Smoothing) Descriptor for image smoothing using average pooling.
    """
    def __init__(self, scale_pool=[1, 5], device='cpu'):
        super(SSCDescriptor, self).__init__()
        self.scale_pool = scale_pool
        # Note: device parameter kept for API consistency, but actual device comes from input tensor
    
    def forward(self, x):
        """
        Apply smoothing using average pooling.
        
        Args:
            x: (B, C, H, W) input tensor
        
        Returns:
            smoothed: (B, C, H, W) smoothed tensor
        """
        # Use the larger scale from scale_pool (typically 5)
        kernel_size = self.scale_pool[1] if len(self.scale_pool) > 1 else self.scale_pool[0]
        ssc_descriptor = F.avg_pool2d(x, kernel_size=kernel_size, stride=1, padding=kernel_size//2)
        return ssc_descriptor


# ======================== GIN + Smoothing (Combined Augmentation) ======================== #
class GINSmoothing(nn.Module):
    """
    Combined GIN + Smoothing augmentation.
    Applies GIN augmentation first, then passes output through SSC smoothing descriptor.
    Pipeline: Input → GIN → SSC → Output
    """
    def __init__(self, device='cpu', gin_scale_pool=[1, 3], gin_n_layer=4, 
                 ssc_scale_pool=[1, 5], gin_out_norm='frob', gin_use_custom_block=True):
        """
        Args:
            device: Device to run on
            gin_scale_pool: Scale pool for GIN layers
            gin_n_layer: Number of layers in GIN
            ssc_scale_pool: Scale pool for SSC descriptor
            gin_out_norm: Normalization method for GIN ('frob' or None)
            gin_use_custom_block: Whether to use custom GIN blocks
        """
        super(GINSmoothing, self).__init__()
        self.device = device
        
        # Import GIN classes from gin module
        from gin import GINGroupConv
        
        # Initialize GIN model
        self.gin_model = GINGroupConv(
            out_channel=1,
            in_channel=1,
            interm_channel=2,
            scale_pool=gin_scale_pool,
            n_layer=gin_n_layer,
            out_norm=gin_out_norm,
            use_custom_block=gin_use_custom_block,
            device=device
        ).to(device)
        
        # Initialize SSC descriptor (no parameters, but moved to device for consistency)
        self.ssc_descriptor = SSCDescriptor(
            scale_pool=ssc_scale_pool,
            device=device
        ).to(device)
    
    def forward(self, x):
        """
        Apply GIN then SSC smoothing.
        
        Args:
            x: (B, C, H, W) input image tensor
        
        Returns:
            augmented: (B, C, H, W) augmented image tensor
        """
        # Step 1: Apply GIN augmentation
        gin_output = self.gin_model(x)
        
        # Step 2: Apply SSC smoothing to GIN output
        ssc_output = self.ssc_descriptor(gin_output)
        
        return ssc_output


@dataclass
class AugmentationConfig:
    use_gin: bool
    use_freesdg: bool
    use_raffesdg: bool
    use_prorandconv: bool
    use_gin_smoothing: bool


def describe_augmentations(config: AugmentationConfig) -> str:
    enabled = []
    if config.use_gin:
        enabled.append("GIN")
    if config.use_freesdg:
        enabled.append("FreeSDG")
    if config.use_raffesdg:
        enabled.append("RaffeSDG")
    if config.use_prorandconv:
        enabled.append("ProgRandConv")
    if config.use_gin_smoothing:
        enabled.append("GIN+Smoothing")
    return ", ".join(enabled) if enabled else "None"


def build_augmentation_pipeline(
    config: AugmentationConfig,
    device: torch.device,
) -> List:
    pipeline: List = []
    if config.use_freesdg:
        pipeline.append(FreeSDG(device=str(device)))
    if config.use_raffesdg:
        pipeline.append(RaffeSDGFreeAug())
    if config.use_prorandconv:
        pipeline.append(ProgRandConvBlock(
            in_channels=1,
            out_channels=1,
            kernel_size=3,
            l_max=6,  # Paper recommends 10, but 6 is a good tradeoff for computation
            offset_scale_max=0.2,  # 0.2 for small images (medical slices), 0.5 for large
            device=str(device)
        ))
    if config.use_gin_smoothing:
        pipeline.append(GINSmoothing(
            device=str(device),
            gin_scale_pool=[1, 3],
            gin_n_layer=4,
            ssc_scale_pool=[1, 5],
            gin_out_norm='frob',
            gin_use_custom_block=True
        ))
    return pipeline

