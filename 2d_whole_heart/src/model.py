# =============================================================================
# src/model.py - 2D U-Net Model for Multi-Class Whole Heart Segmentation
# =============================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F


class UNet2D(nn.Module):
    """
    2D U-Net for Whole Heart Segmentation (Multi-Class)

    Architecture:
    - 3 encoder blocks (32 -> 64 -> 128)
    - 1 bottleneck (256)
    - 3 decoder blocks (128 -> 64 -> 32)
    - Final 1x1 conv for C-class classification
    """

    def __init__(self, input_channels=1, num_classes=8, base_filters=32, dropout=0.3):
        super().__init__()

        f = base_filters  # 32

        # Encoder
        self.enc1 = self.contract_block(input_channels, f, dropout)  # 32
        self.enc2 = self.contract_block(f, f * 2, dropout)  # 64
        self.enc3 = self.contract_block(f * 2, f * 4, dropout)  # 128

        # Bottleneck
        self.bottleneck = self.double_conv(f * 4, f * 8, dropout)  # 256

        # Decoder
        self.upconv3 = self.up_block(f * 8, f * 4, dropout)  # 128
        self.upconv2 = self.up_block(f * 4, f * 2, dropout)  # 64
        self.upconv1 = self.up_block(f * 2, f, dropout)  # 32

        # Output Layer
        self.out_layer = nn.Conv2d(f, num_classes, kernel_size=1)

        # Initialize weights
        self.apply(self._init_weights)

    def double_conv(self, in_channels, out_channels, dropout=0.3):
        """Double convolution layers."""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(dropout),
        )

    def contract_block(self, in_channels, out_channels, dropout=0.3):
        """Downsampling path with pooling."""
        return nn.Sequential(
            self.double_conv(in_channels, out_channels, dropout),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def up_block(self, in_channels, out_channels, dropout=0.3):
        """Upsampling path with skip connection."""
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            self.double_conv(out_channels * 2, out_channels, dropout),  # after concatenation
        )

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: (B, 1, H, W) - input 2D slice

        Returns:
            (B, C, H, W) - logits for C classes
        """
        # Encoder
        enc1 = self.enc1(x)  # (B, 32, H, W)
        enc2 = self.enc2(enc1)  # (B, 64, H/2, W/2)
        enc3 = self.enc3(enc2)  # (B, 128, H/4, W/4)

        # Bottleneck
        bottleneck = self.bottleneck(enc3)  # (B, 256, H/8, W/8)

        # Decoder with skip connections
        up3 = self.upconv3[0](bottleneck)  # (B, 128, H/4, W/4)
        up3 = F.interpolate(up3, size=enc3.shape[2:], mode="bilinear", align_corners=False)
        up3 = torch.cat((up3, enc3), dim=1)
        up3 = self.upconv3[1](up3)

        up2 = self.upconv2[0](up3)  # (B, 64, H/2, W/2)
        up2 = F.interpolate(up2, size=enc2.shape[2:], mode="bilinear", align_corners=False)
        up2 = torch.cat((up2, enc2), dim=1)
        up2 = self.upconv2[1](up2)

        up1 = self.upconv1[0](up2)  # (B, 32, H, W)
        up1 = F.interpolate(up1, size=enc1.shape[2:], mode="bilinear", align_corners=False)
        up1 = torch.cat((up1, enc1), dim=1)
        up1 = self.upconv1[1](up1)

        # Output layer
        output = self.out_layer(up1)  # (B, C, H, W)
        output = F.interpolate(output, size=x.shape[2:], mode="bilinear", align_corners=False)
        return output

    @staticmethod
    def _init_weights(m):
        """Improved weight initialization."""
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="leaky_relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            if m.weight is not None:
                nn.init.constant_(m.weight, 1)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def count_parameters(self):
        """Count model parameters."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


if __name__ == "__main__":
    # Quick test
    model = UNet2D(input_channels=1, num_classes=8, base_filters=32)
    x = torch.randn(2, 1, 160, 160)

    total_params, trainable_params = model.count_parameters()
    print(f"✅ 2D U-Net Model Created!")
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    print(f"   Input shape: {x.shape}")

    with torch.no_grad():
        y = model(x)
    print(f"   Output shape: {y.shape}")

