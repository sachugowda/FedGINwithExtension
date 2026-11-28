# dsbn_model.py
import torch
import torch.nn as nn
import torch.nn.functional as F

# ======================== DSBN BLOCKS FOR UNET ======================== #
class DomainSpecificBatchNorm2d(nn.Module):
    def __init__(self, num_features, num_domains=2, **kwargs):
        super().__init__()
        self.num_domains = num_domains
        self.bns = nn.ModuleList([nn.BatchNorm2d(num_features, **kwargs) for _ in range(num_domains)])
    
    def forward(self, x, domain_label):
        if isinstance(domain_label, int):
            idx = domain_label
        elif isinstance(domain_label, torch.Tensor):
            idx = int(domain_label[0]) if domain_label.numel() == 1 else int(domain_label[0].item())
        else:
            raise ValueError("Unsupported domain_label type")
        return self.bns[idx](x)

class DoubleConvDSBN(nn.Module):
    def __init__(self, in_channels, out_channels, num_domains=2):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = DomainSpecificBatchNorm2d(out_channels, num_domains)
        self.act1 = nn.LeakyReLU(0.2, inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = DomainSpecificBatchNorm2d(out_channels, num_domains)
        self.act2 = nn.LeakyReLU(0.2, inplace=True)
        self.drop = nn.Dropout(0.3)
    
    def forward(self, x, domain_label):
        x = self.conv1(x)
        x = self.bn1(x, domain_label)
        x = self.act1(x)
        x = self.conv2(x)
        x = self.bn2(x, domain_label)
        x = self.act2(x)
        x = self.drop(x)
        return x

class UNet_DSBN(nn.Module):
    def __init__(self, input_channels=1, n_classes=1, num_domains=2):
        super().__init__()
        self.num_domains = num_domains
        
        # Encoder
        self.enc1_conv = DoubleConvDSBN(input_channels, 32, num_domains)
        self.enc1_pool = nn.MaxPool2d(2)
        self.enc2_conv = DoubleConvDSBN(32, 64, num_domains)
        self.enc2_pool = nn.MaxPool2d(2)
        self.enc3_conv = DoubleConvDSBN(64, 128, num_domains)
        self.enc3_pool = nn.MaxPool2d(2)
        
        # Bottleneck
        self.bottleneck = DoubleConvDSBN(128, 256, num_domains)
        
        # Decoder
        self.upconv3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = DoubleConvDSBN(256, 128, num_domains)
        self.upconv2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = DoubleConvDSBN(128, 64, num_domains)
        self.upconv1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = DoubleConvDSBN(64, 32, num_domains)
        
        # Output Layer
        self.out_layer = nn.Conv2d(32, n_classes, kernel_size=1)
        
        # Initialize weights
        self.apply(self._init_weights)

    def forward(self, x, domain_label):
        # Encoder
        enc1 = self.enc1_conv(x, domain_label)
        enc1p = self.enc1_pool(enc1)
        enc2 = self.enc2_conv(enc1p, domain_label)
        enc2p = self.enc2_pool(enc2)
        enc3 = self.enc3_conv(enc2p, domain_label)
        enc3p = self.enc3_pool(enc3)
        
        # Bottleneck
        bottleneck = self.bottleneck(enc3p, domain_label)
        
        # Decoder with Skip Connections
        dec3 = self.upconv3(bottleneck)
        dec3 = F.interpolate(dec3, size=enc3.shape[2:], mode="bilinear", align_corners=False)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.dec3(dec3, domain_label)
        
        dec2 = self.upconv2(dec3)
        dec2 = F.interpolate(dec2, size=enc2.shape[2:], mode="bilinear", align_corners=False)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.dec2(dec2, domain_label)
        
        dec1 = self.upconv1(dec2)
        dec1 = F.interpolate(dec1, size=enc1.shape[2:], mode="bilinear", align_corners=False)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.dec1(dec1, domain_label)
        
        # Output layer with size matching the input
        output = self.out_layer(dec1)
        output = F.interpolate(output, size=x.shape[2:], mode="bilinear", align_corners=False)
        
        return output

    @staticmethod
    def _init_weights(m):
        """Improved Weight Initialization"""
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, nonlinearity="leaky_relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
