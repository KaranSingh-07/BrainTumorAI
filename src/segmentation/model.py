import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        return self.conv(x)

class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        """
        F_g: number of feature maps of the gating signal (from decoder)
        F_l: number of feature maps of the skip connection (from encoder)
        F_int: number of intermediate feature maps
        """
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        
        return x * psi

class UpConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # Bilinear upsampling preferred
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        return self.up(x)

class AttentionUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, init_features=64):
        super().__init__()
        
        features = init_features
        
        # Encoder
        self.encoder1 = ConvBlock(in_channels, features)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.encoder2 = ConvBlock(features, features * 2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.encoder3 = ConvBlock(features * 2, features * 4)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.encoder4 = ConvBlock(features * 4, features * 8)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Bottleneck
        self.bottleneck = ConvBlock(features * 8, features * 16)
        
        # Decoder 4
        self.upconv4 = UpConv(features * 16, features * 8)
        self.att4 = AttentionGate(F_g=features * 8, F_l=features * 8, F_int=features * 4)
        self.decoder4 = ConvBlock(features * 16, features * 8)
        
        # Decoder 3
        self.upconv3 = UpConv(features * 8, features * 4)
        self.att3 = AttentionGate(F_g=features * 4, F_l=features * 4, F_int=features * 2)
        self.decoder3 = ConvBlock(features * 8, features * 4)
        
        # Decoder 2
        self.upconv2 = UpConv(features * 4, features * 2)
        self.att2 = AttentionGate(F_g=features * 2, F_l=features * 2, F_int=features)
        self.decoder2 = ConvBlock(features * 4, features * 2)
        
        # Decoder 1
        self.upconv1 = UpConv(features * 2, features)
        self.att1 = AttentionGate(F_g=features, F_l=features, F_int=features // 2)
        self.decoder1 = ConvBlock(features * 2, features)
        
        # Output
        self.out_conv = nn.Conv2d(features, out_channels, kernel_size=1)
        
    def forward(self, x):
        # Encoder
        e1 = self.encoder1(x)
        e2 = self.encoder2(self.pool1(e1))
        e3 = self.encoder3(self.pool2(e2))
        e4 = self.encoder4(self.pool3(e3))
        
        # Bottleneck
        b = self.bottleneck(self.pool4(e4))
        
        # Decoder
        d4 = self.upconv4(b)
        x4 = self.att4(g=d4, x=e4)
        d4 = torch.cat((x4, d4), dim=1)
        d4 = self.decoder4(d4)
        
        d3 = self.upconv3(d4)
        x3 = self.att3(g=d3, x=e3)
        d3 = torch.cat((x3, d3), dim=1)
        d3 = self.decoder3(d3)
        
        d2 = self.upconv2(d3)
        x2 = self.att2(g=d2, x=e2)
        d2 = torch.cat((x2, d2), dim=1)
        d2 = self.decoder2(d2)
        
        d1 = self.upconv1(d2)
        x1 = self.att1(g=d1, x=e1)
        d1 = torch.cat((x1, d1), dim=1)
        d1 = self.decoder1(d1)
        
        # Output (no sigmoid here, we use BCEWithLogitsLoss during training)
        out = self.out_conv(d1)
        
        return out
