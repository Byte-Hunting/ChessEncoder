import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)

        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x

        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)

        x = self.conv2(x)
        x = self.bn2(x)

        x = x+ residual
        x = F.relu(x)

        return x
    

class chessCNNEncoder(nn.Module):
    def __init__(self, embedding_dim = 256):
        super().__init__()

        self.input_conv = nn.Conv2d(
            in_channels=18,
            out_channels=64,
            kernel_size=3,
            padding=1
        )

        self.input_bn = nn.BatchNorm2d(64)

        self.res_blocks = nn.Sequential(
            ResidualBlock(64),
            ResidualBlock(64),
            ResidualBlock(64),
            ResidualBlock(64),
            ResidualBlock(64),
            ResidualBlock(64),
        )
        # global pooling
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # projection to embedding
        self.fc = nn.Linear(64, embedding_dim)

    def forward(self, x):

        # x shape: (batch, 18, 8, 8)

        x = self.input_conv(x)
        x = self.input_bn(x)
        x = F.relu(x)

        x = self.res_blocks(x)

        x = self.global_pool(x)

        x = torch.flatten(x, 1)

        embedding = self.fc(x)    #(batch, 256)
        
        return embedding