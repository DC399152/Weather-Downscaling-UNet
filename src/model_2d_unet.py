import torch
import torch.nn as nn

class ResBlock2D(nn.Module):
    """二维残差块：让网络更深且不易梯度消失"""
    def __init__(self, in_channels, out_channels):
        super(ResBlock2D, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # 如果输入和输出通道数不一致，需要用 1x1 卷积调整一下维度才能相加 (Skip Connection)
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += residual  # 残差连接：把原始特征加回来
        out = self.relu(out)
        return out

class SpatialTemporalUNet(nn.Module):
    """空间-时间二维UNet：同时在高度和时间维度建模"""
    def __init__(self, in_channels=2, out_channels=2):
        super(SpatialTemporalUNet, self).__init__()

        # --- 初始特征提取 ---
        self.init_conv = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

        # --- 编码器 (Encoder)：只在时间维度下采样 ---
        # MaxPool2d kernel_size=(height, time) = (2, 2) 但我们只在时间维度下采样
        self.enc1 = ResBlock2D(64, 128)
        self.pool1 = nn.MaxPool2d(kernel_size=(1, 2))  # 时间: 24 -> 12, 高度: 24 不变

        self.enc2 = ResBlock2D(128, 256)
        self.pool2 = nn.MaxPool2d(kernel_size=(1, 2))  # 时间: 12 -> 6, 高度: 24 不变

        # --- 瓶颈层 (Bottleneck) ---
        self.bottleneck = ResBlock2D(256, 256)

        # --- 解码器 (Decoder)：只在时间维度上采样 ---
        self.up1 = nn.ConvTranspose2d(256, 128, kernel_size=(1, 2), stride=(1, 2))  # 时间: 6 -> 12, 高度不变
        # 输入: 128(上采样) + 256(跳跃连接 e2) = 384
        self.dec1 = ResBlock2D(384, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=(1, 2), stride=(1, 2))  # 时间: 12 -> 24, 高度不变
        # 输入: 64(上采样) + 128(跳跃连接 e1) = 192
        self.dec2 = ResBlock2D(192, 64)

        # --- 最终时间扩频层 ---
        # Stride=(1, 6), Kernel=(1, 6)，一次性把 24 步拉伸到 144 步
        self.final_upsample = nn.ConvTranspose2d(64, out_channels, kernel_size=(1, 6), stride=(1, 6))

    def forward(self, x):
        # 1. 初始输入形状: [Batch, 2, 24, 24] (通道, 高度, 时间)
        x_init = self.init_conv(x)      # [Batch, 64, 24, 24]

        # 2. 下采样路径 (保存 e1, e2 用于跳跃连接)
        e1 = self.enc1(x_init)          # [Batch, 128, 24, 24]
        p1 = self.pool1(e1)             # [Batch, 128, 24, 12]

        e2 = self.enc2(p1)              # [Batch, 256, 24, 12]
        p2 = self.pool2(e2)             # [Batch, 256, 24, 6]

        # 3. 瓶颈层
        b = self.bottleneck(p2)         # [Batch, 256, 24, 6]

        # 4. 上采样路径 1 (拼接 e2)
        d1_up = self.up1(b)             # [Batch, 128, 24, 12]
        d1_concat = torch.cat([d1_up, e2], dim=1)  # 跳跃连接！
        d1 = self.dec1(d1_concat)       # [Batch, 128, 24, 12]

        # 5. 上采样路径 2 (拼接 e1)
        d2_up = self.up2(d1)            # [Batch, 64, 24, 24]
        d2_concat = torch.cat([d2_up, e1], dim=1)  # 跳跃连接！
        d2 = self.dec2(d2_concat)       # [Batch, 64, 24, 24]

        # 6. 最终输出扩频
        out = self.final_upsample(d2)   # [Batch, 2, 24, 144]
        return out

# ================= 独立测试脚本 =================
if __name__ == "__main__":
    print("Initializing 2D Res-UNet model...")
    model = SpatialTemporalUNet()

    # 模拟输入：[Batch, Channel=2, Height=260, Time=24]
    dummy_input = torch.randn(2, 2, 260, 24)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    dummy_input = dummy_input.to(device)

    print("Forward pass testing...")
    output = model(dummy_input)

    print("Dimension test successful!")
    print(f"   Input (coarse wind field): {dummy_input.shape}  # [Batch, 2(u/v), Height=260, Time=24]")
    print(f"   Output (high-freq wind field): {output.shape}    # [Batch, 2(u/v), Height=260, Time=144]")
