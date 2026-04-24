import torch
import torch.nn as nn

class ResBlock1D(nn.Module):
    """一维残差块：让网络更深且不易梯度消失"""
    def __init__(self, in_channels, out_channels):
        super(ResBlock1D, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        # 如果输入和输出通道数不一致，需要用 1x1 卷积调整一下维度才能相加 (Skip Connection)
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm1d(out_channels)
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

class TemporalDownscalingUNet(nn.Module):
    """时间降尺度核心网络 (1D Res-UNet)"""
    def __init__(self, in_features=520, out_features=520):
        super(TemporalDownscalingUNet, self).__init__()
        
        # --- 初始特征提取 ---
        self.init_conv = nn.Sequential(
            nn.Conv1d(in_features, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        
        # --- 编码器 (Encoder)：提取宏观天气趋势 ---
        self.enc1 = ResBlock1D(256, 512)
        self.pool1 = nn.MaxPool1d(kernel_size=2) # 时间步: 24 -> 12
        
        self.enc2 = ResBlock1D(512, 1024)
        self.pool2 = nn.MaxPool1d(kernel_size=2) # 时间步: 12 -> 6
        
        # --- 瓶颈层 (Bottleneck)：最深层的时序逻辑 ---
        self.bottleneck = ResBlock1D(1024, 1024) # 时间步: 6
        
        # --- 解码器 (Decoder)：结合宏观趋势重建细节 ---
        self.up1 = nn.ConvTranspose1d(1024, 512, kernel_size=2, stride=2) # 时间步: 6 -> 12
        # 修复：输入是 512(上采样 d1_up) + 1024(跳跃连接 e2) = 1536
        self.dec1 = ResBlock1D(1536, 512) 
        
        self.up2 = nn.ConvTranspose1d(512, 256, kernel_size=2, stride=2)
        # 修复：输入是 256(上采样 d2_up) + 512(跳跃连接 e1) = 768
        self.dec2 = ResBlock1D(768, 256) 
        
        # --- 最终时间扩频层 (核心武器) ---
        # Stride=6, Kernel=6，一次性把 24 步暴力拉伸到 144 步，同时输出 520 通道 (U+V)
        self.final_upsample = nn.ConvTranspose1d(256, out_features, kernel_size=6, stride=6)

    def forward(self, x):
        # 1. 初始输入形状: [Batch, 520, 24]
        x_init = self.init_conv(x)      # [Batch, 256, 24]
        
        # 2. 下采样路径 (保存 e1, e2 用于跳跃连接)
        e1 = self.enc1(x_init)          # [Batch, 512, 24] 
        p1 = self.pool1(e1)             # [Batch, 512, 12]
        
        e2 = self.enc2(p1)              # [Batch, 1024, 12]
        p2 = self.pool2(e2)             # [Batch, 1024, 6]
        
        # 3. 瓶颈层
        b = self.bottleneck(p2)         # [Batch, 1024, 6]
        
        # 4. 上采样路径 1 (拼接 e2)
        d1_up = self.up1(b)             # [Batch, 512, 12]
        d1_concat = torch.cat([d1_up, e2], dim=1) # 跳跃连接！
        d1 = self.dec1(d1_concat)       # [Batch, 512, 12]
        
        # 5. 上采样路径 2 (拼接 e1)
        d2_up = self.up2(d1)            # [Batch, 256, 24]
        d2_concat = torch.cat([d2_up, e1], dim=1) # 跳跃连接！
        d2 = self.dec2(d2_concat)       # [Batch, 256, 24]
        
        # 6. 最终输出扩频
        out = self.final_upsample(d2)   # [Batch, 520, 144]
        return out

# ================= 独立测试脚本 =================
if __name__ == "__main__":
    print("⏳ 正在初始化 1D Res-UNet 模型...")
    model = TemporalDownscalingUNet()
    
    # 模拟输入：2天数据，520个通道(U+V)，24小时
    dummy_input = torch.randn(2, 520, 24) 
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    dummy_input = dummy_input.to(device)
    
    print("➡️ 开始前向传播推导...")
    output = model(dummy_input)
    
    print("✅ 维度测试成功！")
    print(f"   输入 (粗略风场): {dummy_input.shape}")
    print(f"   输出 (高频风场): {output.shape}")