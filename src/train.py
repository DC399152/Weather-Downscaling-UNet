import os
import re
import torch
import torch.nn as nn
import torch.nn.functional as F  # 引入 functional 模块用于计算 Masked Loss
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset
import sys
import matplotlib
matplotlib.use('Agg')  # 非交互式后端，避免阻塞
import matplotlib.pyplot as plt

# 确保 Python 能找到我们同目录下的其他文件
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from model_1d_unet import TemporalDownscalingUNet

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, desc: x


class OrderedWindProfileDataset(Dataset):
    """按日期顺序排序的数据集，避免数据泄露"""
    def __init__(self, processed_dir="./data/processed"):
        self.processed_dir = processed_dir

        # 获取所有 .pt 文件
        all_files = os.listdir(processed_dir)
        self.file_list = [f for f in all_files if f.endswith('.pt')]

        if not self.file_list:
            raise FileNotFoundError(f"❌ 在 {processed_dir} 下没找到 .pt 文件！请先运行 preprocess.py。")

        # 从文件名提取日期并排序
        # 文件名格式: sample_20220610_station_0.pt
        def extract_date(filename):
            match = re.search(r'sample_(\d{8})_station', filename)
            return int(match.group(1)) if match else 0

        # 按日期排序
        self.file_list.sort(key=extract_date)

        print(f"✅ 数据集已按日期顺序加载，共 {len(self.file_list)} 个样本")
        print(f"📅 日期范围: {self.file_list[0][:17]} ... {self.file_list[-1][:17]}")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        file_path = os.path.join(self.processed_dir, self.file_list[idx])
        tensor_X, tensor_Y = torch.load(file_path, weights_only=True)
        return tensor_X, tensor_Y

def train_model():
    # ================= 1. 全局超参数设置 =================
    BATCH_SIZE = 32         # 每次喂给显卡多少天的数据 (如果显存爆了，改小到 16 或 8)
    LEARNING_RATE = 1e-4    # 学习率：决定了模型每次修正错误的步子迈多大
    EPOCHS = 80             # 训练轮数：把所有数据反复看多少遍
    PATIENCE = 10           # 早停机制：如果连续 10 轮验证集没有进步，就提前结束训练
    
    # 自动检测并使用 GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 当前使用的计算设备: {device}\n")

    # ================= 2. 数据准备与划分 (按日期顺序) =================
    dataset = OrderedWindProfileDataset(processed_dir="./data/processed")
    total_samples = len(dataset)

    # 按日期顺序划分：前 80% 训练，后 20% 验证
    # 这样避免数据泄露，更接近实际应用场景
    train_size = int(0.8 * total_samples)
    val_size = total_samples - train_size

    # 使用 Subset 按索引顺序划分
    train_dataset = Subset(dataset, range(train_size))
    val_dataset = Subset(dataset, range(train_size, total_samples))

    # 构建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    print(f"\n📊 数据集划分 (按日期顺序):")
    print(f"   训练集: 前 {train_size} 个样本 (较早日期)")
    print(f"   验证集: 后 {val_size} 个样本 (较晚日期)")
    print(f"   总计: {total_samples} 个样本\n")

    # ================= 3. 模型与优化器 =================
    model = TemporalDownscalingUNet().to(device)
    # 注意：这里删除了 criterion = nn.MSELoss()，因为我们将在循环里手动计算掩码误差
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # 创建保存模型权重的文件夹
    save_dir = "./saved_models"
    os.makedirs(save_dir, exist_ok=True)
    best_val_loss = float('inf')
    epochs_no_improve = 0

    # 用于记录 loss 历史以便绘图
    train_losses = []
    val_losses = []

    # ================= 4. 核心训练循环 =================
    print("🚀 开始炼丹...")
    for epoch in range(EPOCHS):
        # ------ 训练阶段 ------
        model.train() # 开启训练模式 (启用 BatchNorm 等)
        train_loss = 0.0
        
        train_bar = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{EPOCHS}] Train")
        for batch_X, batch_Y in train_bar:
            # 将数据搬到显卡上
            batch_X, batch_Y = batch_X.to(device), batch_Y.to(device)
            
            # 前向传播：让模型猜高频风速
            predictions = model(batch_X)
            
            # 🛡️ 掩码损失机制 (Masked Loss) - 训练阶段
            valid_mask = (batch_Y != -999.0).float() 
            raw_loss = F.mse_loss(predictions, batch_Y, reduction='none')
            loss = (raw_loss * valid_mask).sum() / (valid_mask.sum() + 1e-8)
            
            # 反向传播：清空梯度 -> 算梯度 -> 更新权重
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * batch_X.size(0)
            train_bar.set_postfix({'Loss': f"{loss.item():.4f}"})
            
        avg_train_loss = train_loss / train_size
        train_losses.append(avg_train_loss)

        # ------ 验证阶段 ------
        model.eval() # 开启评估模式 (锁定权重不更新)
        val_loss = 0.0
        
        with torch.no_grad(): # 验证时不计算梯度，节省显存
            for batch_X, batch_Y in val_loader:
                batch_X, batch_Y = batch_X.to(device), batch_Y.to(device)
                predictions = model(batch_X)
                
                # 🛡️ 掩码损失机制 (Masked Loss) - 验证阶段 (期末考试也要公平)
                valid_mask = (batch_Y != -999.0).float() 
                raw_loss = F.mse_loss(predictions, batch_Y, reduction='none')
                loss = (raw_loss * valid_mask).sum() / (valid_mask.sum() + 1e-8)
                
                val_loss += loss.item() * batch_X.size(0)
                
        avg_val_loss = val_loss / val_size
        val_losses.append(avg_val_loss)

        print(f"📉 Epoch [{epoch+1}/{EPOCHS}] - Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        # ------ 绘制 loss 曲线 ------
        plot_loss_curve(train_losses, val_losses, save_dir)
        
        # ------ 5. 保存最佳模型 (早停机制) ------
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            save_path = os.path.join(save_dir, "best_1d_unet.pth")
            torch.save(model.state_dict(), save_path)
            print(f"🌟 发现更好的模型，已保存至 {save_path}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print(f"\n⚠️ 验证集误差连续 {PATIENCE} 轮没有下降，触发早停，结束训练！")
                break

    # 训练结束后绘制最终 loss 曲线
    plot_loss_curve(train_losses, val_losses, save_dir, final=True)

    print("\n🎉 训练全部完成！")

def plot_loss_curve(train_losses, val_losses, save_dir, final=False):
    """
    绘制训练和验证 loss 曲线

    Args:
        train_losses: 训练 loss 列表
        val_losses: 验证 loss 列表
        save_dir: 保存图片的目录
        final: 是否是最终绘制（训练结束）
    """
    plt.figure(figsize=(10, 6))

    epochs = range(1, len(train_losses) + 1)

    plt.plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    plt.plot(epochs, val_losses, 'r-', label='Val Loss', linewidth=2)

    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss (MSE)', fontsize=12)
    plt.title('Training and Validation Loss', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)

    # 标记最佳点
    if val_losses:
        best_epoch = val_losses.index(min(val_losses)) + 1
        best_val = min(val_losses)
        plt.scatter([best_epoch], [best_val], color='green', s=100, zorder=5,
                    label=f'Best: Epoch {best_epoch}')
        plt.annotate(f'{best_val:.4f}', (best_epoch, best_val),
                    textcoords="offset points", xytext=(0, 10), ha='center',
                    fontsize=10, fontweight='bold', color='green')

    plt.tight_layout()

    # 保存图片
    filename = f"loss_curve_final.png" if final else "loss_curve_current.png"
    save_path = os.path.join(save_dir, filename)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    if final:
        print(f"📊 最终 Loss 曲线已保存至: {save_path}")
    else:
        print(f"📊 Loss 曲线已更新: {save_path}")

if __name__ == "__main__":
    train_model()