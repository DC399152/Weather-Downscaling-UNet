# import os
# import re
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import torch.optim as optim
# from torch.utils.data import DataLoader, Dataset, Subset
# import sys
# import numpy as np
# import matplotlib
# matplotlib.use('Agg')  # 非交互式后端
# import matplotlib.pyplot as plt

# # 确保 Python 能找到模型定义
# current_dir = os.path.dirname(os.path.abspath(__file__))
# if current_dir not in sys.path:
#     sys.path.append(current_dir)

# from model_2d_unet import SpatialTemporalUNet

# try:
#     from tqdm import tqdm
# except ImportError:
#     tqdm = lambda x, desc: x

# # ================= 1. 数据集定义 =================
# class OrderedWindProfileDataset(Dataset):
#     def __init__(self, processed_dir="./data/processed"):
#         self.processed_dir = processed_dir
#         all_files = os.listdir(processed_dir)
#         self.file_list = [f for f in all_files if f.endswith('.pt')]
        
#         def extract_date(filename):
#             match = re.search(r'sample_(\d{8})_station', filename)
#             return int(match.group(1)) if match else 0
        
#         self.file_list.sort(key=extract_date)
#         print(f"✅ 数据集已加载，共 {len(self.file_list)} 个样本")

#     def __len__(self):
#         return len(self.file_list)

#     def __getitem__(self, idx):
#         file_path = os.path.join(self.processed_dir, self.file_list[idx])
#         tensor_X, tensor_Y = torch.load(file_path, weights_only=True)
#         return tensor_X, tensor_Y

# # ================= 2. 绘图工具函数 =================
# def plot_loss_curve(train_losses, val_losses, save_dir, final=False):
#     plt.figure(figsize=(10, 6))
#     epochs = range(1, len(train_losses) + 1)
#     plt.plot(epochs, train_losses, 'b-', label='Train MSE')
#     plt.plot(epochs, val_losses, 'r-', label='Val MSE')
#     plt.xlabel('Epoch'); plt.ylabel('Loss (MSE)')
#     plt.title('Training and Validation Loss (2D UNet)')
#     plt.legend(); plt.grid(True, alpha=0.3)
#     filename = "loss_final.png" if final else "loss_current.png"
#     plt.savefig(os.path.join(save_dir, filename), dpi=150)
#     plt.close()

# def plot_metrics_curve(val_maes, val_r2s, save_dir, final=False):
#     epochs = range(1, len(val_maes) + 1)
#     fig, ax1 = plt.subplots(figsize=(10, 6))
#     ax1.set_xlabel('Epoch')
#     ax1.set_ylabel('Val MAE (m/s)', color='tab:blue')
#     ax1.plot(epochs, val_maes, 'b-', label='Val MAE')
#     ax1.tick_params(axis='y', labelcolor='tab:blue')
#     ax1.grid(True, alpha=0.3)

#     ax2 = ax1.twinx()
#     ax2.set_ylabel('Val R²', color='tab:red')
#     ax2.plot(epochs, val_r2s, 'r-', label='Val R²')
#     ax2.tick_params(axis='y', labelcolor='tab:red')
#     plt.title('Validation MAE and R² Evolution')
#     filename = "metrics_final.png" if final else "metrics_current.png"
#     plt.savefig(os.path.join(save_dir, filename), dpi=150)
#     plt.close()

# def plot_wind_comparison(true_y, pred_y, save_dir, epoch, sample_idx=0):
#     # 1. 提取未缩放的原始张量并转为 NumPy
#     raw_true_u = true_y[sample_idx, 0].cpu().numpy()
#     raw_pred_u = pred_y[sample_idx, 0].cpu().numpy()

#     # 2. 制作掩码字典：找到真实数据中等于 -999.0 的位置 (浮点数比较用 < -900 安全)
#     invalid_mask = raw_true_u < -900.0

#     # 3. 还原物理尺度 (x50)
#     true_u = raw_true_u * 50.0
#     pred_u = raw_pred_u * 50.0

#     # 4. 🌟 关键修复：将无效区域全部设为 np.nan
#     true_u[invalid_mask] = np.nan
#     pred_u[invalid_mask] = np.nan

#     # 5. 安全地计算颜色范围 (忽略 NaN)
#     vmin = np.nanpercentile(true_u, 1)
#     vmax = np.nanpercentile(true_u, 99)

#     fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

#     # 6. 配置 Colormap，将 NaN (无效区域) 渲染为浅灰色，而不是深蓝色
#     cmap = plt.get_cmap('RdBu_r').copy()
#     cmap.set_bad(color='lightgray')

#     # 使用 'nearest' 插值显示真实的离散数据点
#     im1 = ax1.imshow(true_u, aspect='auto', origin='lower', cmap=cmap, interpolation='nearest', vmin=vmin, vmax=vmax)
#     ax1.set_title(f'True Wind Field (U) - Epoch {epoch+1}')
#     ax1.set_ylabel('Height Level')
#     fig.colorbar(im1, ax=ax1, label='m/s')

#     im2 = ax2.imshow(pred_u, aspect='auto', origin='lower', cmap=cmap, interpolation='nearest', vmin=vmin, vmax=vmax)
#     ax2.set_title(f'Predicted Wind Field (U) (Masked)')
#     ax2.set_xlabel('Time (10min steps, 144 points)')
#     ax2.set_ylabel('Height Level')
#     fig.colorbar(im2, ax=ax2, label='m/s')

#     plt.tight_layout()
#     plt.savefig(os.path.join(save_dir, f"comparison_epoch_{epoch+1}.png"), dpi=150)
#     plt.close()

# # ================= 3. 核心训练函数 =================
# def train_model():
#     BATCH_SIZE = 32
#     LEARNING_RATE = 1e-4
#     EPOCHS = 80
#     PATIENCE = 10
#     SCALE_FACTOR = 50.0

#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     dataset = OrderedWindProfileDataset()
#     train_size = int(0.8 * len(dataset))
#     train_dataset = Subset(dataset, range(train_size))
#     val_dataset = Subset(dataset, range(train_size, len(dataset)))

#     train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
#     val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

#     model = SpatialTemporalUNet().to(device)
#     optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

#     save_dir = "./saved_models"
#     os.makedirs(save_dir, exist_ok=True)
    
#     best_val_loss = float('inf')
#     epochs_no_improve = 0
#     train_losses, val_losses, val_maes, val_r2s = [], [], [], []

#     print(f"🚀 开始 2D Res-UNet 训练 (设备: {device})...")

#     for epoch in range(EPOCHS):
#         # ------ 训练阶段 ------
#         model.train()
#         running_train_loss = 0.0
#         train_bar = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{EPOCHS}] Train")
        
#         for batch_X, batch_Y in train_bar:
#             batch_X, batch_Y = batch_X.to(device), batch_Y.to(device)

#             predictions = model(batch_X)
#             valid_mask = (batch_Y != -999.0).float()
#             loss = (F.mse_loss(predictions, batch_Y, reduction='none') * valid_mask).sum() / (valid_mask.sum() + 1e-8)

#             optimizer.zero_grad()
#             loss.backward()
#             optimizer.step()
#             running_train_loss += loss.item() * batch_X.size(0)

#         avg_train_loss = running_train_loss / len(train_dataset)
#         train_losses.append(avg_train_loss)

#         # ------ 验证阶段 ------
#         model.eval()
#         val_loss_sum, val_mae_sum = 0.0, 0.0
#         total_valid_elements, sum_y, sum_y_sq, sum_res_sq = 0.0, 0.0, 0.0, 0.0

#         with torch.no_grad():
#             for batch_X, batch_Y in val_loader:
#                 batch_X, batch_Y = batch_X.to(device), batch_Y.to(device)

#                 predictions = model(batch_X)
#                 valid_mask = (batch_Y != -999.0).float()
#                 valid_count = valid_mask.sum().item()
#                 total_valid_elements += valid_count

#                 # MSE 相关
#                 raw_mse = F.mse_loss(predictions, batch_Y, reduction='none')
#                 batch_res_sq = (raw_mse * valid_mask).sum().item()
#                 sum_res_sq += batch_res_sq
#                 val_loss_sum += (batch_res_sq / (valid_count + 1e-8)) * batch_X.size(0)

#                 # MAE 相关
#                 val_mae_sum += (torch.abs(predictions - batch_Y) * valid_mask).sum().item()

#                 # R2 统计量
#                 sum_y += (batch_Y * valid_mask).sum().item()
#                 sum_y_sq += ((batch_Y ** 2) * valid_mask).sum().item()

#         avg_val_loss = val_loss_sum / len(val_dataset)
#         val_losses.append(avg_val_loss)

#         # 还原物理指标
#         phys_mae = (val_mae_sum / (total_valid_elements + 1e-8)) * SCALE_FACTOR
#         val_maes.append(phys_mae)
        
#         ss_tot = sum_y_sq - (sum_y ** 2) / (total_valid_elements + 1e-8)
#         r2 = 1.0 - (sum_res_sq / (ss_tot + 1e-8))
#         val_r2s.append(r2)

#         print(f"📊 Epoch {epoch+1}: Val MSE={avg_val_loss:.6f} | MAE={phys_mae:.3f} m/s | R²={r2:.4f}")

#         # ------ 可视化更新 ------
#         plot_loss_curve(train_losses, val_losses, save_dir)
#         plot_metrics_curve(val_maes, val_r2s, save_dir)
#         if (epoch + 1) % 5 == 0:
#             plot_wind_comparison(batch_Y, predictions, save_dir, epoch)

#         # ------ 早停与保存 ------
#         if avg_val_loss < best_val_loss:
#             best_val_loss = avg_val_loss
#             epochs_no_improve = 0
#             torch.save(model.state_dict(), os.path.join(save_dir, "best_2d_unet.pth"))
#         else:
#             epochs_no_improve += 1
#             if epochs_no_improve >= PATIENCE:
#                 print("⚠️ 触发早停"); break

#     plot_loss_curve(train_losses, val_losses, save_dir, final=True)
#     plot_metrics_curve(val_maes, val_r2s, save_dir, final=True)
#     print("🎉 训练完成！")

# if __name__ == "__main__":
#     train_model()

import os
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import matplotlib.pyplot as plt

# 确保 Python 能找到模型定义
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from model_2d_unet import SpatialTemporalUNet

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, desc: x

# ================= 1. 数据集定义 (支持动态归一化) =================
class OrderedWindProfileDataset(Dataset):
    def __init__(self, processed_dir="./data/processed_zscore_norm", norm_method="none", mean=0.0, std=1.0):
        self.processed_dir = processed_dir
        self.norm_method = norm_method
        self.mean = mean
        self.std = std
        
        all_files = os.listdir(processed_dir)
        self.file_list = [f for f in all_files if f.endswith('.pt')]
        
        def extract_date(filename):
            match = re.search(r'sample_(\d{8})_station', filename)
            return int(match.group(1)) if match else 0
        
        # 严格按时间顺序排序，确保时序降尺度不发生跨时间穿越
        self.file_list.sort(key=extract_date)
        print(f"✅ 数据集已加载，共 {len(self.file_list)} 个样本")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        file_path = os.path.join(self.processed_dir, self.file_list[idx])
        tensor_X, tensor_Y = torch.load(file_path, weights_only=True)

        # 🌟 动态归一化逻辑 (仅对有效像素点进行处理)
        if self.norm_method == "z_score":
            mask_X = (tensor_X != -999.0)
            mask_Y = (tensor_Y != -999.0)
            tensor_X[mask_X] = (tensor_X[mask_X] - self.mean) / (self.std + 1e-8)
            tensor_Y[mask_Y] = (tensor_Y[mask_Y] - self.mean) / (self.std + 1e-8)
            
        elif self.norm_method == "divide_50":
            mask_X = (tensor_X != -999.0)
            mask_Y = (tensor_Y != -999.0)
            tensor_X[mask_X] = tensor_X[mask_X] / 50.0
            tensor_Y[mask_Y] = tensor_Y[mask_Y] / 50.0

        return tensor_X, tensor_Y

# ================= 2. 绘图工具函数 =================
def plot_loss_curve(train_losses, val_losses, save_dir, final=False):
    plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_losses) + 1)
    plt.plot(epochs, train_losses, 'b-', label='Train MSE')
    plt.plot(epochs, val_losses, 'r-', label='Val MSE')
    plt.xlabel('Epoch'); plt.ylabel('Loss (MSE)')
    plt.title('Training and Validation Loss (2D UNet)')
    plt.legend(); plt.grid(True, alpha=0.3)
    filename = "loss_final.png" if final else "loss_current.png"
    plt.savefig(os.path.join(save_dir, filename), dpi=150)
    plt.close()

def plot_metrics_curve(val_maes, val_r2s, save_dir, final=False):
    epochs = range(1, len(val_maes) + 1)
    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Val MAE (m/s)', color='tab:blue')
    ax1.plot(epochs, val_maes, 'b-', label='Val MAE')
    ax1.tick_params(axis='y', labelcolor='tab:blue')
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.set_ylabel('Val R²', color='tab:red')
    ax2.plot(epochs, val_r2s, 'r-', label='Val R²')
    ax2.tick_params(axis='y', labelcolor='tab:red')
    plt.title('Validation MAE and R² Evolution')
    filename = "metrics_final.png" if final else "metrics_current.png"
    plt.savefig(os.path.join(save_dir, filename), dpi=150)
    plt.close()

def plot_wind_comparison(true_y, pred_y, save_dir, epoch, mean=0.0, std=1.0, sample_idx=0):
    raw_true_u = true_y[sample_idx, 0].cpu().numpy()
    raw_pred_u = pred_y[sample_idx, 0].cpu().numpy()

    # 制作掩码字典：找到真实数据中等于 -999.0 的位置 (浮点数比较用 < -900 安全)
    invalid_mask = raw_true_u < -900.0

    # 🌟 反归一化：物理值 = (归一化值 * 标准差) + 均值
    true_u = (raw_true_u * std) + mean
    pred_u = (raw_pred_u * std) + mean

    # 将无效区域全部设为 np.nan，绘图时显示为灰色
    true_u[invalid_mask] = np.nan
    pred_u[invalid_mask] = np.nan

    vmin = np.nanpercentile(true_u, 1)
    vmax = np.nanpercentile(true_u, 99)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad(color='lightgray')

    im1 = ax1.imshow(true_u, aspect='auto', origin='lower', cmap=cmap, interpolation='nearest', vmin=vmin, vmax=vmax)
    ax1.set_title(f'True Wind Field (U) - Epoch {epoch+1}')
    ax1.set_ylabel('Height Level')
    fig.colorbar(im1, ax=ax1, label='m/s')

    im2 = ax2.imshow(pred_u, aspect='auto', origin='lower', cmap=cmap, interpolation='nearest', vmin=vmin, vmax=vmax)
    ax2.set_title(f'Predicted Wind Field (U) (Masked)')
    ax2.set_xlabel('Time (10min steps, 144 points)')
    ax2.set_ylabel('Height Level')
    fig.colorbar(im2, ax=ax2, label='m/s')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"comparison_epoch_{epoch+1}.png"), dpi=150)
    plt.close()

# ================= 3. 核心训练函数 =================
def train_model():
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-4
    EPOCHS = 80
    PATIENCE = 10

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 🌟 1. 初始加载时不应用归一化，为计算参数做准备
    base_dataset = OrderedWindProfileDataset(norm_method="none")
    total_len = len(base_dataset)
    
    # 🌟 2. 严格按时间划分：80% Train, 10% Val, 10% Test
    train_size = int(0.8 * total_len)
    val_size = int(0.1 * total_len)
    test_size = total_len - train_size - val_size

    train_dataset = Subset(base_dataset, range(0, train_size))
    val_dataset = Subset(base_dataset, range(train_size, train_size + val_size))
    test_dataset = Subset(base_dataset, range(train_size + val_size, total_len))

    print(f"📦 数据集切分: Train={train_size}, Val={val_size}, Test={test_size}")

    # 🌟 3. 仅使用 Train 数据计算 Z-Score 参数 (严防数据泄露)
    print("🔍 正在计算训练集的物理均值和标准差...")
    sum_val, sum_sq_val, total_count = 0.0, 0.0, 0
    for idx in tqdm(range(train_size), desc="Calc Stats"):
        x, y = base_dataset[idx]  # 获取真实物理值
        valid_x, valid_y = x[x != -999.0], y[y != -999.0]
        valid_data = torch.cat([valid_x, valid_y])
        
        sum_val += valid_data.sum().item()
        sum_sq_val += (valid_data ** 2).sum().item()
        total_count += valid_data.numel()
        
    global_mean = sum_val / total_count
    global_std = np.sqrt((sum_sq_val / total_count) - (global_mean ** 2))
    print(f"✅ 统计完成！物理均值: {global_mean:.4f} m/s, 标准差: {global_std:.4f} m/s")

    # 🌟 4. 把计算好的参数注入底座 Dataset，正式开启归一化
    base_dataset.norm_method = "z_score"
    base_dataset.mean = global_mean
    base_dataset.std = global_std

    # 5. 构建 DataLoader
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = SpatialTemporalUNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    save_dir = "./saved_models/zscore_norm"
    os.makedirs(save_dir, exist_ok=True)
    
    best_val_loss = float('inf')
    epochs_no_improve = 0
    train_losses, val_losses, val_maes, val_r2s = [], [], [], []

    print(f"🚀 开始 2D Res-UNet 训练 (设备: {device})...")

    for epoch in range(EPOCHS):
        # ------ 训练阶段 ------
        model.train()
        running_train_loss = 0.0
        train_bar = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{EPOCHS}] Train")
        
        for batch_X, batch_Y in train_bar:
            batch_X, batch_Y = batch_X.to(device), batch_Y.to(device)

            predictions = model(batch_X)
            valid_mask = (batch_Y != -999.0).float()
            loss = (F.mse_loss(predictions, batch_Y, reduction='none') * valid_mask).sum() / (valid_mask.sum() + 1e-8)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_train_loss += loss.item() * batch_X.size(0)

        avg_train_loss = running_train_loss / len(train_dataset)
        train_losses.append(avg_train_loss)

        # ------ 验证阶段 ------
        model.eval()
        val_loss_sum, val_mae_sum = 0.0, 0.0
        total_valid_elements, sum_y, sum_y_sq, sum_res_sq = 0.0, 0.0, 0.0, 0.0

        with torch.no_grad():
            for batch_X, batch_Y in val_loader:
                batch_X, batch_Y = batch_X.to(device), batch_Y.to(device)

                predictions = model(batch_X)
                valid_mask = (batch_Y != -999.0).float()
                valid_count = valid_mask.sum().item()
                total_valid_elements += valid_count

                # MSE
                raw_mse = F.mse_loss(predictions, batch_Y, reduction='none')
                batch_res_sq = (raw_mse * valid_mask).sum().item()
                sum_res_sq += batch_res_sq
                val_loss_sum += (batch_res_sq / (valid_count + 1e-8)) * batch_X.size(0)

                # MAE
                val_mae_sum += (torch.abs(predictions - batch_Y) * valid_mask).sum().item()

                # R2
                sum_y += (batch_Y * valid_mask).sum().item()
                sum_y_sq += ((batch_Y ** 2) * valid_mask).sum().item()

        avg_val_loss = val_loss_sum / len(val_dataset)
        val_losses.append(avg_val_loss)

        # 🌟 还原物理指标：计算物理误差时，只乘以当前的标准差
        phys_mae = (val_mae_sum / (total_valid_elements + 1e-8)) * global_std
        val_maes.append(phys_mae)
        
        ss_tot = sum_y_sq - (sum_y ** 2) / (total_valid_elements + 1e-8)
        r2 = 1.0 - (sum_res_sq / (ss_tot + 1e-8))
        val_r2s.append(r2)

        print(f"📊 Epoch {epoch+1}: Val MSE={avg_val_loss:.6f} | MAE={phys_mae:.3f} m/s | R²={r2:.4f}")

        # ------ 可视化更新 ------
        plot_loss_curve(train_losses, val_losses, save_dir)
        plot_metrics_curve(val_maes, val_r2s, save_dir)
        if (epoch + 1) % 5 == 0:
            # 传参反归一化绘图
            plot_wind_comparison(batch_Y, predictions, save_dir, epoch, mean=global_mean, std=global_std)

        # ------ 早停与保存 ------
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), os.path.join(save_dir, "best_2d_unet.pth"))
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print("⚠️ 触发早停"); break

    plot_loss_curve(train_losses, val_losses, save_dir, final=True)
    plot_metrics_curve(val_maes, val_r2s, save_dir, final=True)
    print("🎉 验证集训练与调参完成！")

    # ================= 4. 测试集独立评估阶段 =================
    print("\n" + "="*40)
    print("🚀 开始加载 Best Model，并在【未知测试集】上进行最终验证...")
    model.load_state_dict(torch.load(os.path.join(save_dir, "best_2d_unet.pth")))
    model.eval()
    
    test_loss_sum, test_mae_sum = 0.0, 0.0
    test_valid_elements, test_sum_y, test_sum_y_sq, test_sum_res_sq = 0.0, 0.0, 0.0, 0.0
    
    with torch.no_grad():
        for batch_X, batch_Y in tqdm(test_loader, desc="Testing"):
            batch_X, batch_Y = batch_X.to(device), batch_Y.to(device)
            predictions = model(batch_X)
            valid_mask = (batch_Y != -999.0).float()
            valid_count = valid_mask.sum().item()
            test_valid_elements += valid_count

            # MSE
            raw_mse = F.mse_loss(predictions, batch_Y, reduction='none')
            batch_res_sq = (raw_mse * valid_mask).sum().item()
            test_sum_res_sq += batch_res_sq
            test_loss_sum += (batch_res_sq / (valid_count + 1e-8)) * batch_X.size(0)

            # MAE
            test_mae_sum += (torch.abs(predictions - batch_Y) * valid_mask).sum().item()

            # R2
            test_sum_y += (batch_Y * valid_mask).sum().item()
            test_sum_y_sq += ((batch_Y ** 2) * valid_mask).sum().item()

    avg_test_loss = test_loss_sum / len(test_dataset)
    test_phys_mae = (test_mae_sum / (test_valid_elements + 1e-8)) * global_std
    test_ss_tot = test_sum_y_sq - (test_sum_y ** 2) / (test_valid_elements + 1e-8)
    test_r2 = 1.0 - (test_sum_res_sq / (test_ss_tot + 1e-8))

    print(f"🌟 测试集最终成绩 (Test Set Metrics):")
    print(f"   ► MSE: {avg_test_loss:.6f}")
    print(f"   ► MAE: {test_phys_mae:.3f} m/s")
    print(f"   ► R² : {test_r2:.4f}")
    print("="*40 + "\n")

if __name__ == "__main__":
    train_model()