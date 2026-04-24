import os
import xarray as xr
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, desc: x

def analyze_nan_profile(raw_dir="./data/raw", output_dir="./data/analysis"):
    """
    终极版扫描脚本：同步检查 3600s 和 600s 文件的 NaN 比例，
    用于指导 2D UNet 的高度层裁剪 (ROI Cropping)。
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    all_files = os.listdir(raw_dir)
    files_X = [f for f in all_files if f.endswith('3600s.nc')]
    
    if not files_X:
        print(f"❌ 在 {raw_dir} 下没有找到 3600s.nc 文件！")
        return

    print(f"🔍 开始同步扫描 {len(files_X)} 天的 3600s (低频) 和 600s (高频) 数据质量...")
    
    num_layers = 260
    # 用于累加每个高度层的总数据点数和 NaN 点数
    total_counts = np.zeros(num_layers, dtype=np.int64)
    nan_counts = np.zeros(num_layers, dtype=np.int64)

    valid_files = 0

    for f_X in tqdm(files_X, desc="扫描进度"):
        f_Y = f_X.replace('3600s.nc', '600s.nc')
        if f_Y not in all_files:
            continue
            
        try:
            with xr.open_dataset(os.path.join(raw_dir, f_X)) as ds_X, \
                 xr.open_dataset(os.path.join(raw_dir, f_Y)) as ds_Y:
                 
                for station_idx in range(6):
                    u_X = ds_X['u'].isel(station=station_idx).values
                    v_X = ds_X['v'].isel(station=station_idx).values
                    u_Y = ds_Y['u'].isel(station=station_idx).values
                    v_Y = ds_Y['v'].isel(station=station_idx).values
                    
                    # 排除全天彻底死机的雷达 (这不算高度层本身的质量问题)
                    if np.isnan(u_X).all() and np.isnan(u_Y).all():
                        continue
                        
                    # 计算 X (24步) 和 Y (144步) 在各个高度层的 NaN 掩码
                    nan_in_X = np.isnan(u_X) | np.isnan(v_X)  # shape: [24, 260]
                    nan_in_Y = np.isnan(u_Y) | np.isnan(v_Y)  # shape: [144, 260]
                    
                    # 沿着时间维度 (axis=0) 累加 NaN 数量，并加到全局统计中
                    nan_counts += nan_in_X.sum(axis=0) + nan_in_Y.sum(axis=0)
                    total_counts += u_X.shape[0] + u_Y.shape[0] # 理论上是 24 + 144 = 168 个点
                    
            valid_files += 1
        except Exception as e:
            # 遇到损坏的文件直接跳过
            continue

    print(f"\n✅ 扫描完成！成功深度解析了 {valid_files} 天的双频数据。")

    # ================= 计算比例 =================
    # 防止除以 0 的报错
    safe_totals = np.where(total_counts == 0, 1, total_counts)
    nan_percentages = (nan_counts / safe_totals) * 100.0

    # ================= 1. 绘制 U 型谷图 =================
    plt.figure(figsize=(14, 6))
    plt.bar(range(num_layers), nan_percentages, color='royalblue', alpha=0.8)
    
    # 画几条参考线帮助决策
    plt.axhline(y=10, color='r', linestyle='--', alpha=0.5, label='10% NaN (警戒线)')
    plt.axhline(y=5, color='g', linestyle='--', alpha=0.5, label='5% NaN (优质线)')
    
    plt.title('Vertical Profile of Missing Data (NaN Percentage over ~6 Years)', fontsize=16)
    plt.xlabel('Height Layer Index (0 to 259)', fontsize=12)
    plt.ylabel('NaN Percentage (%)', fontsize=12)
    plt.xlim(-5, 265)
    plt.ylim(0, 105)
    plt.grid(axis='y', linestyle='--', alpha=0.3)
    plt.legend()
    
    plot_path = os.path.join(output_dir, 'nan_profile.png')
    plt.savefig(plot_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"📈 缺失值 U 型谷分布图已保存至: {plot_path}")

    # ================= 2. 导出 CSV 详细数据 =================
    csv_path = os.path.join(output_dir, 'nan_profile.csv')
    with open(csv_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Layer_Index', 'NaN_Percentage(%)', 'Valid_Data_Count', 'Total_Count'])
        for i in range(num_layers):
            writer.writerow([i, f"{nan_percentages[i]:.2f}", total_counts[i] - nan_counts[i], total_counts[i]])
            
    print(f"📁 详细数据表已保存至: {csv_path}\n")

    # ================= 3. 智能推荐算法 =================
    # 尝试寻找最佳的 192 层、128 层和 256 层连续区间
    print("💡 【智能裁剪推荐】(寻找最干净的连续区间)")
    for target_layers in [256, 192, 128]:
        # 如果目标层数超过了总层数，直接跳过
        if target_layers > num_layers:
            continue
            
        best_start = 0
        min_avg_nan = 100.0
        
        # 滑动窗口扫描
        for start_idx in range(num_layers - target_layers + 1):
            avg_nan = np.mean(nan_percentages[start_idx : start_idx + target_layers])
            if avg_nan < min_avg_nan:
                min_avg_nan = avg_nan
                best_start = start_idx
                
        print(f" 🔹 如果 2D-UNet 想保留 {target_layers} 层:")
        print(f"    👉 推荐切片: [{best_start} : {best_start + target_layers}]")
        print(f"    📉 该区间平均 NaN 比例: {min_avg_nan:.2f}%")
        print(f"    💻 修改预处理代码: START_H = {best_start}, END_H = {best_start + target_layers}\n")

if __name__ == "__main__":
    analyze_nan_profile()