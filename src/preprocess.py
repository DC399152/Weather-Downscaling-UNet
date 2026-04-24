# import os
# import torch
# import xarray as xr
# import numpy as np
# import traceback # 用于打印详细报错

# try:
#     from tqdm import tqdm
# except ImportError:
#     tqdm = lambda x, desc: x 

# def run_preprocessing_with_qc_and_norm(raw_dir="./data/raw", processed_dir="./data/processed"):
#     """
#     数据预处理：开启高级质量控制 (QC) + 掩码机制 + 物理归一化 + 健壮性增强
#     """
#     if not os.path.exists(processed_dir):
#         os.makedirs(processed_dir)
        
#     all_files = os.listdir(raw_dir)
#     files_X = [f for f in all_files if f.endswith('3600s.nc')]
    
#     if not files_X:
#         print(f"❌ 在 {raw_dir} 下没有找到 3600s.nc 文件！")
#         return
        
#     print(f"发现 {len(files_X)} 天的原始数据，准备提纯...\n")
    
#     # 全局风速缩放常数
#     SCALE_FACTOR = 50.0 
    
#     valid_samples_count = 0
    
#     for file_X in tqdm(files_X, desc="转换进度"):
#         file_Y = file_X.replace('3600s.nc', '600s.nc')
#         if file_Y not in all_files:
#             continue
            
#         try:
#             date_str = file_X.split('_')[3][:8]
#         except Exception:
#             date_str = "unknown_date"
            
#         try:
#             with xr.open_dataset(os.path.join(raw_dir, file_X)) as ds_X, \
#                  xr.open_dataset(os.path.join(raw_dir, file_Y)) as ds_Y:
                
#                 for station_idx in range(6):
#                     # 1. 提取并强制转换为 float32 节省内存
#                     u_X = ds_X['u'].isel(station=station_idx).values.astype(np.float32)
#                     v_X = ds_X['v'].isel(station=station_idx).values.astype(np.float32)
#                     u_Y = ds_Y['u'].isel(station=station_idx).values.astype(np.float32)
#                     v_Y = ds_Y['v'].isel(station=station_idx).values.astype(np.float32)
                    
#                     # 【改进】：极致严谨的空站跳过逻辑
#                     if np.isnan(u_X).all() or np.isnan(u_Y).all() or \
#                        np.isnan(v_X).all() or np.isnan(v_Y).all():
#                         continue
                    
#                     # ==========================================
#                     # ⚖️ 归一化模块 (Normalization)
#                     # ==========================================
#                     u_X = u_X / SCALE_FACTOR
#                     v_X = v_X / SCALE_FACTOR
#                     u_Y = u_Y / SCALE_FACTOR
#                     v_Y = v_Y / SCALE_FACTOR
                        
#                     # ==========================================
#                     # 🛡️ Quality Control
#                     # ==========================================
                    
#                     # --- 处理目标答案 Y ---
#                     suspect_warn_Y = ds_Y['flag_suspect_retrieval_warn'].isel(station=station_idx).values
#                     low_signal_warn_Y = ds_Y['flag_low_signal_warn'].isel(station=station_idx).values
                    
#                     is_bad_Y_u = (suspect_warn_Y == 1) | (low_signal_warn_Y == 1) | np.isnan(u_Y)
#                     is_bad_Y_v = (suspect_warn_Y == 1) | (low_signal_warn_Y == 1) | np.isnan(v_Y)
                    
#                     u_Y = np.where(is_bad_Y_u, -999.0, u_Y)
#                     v_Y = np.where(is_bad_Y_v, -999.0, v_Y)
                    
#                     # --- 处理输入特征 X ---
#                     suspect_warn_X = ds_X['flag_suspect_retrieval_warn'].isel(station=station_idx).values
#                     low_signal_warn_X = ds_X['flag_low_signal_warn'].isel(station=station_idx).values
                    
#                     is_bad_X_u = (suspect_warn_X == 1) | (low_signal_warn_X == 1) | np.isnan(u_X)
#                     is_bad_X_v = (suspect_warn_X == 1) | (low_signal_warn_X == 1) | np.isnan(v_X)
                    
#                     u_X = np.where(is_bad_X_u, 0.0, u_X)
#                     v_X = np.where(is_bad_X_v, 0.0, v_X)
                    
#                     # ==========================================
                    
#                     # 3. 维度重塑与张量化
#                     tensor_X = torch.tensor(np.stack([u_X.T, v_X.T], axis=0), dtype=torch.float32)
#                     tensor_Y = torch.tensor(np.stack([u_Y.T, v_Y.T], axis=0), dtype=torch.float32)
                    
#                     # 4. 保存到硬盘
#                     save_name = f"sample_{date_str}_station_{station_idx}.pt"
#                     save_path = os.path.join(processed_dir, save_name)
                    
#                     torch.save((tensor_X, tensor_Y), save_path)
#                     valid_samples_count += 1
                    
#         except Exception as e:
#             # 【改进】：不再静默吞噬错误！只在非"文件损坏/缺变量"的罕见错误时打印
#             # 为了不刷屏，可以限制打印或者用 tqdm.write
#             tqdm.write(f"⚠️ 处理文件 {file_X} 时发生错误跳过: {str(e)}")
#             continue
            
#     print(f"\n🎉 归一化提纯完成！共生成 {valid_samples_count} 个高质量 .pt 文件。")

# if __name__ == "__main__":
#     run_preprocessing_with_qc_and_norm()
import os
import torch
import xarray as xr
import numpy as np
import traceback 

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, desc: x 

# ⚠️ 注意这里改成了 ../data 适配你的 src 文件夹层级
def run_preprocessing_with_qc_and_norm(raw_dir="./data/raw", processed_dir="./data/processed"):
    """
    数据预处理：开启高级质量控制 (QC) + 掩码机制 + 物理归一化 + ROI高度裁剪
    """
    if not os.path.exists(processed_dir):
        os.makedirs(processed_dir)
        
    all_files = os.listdir(raw_dir)
    files_X = [f for f in all_files if f.endswith('3600s.nc')]
    
    if not files_X:
        print(f"❌ 在 {raw_dir} 下没有找到 3600s.nc 文件！")
        return
        
    print(f"发现 {len(files_X)} 天的原始数据，准备提纯...\n")
    
    # 全局风速缩放常数
    SCALE_FACTOR = 50.0 
    
    # ==========================================
    # ✂️ 高度裁剪参数 (ROI Cropping)
    # ==========================================
    START_H = 5
    END_H = 197  # 197 - 5 = 192层
    
    valid_samples_count = 0
    
    for file_X in tqdm(files_X, desc="转换进度"):
        file_Y = file_X.replace('3600s.nc', '600s.nc')
        if file_Y not in all_files:
            continue
            
        try:
            date_str = file_X.split('_')[3][:8]
        except Exception:
            date_str = "unknown_date"
            
        try:
            with xr.open_dataset(os.path.join(raw_dir, file_X)) as ds_X, \
                 xr.open_dataset(os.path.join(raw_dir, file_Y)) as ds_Y:
                
                for station_idx in range(6):
                    # 1. 提取并强制转换为 float32 节省内存
                    u_X = ds_X['u'].isel(station=station_idx).values.astype(np.float32)
                    v_X = ds_X['v'].isel(station=station_idx).values.astype(np.float32)
                    u_Y = ds_Y['u'].isel(station=station_idx).values.astype(np.float32)
                    v_Y = ds_Y['v'].isel(station=station_idx).values.astype(np.float32)
                    
                    # ==========================================
                    # 2. ✂️ 执行高度截断 (只保留 5 到 196 层)
                    # ==========================================
                    u_X = u_X[:, START_H:END_H]
                    v_X = v_X[:, START_H:END_H]
                    u_Y = u_Y[:, START_H:END_H]
                    v_Y = v_Y[:, START_H:END_H]
                    
                    # 3. 极致严谨的空站跳过逻辑 (针对裁剪后的 192 层进行判断)
                    if np.isnan(u_X).all() or np.isnan(u_Y).all() or \
                       np.isnan(v_X).all() or np.isnan(v_Y).all():
                        continue
                    
                    # ==========================================
                    # ⚖️ 归一化模块 (Normalization)
                    # ==========================================
                    u_X = u_X / SCALE_FACTOR
                    v_X = v_X / SCALE_FACTOR
                    u_Y = u_Y / SCALE_FACTOR
                    v_Y = v_Y / SCALE_FACTOR
                        
                    # ==========================================
                    # 🛡️ Quality Control (引入弹性读取，防止部分文件缺少变量报错)
                    # ==========================================
                    
                    # --- 辅助函数：安全读取警告标志位并同步裁剪 ---
                    def safe_get_warn(ds, var_name, station_idx, ref_shape):
                        if var_name in ds:
                            warn_data = ds[var_name].isel(station=station_idx).values.astype(np.float32)
                            return warn_data[:, START_H:END_H]  # ⚠️ 标志位也必须裁剪
                        else:
                            return np.zeros(ref_shape, dtype=np.float32)

                    # --- 处理目标答案 Y ---
                    suspect_warn_Y = safe_get_warn(ds_Y, 'flag_suspect_retrieval_warn', station_idx, u_Y.shape)
                    low_signal_warn_Y = safe_get_warn(ds_Y, 'flag_low_signal_warn', station_idx, u_Y.shape)
                    
                    is_bad_Y_u = (suspect_warn_Y == 1) | (low_signal_warn_Y == 1) | np.isnan(u_Y)
                    is_bad_Y_v = (suspect_warn_Y == 1) | (low_signal_warn_Y == 1) | np.isnan(v_Y)
                    
                    u_Y = np.where(is_bad_Y_u, -999.0, u_Y)
                    v_Y = np.where(is_bad_Y_v, -999.0, v_Y)
                    
                    # --- 处理输入特征 X ---
                    suspect_warn_X = safe_get_warn(ds_X, 'flag_suspect_retrieval_warn', station_idx, u_X.shape)
                    low_signal_warn_X = safe_get_warn(ds_X, 'flag_low_signal_warn', station_idx, u_X.shape)
                    
                    is_bad_X_u = (suspect_warn_X == 1) | (low_signal_warn_X == 1) | np.isnan(u_X)
                    is_bad_X_v = (suspect_warn_X == 1) | (low_signal_warn_X == 1) | np.isnan(v_X)
                    
                    u_X = np.where(is_bad_X_u, 0.0, u_X)
                    v_X = np.where(is_bad_X_v, 0.0, v_X)
                    
                    # ==========================================
                    
                    # 4. 维度重塑与张量化
                    tensor_X = torch.tensor(np.stack([u_X.T, v_X.T], axis=0), dtype=torch.float32)
                    tensor_Y = torch.tensor(np.stack([u_Y.T, v_Y.T], axis=0), dtype=torch.float32)
                    
                    # 5. 保存到硬盘
                    save_name = f"sample_{date_str}_station_{station_idx}.pt"
                    save_path = os.path.join(processed_dir, save_name)
                    
                    torch.save((tensor_X, tensor_Y), save_path)
                    valid_samples_count += 1
                    
        except Exception as e:
            tqdm.write(f"⚠️ 处理文件 {file_X} 时发生错误跳过: {str(e)}")
            continue
            
    print(f"\n🎉 归一化提纯完成！共生成 {valid_samples_count} 个高质量 2D .pt 文件 (形状 [2, 192, Time])。")

if __name__ == "__main__":
    run_preprocessing_with_qc_and_norm()