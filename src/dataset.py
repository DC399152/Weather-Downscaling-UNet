import os
import torch
from torch.utils.data import Dataset, DataLoader

class WindProfileDataset(Dataset):
    def __init__(self, processed_dir="./data/processed"):
        """
        极简懒加载数据集 (直接读取 .pt 文件，极低内存占用)
        """
        self.processed_dir = processed_dir
        
        # 获取目录下所有的 .pt 文件名清单
        self.file_list = [f for f in os.listdir(processed_dir) if f.endswith('.pt')]
        
        if not self.file_list:
            raise FileNotFoundError(f"❌ 在 {processed_dir} 下没找到 .pt 文件！请先运行 preprocess.py。")
            
        print(f"✅ 成功挂载硬盘数据集，共 {len(self.file_list)} 个金牌样本就绪。")

    def __len__(self):
        # 告诉 DataLoader 我们总共有多少个样本
        return len(self.file_list)

    def __getitem__(self, idx):
        # 懒加载核心：只有当被调用时，才从硬盘实时读取张量
        file_path = os.path.join(self.processed_dir, self.file_list[idx])
        tensor_X, tensor_Y = torch.load(file_path, weights_only=True)
        
        return tensor_X, tensor_Y

# ================= 自测试脚本 =================
if __name__ == "__main__":
    try:
        # 直接指向 processed 文件夹
        dataset = WindProfileDataset(processed_dir="./data/processed")
        
        # 测试硬盘读取速度
        dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
        
        for batch_X, batch_Y in dataloader:
            print("\n=== 🚀 硬盘流点火测试成功！ ===")
            print(f"模型输入 X 形状: {batch_X.shape}")
            print(f"模型目标 Y 形状: {batch_Y.shape}")
            break 
            
    except Exception as e:
        print(f"\n❌ 测试失败，错误信息: {e}")