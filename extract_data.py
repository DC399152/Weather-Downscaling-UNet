import os
import tarfile

def extract_all_targz():
    raw_dir = "./data/raw"
    
    # 检查目录是否存在
    if not os.path.exists(raw_dir):
        print(f"❌ 找不到目录: {raw_dir}，请确认你是否在 wind_scaling 目录下运行此脚本。")
        return

    # 找出所有的 .tar.gz 文件
    files = [f for f in os.listdir(raw_dir) if f.endswith('.tar.gz')]
    
    if not files:
        print("⚠️ 奇怪，还是没找到 .tar.gz 文件。请确认文件确实放在了 data/raw/ 下。")
        return
        
    print(f"📦 发现 {len(files)} 个压缩包，准备开始解压...\n")
    
    # 遍历解压
    for filename in files:
        filepath = os.path.join(raw_dir, filename)
        print(f"⏳ 正在解压: {filename} ...")
        
        try:
            # 使用 "r:gz" 模式专门对付 .tar.gz
            with tarfile.open(filepath, "r:gz") as tar:
                tar.extractall(path=raw_dir)
            print(f"✅ {filename} 解压成功！")
        except Exception as e:
            print(f"❌ 解压 {filename} 时出错: {e}")
            
    print("\n🎉 所有解压任务完成！去 data/raw 目录下看看你的 .nc 气象数据吧！")

if __name__ == "__main__":
    extract_all_targz()