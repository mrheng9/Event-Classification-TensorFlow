import os
import h5py
import numpy as np
from pathlib import Path
import glob

def check_directory_structure(path, max_files=10):
    """检查目录结构"""
    print(f"\n{'='*60}")
    print(f"检查目录: {path}")
    print(f"{'='*60}")
    
    if not os.path.exists(path.replace('*', '').rstrip('/')):
        print(f"❌ 路径不存在: {path}")
        return [], {}
    
    # 获取所有文件
    if '*' in path:
        files = glob.glob(path)
    else:
        files = []
        for root, dirs, filenames in os.walk(path):
            for filename in filenames:
                files.append(os.path.join(root, filename))
    
    print(f"📁 总文件数: {len(files)}")
    
    # 按文件扩展名分类
    extensions = {}
    for file in files:
        ext = os.path.splitext(file)[1].lower()
        if ext not in extensions:
            extensions[ext] = []
        extensions[ext].append(file)
    
    print(f"📋 文件类型统计:")
    for ext, file_list in extensions.items():
        print(f"  {ext if ext else '无扩展名'}: {len(file_list)} 个文件")
    
    # 显示目录结构示例
    print(f"\n📂 目录结构示例 (前{min(5, len(files))}个文件):")
    for i, file in enumerate(files[:5]):
        try:
            relative_path = os.path.relpath(file, os.path.dirname(path.replace('*', '')))
            print(f"  {i+1}. {relative_path}")
        except:
            print(f"  {i+1}. {file}")
    
    return files, extensions

def check_h5_file_structure(file_path, max_datasets=20):
    """检查H5文件内部结构"""
    print(f"\n🔍 检查H5文件: {os.path.basename(file_path)}")
    print("-" * 50)
    
    try:
        with h5py.File(file_path, 'r') as f:
            print(f"📊 文件大小: {os.path.getsize(file_path) / (1024*1024):.2f} MB")
            
            def print_structure(name, obj, level=0):
                indent = "  " * level
                if isinstance(obj, h5py.Dataset):
                    print(f"{indent}📈 {name}: shape={obj.shape}, dtype={obj.dtype}")
                    if obj.size > 0 and obj.size < 1000000:  # 只显示小数据集的统计
                        try:
                            data = obj[:]
                            if np.issubdtype(data.dtype, np.number):
                                print(f"{indent}    ↳ 范围: [{np.min(data):.3f}, {np.max(data):.3f}], 均值: {np.mean(data):.3f}")
                        except:
                            pass
                elif isinstance(obj, h5py.Group):
                    print(f"{indent}📁 {name}/")
            
            print("🗂️  数据集结构:")
            f.visititems(print_structure)
            
    except Exception as e:
        print(f"❌ 读取H5文件失败: {e}")

def check_image_structure(file_path):
    """检查图像文件结构"""
    print(f"\n🖼️  检查图像目录: {os.path.basename(file_path)}")
    print("-" * 50)
    
    try:
        files_in_dir = os.listdir(file_path)
        print(f"📁 目录内文件数: {len(files_in_dir)}")
        
        # 检查文件类型
        image_files = [f for f in files_in_dir if f.endswith(('.png', '.jpg', '.jpeg'))]
        txt_files = [f for f in files_in_dir if f.endswith('.txt')]
        
        print(f"🖼️  图像文件: {len(image_files)}")
        print(f"📄 文本文件: {len(txt_files)}")
        
        # 显示文件示例
        print(f"📋 文件示例:")
        for i, file in enumerate(files_in_dir[:5]):
            file_path_full = os.path.join(file_path, file)
            size = os.path.getsize(file_path_full)
            print(f"  {i+1}. {file} ({size} bytes)")
            
        # 如果有图像文件，检查一个图像的尺寸
        if image_files:
            try:
                from PIL import Image
                sample_img_path = os.path.join(file_path, image_files[0])
                with Image.open(sample_img_path) as img:
                    print(f"📐 示例图像尺寸: {img.size} ({img.width} x {img.height})")
                    print(f"🎨 图像模式: {img.mode}")
            except Exception as e:
                print(f"⚠️  无法读取图像: {e}")
                
    except Exception as e:
        print(f"❌ 检查目录失败: {e}")

def main():
    print("🔍 数据结构检查工具")
    print("=" * 60)
    
    # 根据训练程序确定的实际数据路径
    paths = [
        # neutrino-cnn 项目使用的路径
        "/mnt/ironwolf_20t/users/zhongyi/asCroppedBlackOnWhiteImages_HTCONDOR_OUTPUT/*/*",
        # classifier-tensorflow 项目使用的路径  
        "/mnt/ironwolf_20t/users/zhongyi/preprocessed_h5",
        # 备选路径（如果上面的不存在）
        "/mnt/ironwolf_20t/users/zhongyi/asCroppedBlackOnWhiteImages_HTCONDOR_OUTPUT",
        "/mnt/ironwolf_20t/users/zhongyi"
    ]
    
    for path in paths:
        files, extensions = check_directory_structure(path)
        
        if not files:
            continue
            
        # 检查不同类型的文件
        for ext, file_list in extensions.items():
            if ext in ['.h5', '.hdf5']:
                print(f"\n🧪 H5文件详细检查 (检查前3个文件):")
                for i, file in enumerate(file_list[:3]):
                    check_h5_file_structure(file)
                    if i < len(file_list) - 1:
                        print()
                        
            elif ext in ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']:
                print(f"\n🧪 图像文件详细检查 (检查前3个文件):")
                for i, file in enumerate(file_list[:3]):
                    try:
                        from PIL import Image
                        with Image.open(file) as img:
                            print(f"📐 {os.path.basename(file)}: {img.size} ({img.width} x {img.height}), 模式: {img.mode}")
                    except Exception as e:
                        print(f"❌ 无法读取 {os.path.basename(file)}: {e}")
                    if i >= 2:  # 只检查前3个
                        break
            
            elif ext == '':  # 无扩展名文件（可能是目录）
                print(f"\n📄 无扩展名文件/目录检查 (前3个):")
                for i, file in enumerate(file_list[:3]):
                    if os.path.isdir(file):
                        check_image_structure(file)
                    else:
                        print(f"  {i+1}. {os.path.basename(file)} ({os.path.getsize(file)} bytes)")
    
    print(f"\n✅ 检查完成!")

if __name__ == "__main__":
    main()