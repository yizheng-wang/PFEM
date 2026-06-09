import numpy as np
import os

def merge_datasets(file1, file2, output_file):
    """
    合并两个npz数据集文件
    """
    # 加载第一个数据集
    data1 = np.load(file1, allow_pickle=True)
    print(f"Dataset 1 loaded: {file1}")
    
    # 加载第二个数据集
    data2 = np.load(file2, allow_pickle=True)
    print(f"Dataset 2 loaded: {file2}")
    
    # 检查两个数据集的键是否相同
    keys1 = set(data1.keys())
    keys2 = set(data2.keys())
    
    if keys1 != keys2:
        print(f"Warning: Datasets have different keys!")
        print(f"Keys in {file1}: {keys1}")
        print(f"Keys in {file2}: {keys2}")
        print(f"Common keys: {keys1 & keys2}")
    
    merged_data = {}
    
    # 合并每个字段
    for key in keys1:
        if key in data2:
            # 检查是否是数组
            arr1 = data1[key]
            arr2 = data2[key]
            
            print(f"\nMerging key: {key}")
            print(f"  Shape in dataset 1: {arr1.shape}")
            print(f"  Shape in dataset 2: {arr2.shape}")
            print(f"  Data type: {arr1.dtype}")
            
            # 合并数组
            if arr1.ndim == 1 and arr2.ndim == 1:
                # 一维数组：直接拼接
                merged = np.concatenate([arr1, arr2], axis=0)
            elif arr1.ndim == 2 and arr2.ndim == 2:
                # 二维数组：按样本维度拼接
                merged = np.concatenate([arr1, arr2], axis=0)
            else:
                # 对象数组（如边界信息）：处理每个元素
                merged = np.concatenate([arr1, arr2], axis=0)
            
            print(f"  Merged shape: {merged.shape}")
            merged_data[key] = merged
        else:
            print(f"Warning: Key '{key}' not found in second dataset. Skipping.")
    
    # 保存合并后的数据集
    np.savez(output_file, **merged_data)
    print(f"\nMerged dataset saved to: {output_file}")
    
    # 验证合并结果
    merged = np.load(output_file, allow_pickle=True)
    print("\nVerification:")
    print(f"Total samples: {len(merged['coord'])}")
    
    # 打印一些统计信息
    if 'E_node' in merged:
        all_E = []
        for i in range(len(merged['E_node'])):
            all_E.extend(merged['E_node'][i])
        print(f"E statistics: mean={np.mean(all_E):.2f}, std={np.std(all_E):.2f}")
    
    if 'nu_node' in merged:
        all_nu = []
        for i in range(len(merged['nu_node'])):
            all_nu.extend(merged['nu_node'][i])
        print(f"nu statistics: mean={np.mean(all_nu):.4f}, std={np.std(all_nu):.4f}")
    
    return merged_data

# 使用示例
if __name__ == "__main__":
    file1 = "./dataset_with_node_materials_and_random_force_1000_1.npz"
    file2 = "./dataset_with_node_materials_and_random_force_1000_2.npz"
    output_file = "dataset_with_node_materials_and_random_force_2000.npz"
    
    merged_data = merge_datasets(file1, file2, output_file)
        