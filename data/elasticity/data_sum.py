import numpy as np

# 加载两个数据文件
data_1000 = np.load('dataset_with_node_materials_and_random_force_1000.npz', allow_pickle=True)
data_2000 = np.load('dataset_with_node_materials_and_random_force_2000.npz', allow_pickle=True)

# 合并数据
combined_data = {}

for key in data_1000.keys():
    # 如果该键在两个数据中都有
    combined_data[key] = np.concatenate([data_1000[key], data_2000[key]], axis=0)

# 保存合并后的数据
np.savez('dataset_with_node_materials_and_random_force.npz', **combined_data)

print("数据已合并并保存为 dataset_with_node_materials_and_random_force.npz")
