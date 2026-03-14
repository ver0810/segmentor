import pandas as pd

# 读取 CSV 文件
file_path = 'vit_base_patch16_384_82/segmentation_stats.csv'  # 替换为你的文件路径
output_path = 'result.txt'  # 保存结果的文件路径
df = pd.read_csv(file_path)

# 统计每行 class 的数量
df['class_count'] = df[['class1', 'class2', 'class3', 'class4']].sum(axis=1)

# 按 class_count 分组统计数量
class_counts = df['class_count'].value_counts()

# 将结果写入 txt 文件
with open(output_path, 'w') as f:
    for num_classes in [2, 3, 4]:
        count = class_counts.get(num_classes, 0)
        result = f"文件中包含 {num_classes} 个 class 的文件数量: {count}\n"
        f.write(result)

print(f"统计结果已保存到 {output_path}")
