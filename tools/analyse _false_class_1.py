import pandas as pd


# 加载 CSV 文件
def load_csv(file_path):
    return pd.read_csv(file_path)


# 统计 true_class 列中的类别数量
def count_true_class(file_path):
    # 加载数据
    df = load_csv(file_path)

    # 统计 true_class 列中的类别频数
    class_counts = df['true_class'].value_counts()  #统计假阴
    # class_counts = df['predicted_class'].value_counts()  # 统计假阳


    # 打印统计结果
    print("True Class Counts:")
    print(class_counts)

    # 可以选择将统计结果保存为 CSV 文件
    class_counts.to_csv('true_class_counts.csv', header=True)
    print("Class counts saved to 'true_class_counts.csv'")


# 示例用法
root_file = 'vit_base_patch16_384_focal2'
input_file = f'{root_file}/false_negatives_with_true_class.csv'  # 你的 CSV 文件路径
# input_file = f'{root_file}/false_positives_with_labels.csv'  # 你的 CSV 文件路径

count_true_class(input_file)
