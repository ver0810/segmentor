import pandas as pd
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from sklearn.preprocessing import MultiLabelBinarizer

# 读取 CSV 文件
ground_truth_df = pd.read_csv('/home/pc/DATA/kaggle/image_class_val.csv')  # 替换为实际文件路径
file_path = 'vit_base_patch16_384_cutmix12_new'
predictions_df = pd.read_csv(f'{file_path}/segmentation_stats_threshold.csv')  # 替换为实际文件路径
ground_truth_df = ground_truth_df.sort_values('filename').reset_index(drop=True)
predictions_df = predictions_df.sort_values('filename').reset_index(drop=True)


# 合并 ground truth 和预测结果，以便于比较
merged_df = pd.merge(ground_truth_df, predictions_df, on='filename', suffixes=('_gt', '_pred'))


## 获得有无缺陷的二分混淆矩阵
# 二分类: 有缺陷 (1) / 无缺陷 (0)
def extract_defect_status(row, prefix):
    """提取缺陷状态 (0: 无缺陷, 1: 有缺陷)"""
    return 1 if any(row[f"class{i + 1}_{prefix}"] == 1 for i in range(4)) else 0

# 提取 ground truth 和预测的缺陷状态
ground_truth_defects = merged_df.apply(lambda row: extract_defect_status(row, 'gt'), axis=1)
predicted_defects = merged_df.apply(lambda row: extract_defect_status(row, 'pred'), axis=1)
# 混淆矩阵 (二分类: 有缺陷 vs 无缺陷)
binary_conf_matrix = confusion_matrix(ground_truth_defects, predicted_defects)
# 输出二分类混淆矩阵和性能指标
binary_accuracy = accuracy_score(ground_truth_defects, predicted_defects)
binary_precision = precision_score(ground_truth_defects, predicted_defects)
binary_recall = recall_score(ground_truth_defects, predicted_defects)
binary_f1 = f1_score(ground_truth_defects, predicted_defects)

with open(f'{file_path}/result.txt', 'w') as f:
    # 二分类混淆矩阵和性能指标
    f.write("二分类混淆矩阵 (有缺陷 vs 无缺陷):\n")
    f.write(str(binary_conf_matrix) + '\n')
    f.write("\n二分类性能指标:\n")
    f.write(f"准确率: {binary_accuracy:.4f}\n")
    f.write(f"精确率: {binary_precision:.4f}\n")
    f.write(f"召回率: {binary_recall:.4f}\n")
    f.write(f"F1 分数: {binary_f1:.4f}\n")

# 找到预测错误的文件名并分类
misclassified = merged_df[ground_truth_defects != predicted_defects]
false_positives = misclassified[(ground_truth_defects == 0) & (predicted_defects == 1)]
false_negatives = misclassified[(ground_truth_defects == 1) & (predicted_defects == 0)]

# 保存错误分类的文件名到 txt 文件
with open(f'{file_path}/False Positives.txt', 'w') as file:
    file.write("False Positives (Predicted Defective, Actually Non-Defective):\n")
    for filename in false_positives['filename']:
        file.write(f"{filename}\n")

with open(f'{file_path}/False Negatives.txt', 'w') as file:
    file.write("\nFalse Negatives (Predicted Non-Defective, Actually Defective):\n")
    for filename in false_negatives['filename']:
        file.write(f"{filename}\n")

# 可视化二分类混淆矩阵
plt.figure(figsize=(8, 6))
sns.heatmap(binary_conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=['No Defect', 'Defect'],
            yticklabels=['No Defect', 'Defect'])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Binary Confusion Matrix')

# 保存二分类混淆矩阵为图片
plt.savefig(f'{file_path}/binary_confusion_matrix.png')
plt.close()

# ---------------------------------------------------------------------------------------------------------
## 获得只有一种缺陷的多分类混淆矩阵
# 获取只有一种缺陷的样本
def filter_single_defect(df):
    df['defects'] = df[['class1', 'class2', 'class3', 'class4']].sum(axis=1)
    return df[df['defects'] == 1]

ground_truth_df_only = filter_single_defect(ground_truth_df)
predictions_df_only = filter_single_defect(predictions_df)
merged_df_only = pd.merge(ground_truth_df_only, predictions_df_only, on='filename', suffixes=('_gt', '_pred'),how='inner')

# 有缺陷分类 (class1, class2, class3, class4)
def extract_defect_classes(row, prefix):
    """提取每行缺陷的分类信息"""
    return [i + 1 for i in range(4) if row[f"class{i + 1}_{prefix}"] == 1]

# 获取 ground truth 和预测的缺陷类别
ground_truth_classes = merged_df_only.apply(lambda row: extract_defect_classes(row, 'gt'), axis=1)
ground_truth_classes = [x[0] for x in ground_truth_classes]
predicted_classes = merged_df_only.apply(lambda row: extract_defect_classes(row, 'pred'), axis=1)
predicted_classes = [x[0] for x in predicted_classes]

# 计算多分类混淆矩阵
multi_class_conf_matrix = confusion_matrix(ground_truth_classes, predicted_classes)


# 输出结果到文件

with open(f'{file_path}/result.txt', 'a') as f:
    # 多分类混淆矩阵
    f.write("\n多分类混淆矩阵 (class1, class2, class3, class4):\n")
    f.write(str(multi_class_conf_matrix) + '\n')

# 可视化多分类混淆矩阵
plt.figure(figsize=(8, 6))
sns.heatmap(multi_class_conf_matrix, annot=True, fmt='d', cmap='Blues',
            xticklabels=['class1', 'class2', 'class3', 'class4'],
            yticklabels=['class1', 'class2', 'class3', 'class4'])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Multi-class Confusion Matrix')

# 保存多分类混淆矩阵为图片
plt.savefig(f'{file_path}/multi_class_confusion_matrix.png')
plt.close()

# ------------------------------------------------------------------
# 分类别的混淆矩阵


# 定义函数提取每行缺陷的分类信息
def analyse_single_class(row, classid):
    """提取每行缺陷的分类信息"""
    if row[['class1', 'class2', 'class3', 'class4']].sum() == 0:
        return 0  # 没有缺陷
    elif row[f'class{classid}'] == 1:
        return 1  # 该类缺陷
    else:
        return 2  # 其他情况


# 定义计算混淆矩阵的函数
def calculate_confusion_matrix(ground_truth_df, predictions_df, class_id):
    """计算某一类的混淆矩阵"""
    # 应用分析函数获取每个类别的标签
    ground_truth_single_class = ground_truth_df.apply(lambda row: analyse_single_class(row, class_id), axis=1)
    predicted_single_class = predictions_df.apply(lambda row: analyse_single_class(row, class_id), axis=1)

    # 计算混淆矩阵
    cm = confusion_matrix(ground_truth_single_class, predicted_single_class, labels=[0, 1, 2])
    return cm


# 定义保存混淆矩阵图像的函数
def save_confusion_matrix_image(cm, class_id, file_name):
    """保存混淆矩阵的热图图像"""
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No Defect', f'Class {class_id} Defect', 'Other Defect'],
                yticklabels=['No Defect', f'Class {class_id} Defect', 'Other Defect'])
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.title(f'Confusion Matrix for Class {class_id}')
    plt.savefig(file_name)
    plt.close()


# 计算各个类别的混淆矩阵并保存为图片
for class_id in range(1, 5):
    cm = calculate_confusion_matrix(ground_truth_df, predictions_df, class_id)
    print(f"Class {class_id} Confusion Matrix:")
    print(cm)

    with open(f'{file_path}/result.txt', 'a') as f:
        # 多分类混淆矩阵
        f.write('\n'+f"Class {class_id} Confusion Matrix:"+'\n')
        f.write(str(cm) + '\n')

    # 保存混淆矩阵为图片
    save_confusion_matrix_image(cm, class_id, f'{file_path}/class_{class_id}_confusion_matrix.png')
    print(f'Confusion matrix for Class {class_id} saved as class_{class_id}_confusion_matrix.png\n')
