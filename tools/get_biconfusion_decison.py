import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib
matplotlib.use('Agg')

# 读取CSV文件
file_name = "vit_base_patch16_384_ConvEnhancedClassifier_cutfocal"
ground_truth = pd.read_csv('/home/pc/DATA/kaggle/image_class_val_01.csv')
predictions = pd.read_csv(f'{file_name}/decision.csv')
# predictions = pd.read_csv(f'{file_name}/decision_new.csv')

# 合并数据
merged = pd.merge(ground_truth, predictions, on='filename')
print(merged.head())

# 提取真实标签和预测标签
y_true = merged['label']
y_pred = merged['dec_result']

# 将标签转换为数值类型，如果不是数值类型的话
y_true = pd.to_numeric(y_true)
y_pred = pd.to_numeric(y_pred)

# 计算混淆矩阵
cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

# 计算评价指标
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, pos_label=1)
recall = recall_score(y_true, y_pred, pos_label=1)
f1 = f1_score(y_true, y_pred, pos_label=1)

# 保存评价指标到文件
with open(f'{file_name}/decision_result_new.txt', 'w') as f:
    f.write(f'Accuracy: {accuracy:.4f}\n')
    f.write(f'Precision: {precision:.4f}\n')
    f.write(f'Recall: {recall:.4f}\n')
    f.write(f'F1-score: {f1:.4f}\n')
    f.write(f'Confusion Matrix:\n')
    f.write(f'           Predicted 0  Predicted 1\n')
    f.write(f'Actual 0    {cm[0, 0]}         {cm[0, 1]}\n')
    f.write(f'Actual 1    {cm[1, 0]}         {cm[1, 1]}\n')

# 可视化混淆矩阵
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['No Defect', 'Defect'],
            yticklabels=['No Defect', 'Defect'])
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.savefig(f'{file_name}/confusion_matrix_decision_new.png')
plt.show()
