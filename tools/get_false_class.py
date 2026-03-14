import pandas as pd

# 加载 CSV 文件
def load_csv(file_path):
    return pd.read_csv(file_path)

# 加载 False Positives 列表
def load_false_positives(fp_file):
    with open(fp_file, 'r') as f:
        return [line.strip() for line in f.readlines()]

# 合并预测和真实标签
def merge_labels(pred_file, true_file, fp_file, output_file):
    # 加载预测和真实标签数据
    pred_df = load_csv(pred_file)
    true_df = load_csv(true_file)

    # 加载 False Positives 文件列表
    false_positives = load_false_positives(fp_file)

    # 将预测和真实标签数据合并，基于文件名进行连接
    merged_df = pd.merge(pred_df, true_df, on="filename", how="left", suffixes=("_pred", "_true"))

    # 仅筛选出 False Positives 的文件
    fp_df = merged_df[merged_df['filename'].isin(false_positives)]

    # 获取预测类别
    fp_df['predicted_class'] = fp_df[[f'class{i}_pred' for i in range(1, 5)]].idxmax(axis=1).apply(lambda x: x.split('_')[0])

    # 只保留 filename 和 predicted_class
    fp_df = fp_df[['filename', 'predicted_class']]

    # 保存到新的 CSV 文件
    fp_df.to_csv(output_file, index=False)
    print(f"Output saved to {output_file}")


# 示例用法
root_file = 'vit_base_patch16_384_focal2'
pred_file = f'{root_file}/segmentation_stats_threshold.csv'  # 预测结果 CSV 文件
true_file = '/home/pc/DATA/kaggle/image_class_val.csv'  # 真实标签 CSV 文件
fp_file = f'{root_file}/False Positives.txt'  # False Positives 文件列表
output_file = f'{root_file}/false_positives_with_labels.csv'  # 输出文件

# 调用函数生成结果
merge_labels(pred_file, true_file, fp_file, output_file)
