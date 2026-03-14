import pandas as pd

# 加载 CSV 文件
def load_csv(file_path):
    return pd.read_csv(file_path)

# 加载 False Negatives 列表（假阴性文件名列表）
def load_false_negatives(fp_file):
    with open(fp_file, 'r') as f:
        return [line.strip() for line in f.readlines()]

# 获取假阴性文件的真实类别
def get_false_negatives(true_file, pred_file, fn_file, output_file):
    # 加载预测和真实标签数据
    pred_df = load_csv(pred_file)
    true_df = load_csv(true_file)

    # 加载 False Negatives 文件列表
    false_negatives = load_false_negatives(fn_file)

    # 将预测和真实标签数据合并，基于文件名进行连接
    merged_df = pd.merge(pred_df, true_df, on="filename", how="left", suffixes=("_pred", "_true"))

    # 仅筛选出假阴性（真实为缺陷但预测为正常）的文件
    fn_df = merged_df[
        (merged_df['filename'].isin(false_negatives)) &
        (merged_df[['class1_pred', 'class2_pred', 'class3_pred', 'class4_pred']].sum(axis=1) == 0) &  # 预测为正常
        (merged_df[['class1_true', 'class2_true', 'class3_true', 'class4_true']].sum(axis=1) > 0)  # 真实为缺陷
    ]

    # 获取真实类别
    fn_df['true_class'] = fn_df[[f'class{i}_true' for i in range(1, 5)]].idxmax(axis=1).apply(lambda x: x.split('_')[0])

    # 只保留 filename 和 true_class
    fn_df = fn_df[['filename', 'true_class']]

    # 保存到新的 CSV 文件
    fn_df.to_csv(output_file, index=False)
    print(f"Output saved to {output_file}")


# 示例用法
root_file = 'vit_base_patch16_384_focal2'
true_file = '/home/pc/DATA/kaggle/image_class_val.csv'  # 真实标签 CSV 文件
pred_file = f'{root_file}/segmentation_stats_threshold.csv'  # 预测结果 CSV 文件
fn_file = f'{root_file}/False Negatives.txt'  # 假阴性文件列表
output_file = f'{root_file}/false_negatives_with_true_class.csv'  # 输出文件

# 调用函数生成结果
get_false_negatives(true_file, pred_file, fn_file, output_file)
