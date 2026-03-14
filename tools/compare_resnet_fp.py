import pandas as pd

# 读取表格数据
table2 = pd.read_csv('vit_base_patch16_384_class12cutmix_1000epoch/updated_fp.csv')

# 统计每个 true_class 和 resnet_pred_right 的情况
statistics = table2.groupby(['predicted_class', 'resnet_pred_right']).size().unstack(fill_value=0)

# 将统计数据保存到 CSV 文件
statistics.to_csv('statistics_fp_resnet.csv')

# 打印统计数据查看
print(statistics)
