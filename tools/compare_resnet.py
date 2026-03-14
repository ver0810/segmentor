import pandas as pd

# 读取表格1 (包含 filename, label, preds)
table1 = pd.read_csv('resnet/filename_label_pred.csv')

# 读取表格2 (包含 filename, true_class)
table2 = pd.read_csv('vit_base_patch16_384_class12cutmix_1000epoch/false_positives_with_labels.csv')

# 去除文件扩展名并创建新的列用于对比
table1['filename_noext'] = table1['filenme'].str.replace(r'\.jpg$', '', regex=True)
table2['filename_noext'] = table2['filename'].str.replace(r'\.jpg$', '', regex=True)

# 创建一个字典，以文件名为键，label 和 preds 为值
label_pred_dict = dict(zip(table1['filename_noext'], zip(table1['label'], table1['preds'])))

# 使用这个字典更新表格2，获取对应的 label 和 resnet_pred
table2['label'], table2['resnet_pred'] = zip(*table2['filename_noext'].map(label_pred_dict))

# 在表格2中增加 'resnet_pred_right' 列，比较 table1 中的 label 和 preds 是否一致
table2['resnet_pred_right'] = (table2['label'] == table2['resnet_pred']).astype(int)

# 保存更新后的表格2到 CSV 文件
table2.to_csv('updated_fp.csv', index=False)

# 打印更新后的表格2查看
print(table2)
