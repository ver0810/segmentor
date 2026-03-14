import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 设置文件路径和输出路径
log_file_path = "vit_base_patch16_384/log.txt"
output_dir = "vit_base_patch16_384/visualizations"
os.makedirs(output_dir, exist_ok=True)

# 初始化数据字典
data = {
    "epoch": [],
    "train_loss": [],
    "train_learning_rate": [],
    "val_pixel_accuracy": [],
    "val_mean_accuracy": [],
    "val_mean_iou": []
}

# 读取并解析log.txt文件
with open(log_file_path, "r") as file:
    for line in file:
        try:
            log_entry = json.loads(line)
            data["epoch"].append(log_entry.get("epoch", None))
            data["train_loss"].append(log_entry.get("train_loss", None))
            data["train_learning_rate"].append(log_entry.get("train_learning_rate", None))
            data["val_pixel_accuracy"].append(log_entry.get("val_pixel_accuracy", None))
            data["val_mean_accuracy"].append(log_entry.get("val_mean_accuracy", None))
            data["val_mean_iou"].append(log_entry.get("val_mean_iou", None))
        except json.JSONDecodeError:
            print(f"Skipping invalid line: {line}")

# 函数：绘制图表并保存
def plot_and_save(x, y, xlabel, ylabel, title, filename):
    plt.figure(figsize=(10, 6))
    plt.plot(x, y, marker="o")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, filename))
    plt.close()

# 绘制并保存训练损失
plot_and_save(
    data["epoch"],
    data["train_loss"],
    "Epoch",
    "Train Loss",
    "Training Loss Over Epochs",
    "train_loss.png"
)

# 绘制并保存学习率
plot_and_save(
    data["epoch"],
    data["train_learning_rate"],
    "Epoch",
    "Learning Rate",
    "Learning Rate Over Epochs",
    "learning_rate.png"
)

# 绘制并保存验证像素准确率
if any(data["val_pixel_accuracy"]):
    plot_and_save(
        data["epoch"],
        data["val_pixel_accuracy"],
        "Epoch",
        "Validation Pixel Accuracy",
        "Validation Pixel Accuracy Over Epochs",
        "val_pixel_accuracy.png"
    )

# 绘制并保存验证平均准确率
if any(data["val_mean_accuracy"]):
    plot_and_save(
        data["epoch"],
        data["val_mean_accuracy"],
        "Epoch",
        "Validation Mean Accuracy",
        "Validation Mean Accuracy Over Epochs",
        "val_mean_accuracy.png"
    )

# 绘制并保存验证平均IOU
if any(data["val_mean_iou"]):
    plot_and_save(
        data["epoch"],
        data["val_mean_iou"],
        "Epoch",
        "Validation Mean IoU",
        "Validation Mean IoU Over Epochs",
        "val_mean_iou.png"
    )

print(f"Visualizations saved in folder: {output_dir}")
