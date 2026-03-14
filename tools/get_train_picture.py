import matplotlib.pyplot as plt
import json


def read_data_from_file(file_path):
    data = []
    try:
        with open(file_path, 'r') as file:
            for line in file:
                try:
                    json_data = json.loads(line)
                    data.append(json_data)
                except json.JSONDecodeError:
                    print(f"无法解析行: {line}")
    except FileNotFoundError:
        print(f"错误: 文件 {file_path} 未找到。")
    return data


def plot_epoch_vs_loss_dec(data, save_path='vit_base_patch16_384_ConvEnhancedClassifier/running_loss_class.png'):
    epochs = [item['epoch'] for item in data]
    train_loss_dec = [item['train_loss_dec'] for item in data]

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_loss_dec, marker='o')
    plt.title('Train ClassLoss')
    plt.xlabel('Epoch')
    plt.ylabel('Train ClassLoss ')
    plt.grid(True)

    # 保存图表
    plt.savefig(save_path)
    print(f"图表已保存至 {save_path}")

    # 显示图表
    plt.show()


if __name__ == "__main__":
    file_path = 'vit_base_patch16_384_ConvEnhancedClassifier/log.txt'  # 请替换为你的实际文件路径
    data = read_data_from_file(file_path)
    if data:
        plot_epoch_vs_loss_dec(data)
