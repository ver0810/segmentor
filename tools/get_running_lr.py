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


def plot_epoch_vs_train_learning_rate(data, save_path='vit_base_patch16_384_cutmix12_new/epoch_vs_train_learning_rate.png'):
    epochs = [item['epoch'] for item in data]
    train_learning_rate = [item['train_learning_rate'] for item in data]

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_learning_rate, marker='o')
    plt.title('Epoch vs Train Learning Rate')
    plt.xlabel('Epoch')
    plt.ylabel('Train Learning Rate')
    plt.grid(True)

    # 保存图表
    plt.savefig(save_path)
    print(f"图表已保存至 {save_path}")

    # 显示图表
    plt.show()


if __name__ == "__main__":
    file_path = 'vit_base_patch16_384_cutmix12_new/log.txt'  # 请替换为你的实际文件路径
    data = read_data_from_file(file_path)
    if data:
        plot_epoch_vs_train_learning_rate(data)
