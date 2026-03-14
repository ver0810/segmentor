import matplotlib.pyplot as plt
import pandas as pd


def plot_step_vs_acc(file_path, save_path='vit_base_patch16_384_ConvEnhancedClassifier/step_vs_acc.png'):
    try:
        # 读取 CSV 文件
        data = pd.read_csv(file_path)
        steps = data['Step']
        acc = data['Value']

        # 绘制图表
        plt.figure(figsize=(10, 6))
        plt.plot(steps, acc, marker='o')
        plt.title('Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.grid(True)

        # 保存图表
        plt.savefig(save_path)
        print(f"图表已保存至 {save_path}")

        # 显示图表
        plt.show()
    except FileNotFoundError:
        print(f"错误: 文件 {file_path} 未找到。")
    except KeyError:
        print("错误: CSV 文件中缺少 'Step' 或 'Value' 列。")


if __name__ == "__main__":
    file_path = 'vit_base_patch16_384_ConvEnhancedClassifier/csv.csv'  # 请替换为你的实际文件路径
    plot_step_vs_acc(file_path)
