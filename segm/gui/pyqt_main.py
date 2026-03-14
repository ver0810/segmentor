from segm.pyqt_getClassName import get_ClassName, print_one
from segm.pyqt_getSegImage import run_segmentation
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# 主要是两个函数 get_ClassName 输入图片地址 输出result
# result 中有filename dec_result(seg二分的结果 1有瑕疵 0无瑕疵） 以及用阈值决定的各种缺陷的存在
# run_segmentation 输入图片地址 返回的是3张图（原始图、分割图、叠加图）

image_path = "images/5d0b67f94.jpg"
result = get_ClassName(image_path)

# 打印结果
print("\n===== 预测结果 =====")
print(f"文件名: {result['filename']}")
print(f"检测结果: {'有瑕疵' if result['dec_result'] == 1 else '无瑕疵 '}")
print("类别检测结果:")
for i in range(1, 5):
    print(f"  - 类别 {i}: {'存在' if result[f'class{i}'] else '不存在'}")
print("===================\n")

# 获取分割结果图像
result_img = run_segmentation(image_path)

# 处理图像维度，适配matplotlib显示
if result_img is not None:
    # 1. 若返回的是3张图（原始图、分割图、叠加图），取其中一张（例如取第3张叠加图）
    #    这里的索引0/1/2分别对应3张图，根据实际需求选择
    single_img = result_img[2]  # 假设0:原始图，1:分割图，2:叠加图

    # 2. 去除可能的单维度（例如批次维度）
    single_img = np.squeeze(single_img)  # 压缩形状中的1维度

    # 3. 确保通道维度在最后（若原始是通道在前，需转置）
    if single_img.shape[0] in [3, 4]:  # 若通道在第一维（如(3, H, W)）
        single_img = single_img.transpose(1, 2, 0)  # 转为(H, W, 3)

    # 4. 检查形状是否符合要求（应为(H, W, 3)）
    print(f"处理后图像形状: {single_img.shape}")

    # 5. 显示图像
    plt.figure(figsize=(10, 6))
    plt.imshow(single_img)
    plt.title("分割结果图像")
    plt.axis('off')
    plt.tight_layout()
    plt.show()
else:
    print("无法获取分割结果图像，展示失败")

print_one()