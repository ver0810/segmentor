import os
import shutil

# 定义路径
# txt_path = 'vit_base_patch16_384_82/False Negatives.txt'  # 替换为你的 txt 文件路径
txt_path = 'vit_base_patch16_384_82/False Positives.txt'  # 替换为你的 txt 文件路径
png_folder = '/home/pc/DATA/kaggle/annotations/validation_RGB_82'  # 替换为你的 PNG 文件夹路径
jpg_folder = '/home/pc/DATA/kaggle/images/validation'  # 替换为你的 JPG 文件夹路径
# output_folder_png = os.path.join(os.path.dirname(txt_path), 'fn_mask')
output_folder_png = os.path.join(os.path.dirname(txt_path), 'fp_mask')
# output_folder_jpg = os.path.join(os.path.dirname(txt_path), 'fn_img')
output_folder_jpg = os.path.join(os.path.dirname(txt_path), 'fp_img')

# 创建 output 文件夹
os.makedirs(output_folder_png, exist_ok=True)
os.makedirs(output_folder_jpg, exist_ok=True)

# 读取 txt 文件内容
with open(txt_path, 'r') as file:
    filenames = [line.strip() for line in file if line.strip()]

# 复制文件
for name in filenames:
    png_file = os.path.join(png_folder, f"{name}.png")
    jpg_file = os.path.join(jpg_folder, f"{name}.jpg")

    # 复制 PNG 文件
    if os.path.exists(png_file):
        shutil.copy(png_file, output_folder_png)
    else:
        print(f"PNG file not found: {png_file}")

    # 复制 JPG 文件
    if os.path.exists(jpg_file):
        shutil.copy(jpg_file, output_folder_jpg)
    else:
        print(f"JPG file not found: {jpg_file}")

print("文件复制完成！")
