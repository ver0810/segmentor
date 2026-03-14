import sys
import numpy as np
import matplotlib
# from PyQt5 import QtCore, QtGui, QtWidgets
# print(sip.SIP_VERSION_STR)

matplotlib.use('Qt5Agg')  # 设置matplotlib后端为Qt5
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QPushButton, QLabel, QFileDialog,
                             QTextEdit, QTabWidget, QGroupBox, QGridLayout,
                             QMessageBox, QSplitter)
from PyQt5.QtGui import QPixmap, QImage, QFont
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PIL import Image
import time

# 导入用户提供的功能模块
from segm.pyqt_getClassName import get_ClassName
from segm.pyqt_getSegImage import run_segmentation

# 设置matplotlib中文字体
# plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]


class ProcessThread(QThread):
    """处理图像的线程，避免UI卡顿"""
    update_signal = pyqtSignal(dict, object)  # 用于传递处理结果的信号
    error_signal = pyqtSignal(str)  # 用于传递错误信息的信号

    def __init__(self, image_path):
        super().__init__()
        self.image_path = image_path

    def run(self):
        try:
            # 获取类别检测结果
            class_result = get_ClassName(self.image_path)

            # 获取分割结果图像
            seg_result = run_segmentation(self.image_path)

            # 发送结果信号
            self.update_signal.emit(class_result, seg_result)
        except Exception as e:
            self.error_signal.emit(f"处理图像时出错: {str(e)}")


class MatplotlibCanvas(FigureCanvas):
    """Matplotlib画布类，用于在PyQt中显示matplotlib图像"""

    def __init__(self, parent=None, width=5, height=4, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setParent(parent)
        self.axes.axis('off')
        self.fig.tight_layout()


class SegmentationApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.image_path = None
        self.init_ui()

    def init_ui(self):
        # 设置窗口基本属性
        self.setWindowTitle('图像分割与类别检测系统')
        self.setGeometry(100, 100, 1200, 800)

        # 创建中心部件和主布局
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        # 创建顶部控制区
        control_group = QGroupBox("控制区")
        control_layout = QHBoxLayout()

        # 选择图像按钮
        self.select_btn = QPushButton("选择图像")
        self.select_btn.clicked.connect(self.select_image)

        # 处理图像按钮
        self.process_btn = QPushButton("处理图像")
        self.process_btn.clicked.connect(self.process_image)
        self.process_btn.setEnabled(False)  # 初始禁用

        control_layout.addWidget(self.select_btn)
        control_layout.addWidget(self.process_btn)
        control_group.setLayout(control_layout)

        # 创建图像显示区
        image_group = QGroupBox("图像显示")
        image_layout = QHBoxLayout()

        # 原始图像显示
        self.original_canvas = MatplotlibCanvas(self, width=5, height=4, dpi=100)
        self.original_canvas.axes.set_title("origin image")

        # 分割图像显示
        self.segment_canvas = MatplotlibCanvas(self, width=5, height=4, dpi=100)
        self.segment_canvas.axes.set_title("seg image")

        # 叠加图像显示
        self.overlay_canvas = MatplotlibCanvas(self, width=5, height=4, dpi=100)
        self.overlay_canvas.axes.set_title("mix image")

        # 使用分割器让图像区域可调整大小
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self.original_canvas)
        splitter.addWidget(self.segment_canvas)
        splitter.addWidget(self.overlay_canvas)

        image_layout.addWidget(splitter)
        image_group.setLayout(image_layout)

        # 创建结果显示区
        result_group = QGroupBox("检测结果")
        result_layout = QVBoxLayout()

        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        result_layout.addWidget(self.result_text)
        result_group.setLayout(result_layout)

        # 将所有组件添加到主布局
        main_layout.addWidget(control_group)
        main_layout.addWidget(image_group, 7)  # 占70%高度
        main_layout.addWidget(result_group, 3)  # 占30%高度

        # 显示窗口
        self.show()

    def select_image(self):
        """选择图像文件并显示"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图像", "", "图像文件 (*.jpg *.jpeg *.png *.bmp)"
        )

        if file_path:
            self.image_path = file_path
            self.process_btn.setEnabled(True)

            # 显示原始图像
            try:
                img = Image.open(file_path)
                self.original_canvas.axes.clear()
                self.original_canvas.axes.imshow(img)
                self.original_canvas.axes.set_title("原始图像")
                self.original_canvas.axes.axis('off')
                self.original_canvas.fig.tight_layout()
                self.original_canvas.draw()

                # 清空之前的结果
                self.result_text.clear()
                self.segment_canvas.axes.clear()
                self.segment_canvas.axes.axis('off')
                self.segment_canvas.draw()
                self.overlay_canvas.axes.clear()
                self.overlay_canvas.axes.axis('off')
                self.overlay_canvas.draw()

            except Exception as e:
                QMessageBox.critical(self, "错误", f"无法打开图像: {str(e)}")

    def process_image(self):
        """处理图像并显示结果"""
        if not self.image_path:
            return

        # 禁用按钮防止重复点击
        self.select_btn.setEnabled(False)
        self.process_btn.setEnabled(False)
        self.result_text.append("正在处理图像，请稍候...")

        # 创建并启动处理线程
        self.process_thread = ProcessThread(self.image_path)
        self.process_thread.update_signal.connect(self.update_results)
        self.process_thread.error_signal.connect(self.show_error)
        self.process_thread.start()

    def update_results(self, class_result, seg_result):
        """更新处理结果显示"""
        # 显示类别检测结果
        self.result_text.clear()
        self.result_text.append("===== 预测结果 =====")
        self.result_text.append(f"文件名: {class_result['filename']}")
        self.result_text.append(f"决策结果: {class_result['dec_result']}")
        self.result_text.append("类别检测结果:")
        for i in range(1, 5):
            self.result_text.append(f"  - 类别 {i}: {'存在' if class_result[f'class{i}'] else '不存在'}")
        self.result_text.append("===================\n")

        # 显示分割结果图像
        if seg_result is not None and len(seg_result) >= 3:
            # 处理分割图
            seg_img = self.process_image_for_display(seg_result[1])
            if seg_img is not None:
                self.segment_canvas.axes.clear()
                self.segment_canvas.axes.imshow(seg_img)
                self.segment_canvas.axes.set_title("分割图像")
                self.segment_canvas.axes.axis('off')
                self.segment_canvas.fig.tight_layout()
                self.segment_canvas.draw()

            # 处理叠加图
            overlay_img = self.process_image_for_display(seg_result[2])
            if overlay_img is not None:
                self.overlay_canvas.axes.clear()
                self.overlay_canvas.axes.imshow(overlay_img)
                self.overlay_canvas.axes.set_title("叠加图像")
                self.overlay_canvas.axes.axis('off')
                self.overlay_canvas.fig.tight_layout()
                self.overlay_canvas.draw()
        else:
            self.result_text.append("无法获取分割结果图像")

        # 恢复按钮状态
        self.select_btn.setEnabled(True)
        self.process_btn.setEnabled(True)

    def show_error(self, error_msg):
        """显示错误信息"""
        self.result_text.append(f"错误: {error_msg}")
        # 恢复按钮状态
        self.select_btn.setEnabled(True)
        self.process_btn.setEnabled(True)

    def process_image_for_display(self, img):
        """处理图像用于显示"""
        try:
            # 去除可能的单维度
            single_img = np.squeeze(img)

            # 确保通道维度在最后
            if single_img.shape[0] in [3, 4]:  # 若通道在第一维
                single_img = single_img.transpose(1, 2, 0)

            return single_img
        except Exception as e:
            self.result_text.append(f"处理图像时出错: {str(e)}")
            return None


if __name__ == '__main__':
    app = QApplication(sys.argv)
    # 设置全局字体，确保中文显示正常
    font = QFont("SimHei")
    app.setFont(font)
    window = SegmentationApp()
    sys.exit(app.exec_())
