import sys
import numpy as np
import matplotlib

matplotlib.use('Qt5Agg')  # 设置matplotlib后端为Qt5
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout,
    QHBoxLayout, QPushButton, QLabel, QFileDialog,
    QTextEdit, QTabWidget, QGroupBox, QGridLayout,
    QMessageBox, QSplitter, QRadioButton, QButtonGroup  # 新增单选按钮相关组件
)
from PyQt5.QtGui import QPixmap, QImage, QFont
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PIL import Image
import time

# 导入用户提供的功能模块
from segm.pyqt_getClassName import get_ClassName
from segm.pyqt_getSegImage import run_segmentation

# 导入PatchCore功能模块
from patchcore.inference import load_trained_model, inference_single_image, preprocess_image

# 设置matplotlib中文字体
plt.rcParams["font.sans-serif"] = ["SimHei"]  # 用来正常显示中文标签
plt.rcParams["axes.unicode_minus"] = False  # 用来正常显示负号


class SegProcessThread(QThread):
    """处理分割图像的线程"""
    update_signal = pyqtSignal(dict, object)
    error_signal = pyqtSignal(str)

    def __init__(self, image_path):
        super().__init__()
        self.image_path = image_path

    def run(self):
        try:
            class_result = get_ClassName(self.image_path)
            seg_result = run_segmentation(self.image_path)
            self.update_signal.emit(class_result, seg_result)
        except Exception as e:
            self.error_signal.emit(f"处理分割图像时出错: {str(e)}")


class PatchCoreThread(QThread):
    """处理PatchCore推理的线程"""
    update_signal = pyqtSignal(dict)
    error_signal = pyqtSignal(str)

    def __init__(self, model, image_path):
        super().__init__()
        self.model = model
        self.image_path = image_path

    def run(self):
        try:
            result = inference_single_image(self.model, self.image_path, output_dir="./pyqt_inference_results")
            self.update_signal.emit(result)
        except Exception as e:
            self.error_signal.emit(f"PatchCore推理时出错: {str(e)}")


class MatplotlibCanvas(FigureCanvas):
    """Matplotlib画布类"""

    def __init__(self, parent=None, width=5, height=4, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        super().__init__(self.fig)
        self.setParent(parent)
        self.fig.tight_layout()


class MainApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.image_path = None
        self.patchcore_model = None
        self.init_ui()
        QApplication.processEvents()
        self.load_patchcore_model()

    def init_ui(self):
        self.setWindowTitle('图像分析系统')
        self.setGeometry(100, 100, 1400, 900)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs)

        # 创建分割Tab
        self.seg_tab = QWidget()
        self.tabs.addTab(self.seg_tab, "图像分割与类别检测")
        self.init_seg_tab()

        # 创建PatchCore Tab
        self.patchcore_tab = QWidget()
        self.tabs.addTab(self.patchcore_tab, "PatchCore异常检测")
        self.init_patchcore_tab()

        self.show()

    def init_seg_tab(self):
        """初始化分割Tab（添加单选按钮组）"""
        seg_layout = QVBoxLayout(self.seg_tab)

        # 控制区
        control_group = QGroupBox("控制区")
        control_layout = QVBoxLayout()  # 控制区主布局（垂直）

        # 1. 按钮区域（水平布局）
        button_layout = QHBoxLayout()
        self.seg_select_btn = QPushButton("选择图像")
        self.seg_select_btn.clicked.connect(self.select_image)
        self.seg_process_btn = QPushButton("处理图像 (分割)")
        self.seg_process_btn.clicked.connect(self.process_seg_image)
        self.seg_process_btn.setEnabled(False)
        button_layout.addWidget(self.seg_select_btn)
        button_layout.addWidget(self.seg_process_btn)
        control_layout.addLayout(button_layout)  # 添加按钮布局到主控制布局

        # 2. 单选按钮组区域（垂直布局，放两个单选题）
        radio_layout = QVBoxLayout()

        # 2.1 第一个单选题：是否使用数据增强
        data_aug_layout = QHBoxLayout()  # 水平排列标签和选项
        data_aug_label = QLabel("是否使用Cut-mix数据增强：")
        self.data_aug_group = QButtonGroup(self)  # 管理单选逻辑
        self.data_aug_yes = QRadioButton("是")
        self.data_aug_no = QRadioButton("否")
        self.data_aug_group.addButton(self.data_aug_yes, 1)
        self.data_aug_group.addButton(self.data_aug_no, 0)
        self.data_aug_no.setChecked(True)  # 默认选中"否"
        # 添加到水平布局
        data_aug_layout.addWidget(data_aug_label)
        data_aug_layout.addWidget(self.data_aug_yes)
        data_aug_layout.addWidget(self.data_aug_no)
        data_aug_layout.addStretch()  # 右侧留白，避免挤压
        radio_layout.addLayout(data_aug_layout)  # 添加到单选总布局

        # 2.2 第二个单选题：是否使用损失函数
        loss_func_layout = QHBoxLayout()  # 水平排列标签和选项
        loss_func_label = QLabel("是否使用focal losss：")
        self.loss_func_group = QButtonGroup(self)  # 管理单选逻辑
        self.loss_func_yes = QRadioButton("是")
        self.loss_func_no = QRadioButton("否")
        self.loss_func_group.addButton(self.loss_func_yes, 1)
        self.loss_func_group.addButton(self.loss_func_no, 0)
        self.loss_func_no.setChecked(True)  # 默认选中"否"
        # 添加到水平布局
        loss_func_layout.addWidget(loss_func_label)
        loss_func_layout.addWidget(self.loss_func_yes)
        loss_func_layout.addWidget(self.loss_func_no)
        loss_func_layout.addStretch()  # 右侧留白，避免挤压
        radio_layout.addLayout(loss_func_layout)  # 添加到单选总布局

        # 将单选按钮组布局添加到控制区主布局（放在按钮下方）
        control_layout.addLayout(radio_layout)

        control_group.setLayout(control_layout)

        # 图像显示区（保持不变）
        image_group = QGroupBox("图像显示")
        image_layout = QHBoxLayout()
        self.seg_original_canvas = MatplotlibCanvas(self)
        self.seg_segment_canvas = MatplotlibCanvas(self)
        self.seg_overlay_canvas = MatplotlibCanvas(self)
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self.seg_original_canvas)
        splitter.addWidget(self.seg_segment_canvas)
        splitter.addWidget(self.seg_overlay_canvas)
        image_layout.addWidget(splitter)
        image_group.setLayout(image_layout)

        # 结果显示区（保持不变）
        result_group = QGroupBox("检测结果")
        result_layout = QVBoxLayout()
        self.seg_result_text = QTextEdit()
        self.seg_result_text.setReadOnly(True)
        result_layout.addWidget(self.seg_result_text)
        result_group.setLayout(result_layout)

        seg_layout.addWidget(control_group)
        seg_layout.addWidget(image_group, 7)
        seg_layout.addWidget(result_group, 3)

    def init_patchcore_tab(self):
        """初始化PatchCore Tab（保持不变）"""
        patchcore_layout = QVBoxLayout(self.patchcore_tab)

        # 控制区
        control_group = QGroupBox("控制区")
        control_layout = QHBoxLayout()
        self.patchcore_select_btn = QPushButton("选择图像")
        self.patchcore_select_btn.clicked.connect(self.select_image)
        self.patchcore_process_btn = QPushButton("处理图像 (PatchCore)")
        self.patchcore_process_btn.clicked.connect(self.process_patchcore_image)
        self.patchcore_process_btn.setEnabled(False)
        control_layout.addWidget(self.patchcore_select_btn)
        control_layout.addWidget(self.patchcore_process_btn)
        control_group.setLayout(control_layout)

        # 图像显示区
        image_group = QGroupBox("图像显示")
        image_layout = QHBoxLayout()
        self.pc_original_canvas = MatplotlibCanvas(self)
        self.pc_heatmap_canvas = MatplotlibCanvas(self)
        self.pc_overlay_canvas = MatplotlibCanvas(self)
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self.pc_original_canvas)
        splitter.addWidget(self.pc_heatmap_canvas)
        splitter.addWidget(self.pc_overlay_canvas)
        image_layout.addWidget(splitter)
        image_group.setLayout(image_layout)

        # 结果显示区
        result_group = QGroupBox("检测结果")
        result_layout = QVBoxLayout()
        self.pc_result_text = QTextEdit()
        self.pc_result_text.setReadOnly(True)
        result_layout.addWidget(self.pc_result_text)
        result_group.setLayout(result_layout)

        patchcore_layout.addWidget(control_group)
        patchcore_layout.addWidget(image_group, 7)
        patchcore_layout.addWidget(result_group, 3)

    def load_patchcore_model(self):
        """加载PatchCore模型（保持不变）"""
        try:
            self.pc_result_text.append("正在加载PatchCore模型...")
            QApplication.processEvents()
            config_path = "./patchcore/config.yaml"
            checkpoint_path = "./patchcore/results/patchcore/folder/run/weights/lightning/model-v1.ckpt"
            self.patchcore_model, _ = load_trained_model(config_path, checkpoint_path)
            self.pc_result_text.append("PatchCore模型加载成功！")
            if self.image_path:
                self.patchcore_process_btn.setEnabled(True)
        except Exception as e:
            error_msg = f"无法加载PatchCore模型: {str(e)}"
            QMessageBox.critical(self, "模型加载失败", error_msg)
            self.patchcore_process_btn.setEnabled(False)
            self.pc_result_text.append(f"模型加载失败: {str(e)}")

    def select_image(self):
        """选择图像文件（保持不变）"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图像", "", "图像文件 (*.jpg *.jpeg *.png *.bmp)"
        )
        if file_path:
            self.image_path = file_path
            self.seg_process_btn.setEnabled(True)
            if self.patchcore_model:
                self.patchcore_process_btn.setEnabled(True)

            try:
                img = Image.open(file_path).convert('RGB')
                self.update_canvas(self.seg_original_canvas, img, "原始图像")
                self.update_canvas(self.pc_original_canvas, img, "原始图像")
                self.clear_all_results()
            except Exception as e:
                QMessageBox.critical(self, "错误", f"无法打开图像: {str(e)}")

    def update_canvas(self, canvas, image, title, cmap=None, add_colorbar=False):
        """更新画布显示（保持不变）"""
        plt.rcParams["font.family"] = ["Noto Sans CJK SC", "AR PL UKai CN", "WenQuanYi Micro Hei"]
        canvas.fig.clear()
        ax = canvas.fig.add_subplot(111)
        if image is not None:
            im = ax.imshow(image, cmap=cmap)
            ax.set_title(title)
            ax.axis('off')
            if add_colorbar:
                canvas.fig.colorbar(im, ax=ax)
        else:
            ax.set_title(title)
            ax.axis('off')
        canvas.fig.tight_layout()
        canvas.draw()

    def clear_all_results(self):
        """清空所有结果显示（保持不变）"""
        self.seg_result_text.clear()
        self.update_canvas(self.seg_segment_canvas, None, "分割图像")
        self.update_canvas(self.seg_overlay_canvas, None, "叠加图像")
        self.update_canvas(self.pc_heatmap_canvas, None, "异常热力图")
        self.update_canvas(self.pc_overlay_canvas, None, "叠加图像")

    def process_seg_image(self):
        """处理分割图像（保持不变）"""
        if not self.image_path:
            return
        self.set_buttons_enabled(False)
        self.seg_result_text.setText("正在处理分割任务，请稍候...")
        self.seg_thread = SegProcessThread(self.image_path)
        self.seg_thread.update_signal.connect(self.update_seg_results)
        self.seg_thread.error_signal.connect(self.show_error)
        self.seg_thread.start()

    def process_patchcore_image(self):
        """处理PatchCore推理（保持不变）"""
        if not self.image_path or not self.patchcore_model:
            return
        self.set_buttons_enabled(False)
        self.pc_result_text.setText("正在进行PatchCore推理，请稍候...")
        self.pc_thread = PatchCoreThread(self.patchcore_model, self.image_path)
        self.pc_thread.update_signal.connect(self.update_patchcore_results)
        self.pc_thread.error_signal.connect(self.show_error)
        self.pc_thread.start()

    def set_buttons_enabled(self, enabled):
        """设置按钮和单选框启用状态（新增单选框控制）"""
        self.seg_select_btn.setEnabled(enabled)
        self.seg_process_btn.setEnabled(enabled and self.image_path is not None)
        self.patchcore_select_btn.setEnabled(enabled)
        self.patchcore_process_btn.setEnabled(
            enabled and self.image_path is not None and self.patchcore_model is not None
        )
        # 控制单选按钮的启用状态（处理图像时禁用）
        self.data_aug_yes.setEnabled(enabled)
        self.data_aug_no.setEnabled(enabled)
        self.loss_func_yes.setEnabled(enabled)
        self.loss_func_no.setEnabled(enabled)

    def update_seg_results(self, class_result, seg_result):
        """更新分割结果显示（保持不变）"""
        self.seg_result_text.clear()
        self.seg_result_text.append("===== 分割预测结果 =====")
        self.seg_result_text.append(f"文件名: {class_result['filename']}")
        self.seg_result_text.append(f"决策结果: {'有缺陷' if class_result['dec_result'] == 1 else '无缺陷'}")
        self.seg_result_text.append("类别检测结果:")
        for i in range(1, 5):
            img_error = ["", "钢铁夹杂物", "补丁", "划痕", "其他缺陷"]
            status = '存在' if class_result[f'class{i}'] else '不存在'
            self.seg_result_text.append(f"  - 瑕疵类别{i} {img_error[i]}: {status}")
        self.seg_result_text.append("=========================")

        if seg_result is not None and len(seg_result) >= 3:
            seg_img = self.process_image_for_display(seg_result[1])
            if seg_img is not None:
                self.update_canvas(self.seg_segment_canvas, seg_img, "分割图像")
            overlay_img = self.process_image_for_display(seg_result[2])
            if overlay_img is not None:
                self.update_canvas(self.seg_overlay_canvas, overlay_img, "叠加图像")
        else:
            self.seg_result_text.append("无法获取分割结果图像")

        self.set_buttons_enabled(True)

    def update_patchcore_results(self, result):
        """更新PatchCore结果显示（保持不变）"""
        self.pc_result_text.clear()
        self.pc_result_text.append("===== PatchCore 推理结果 =====")
        self.pc_result_text.append(f"异常分数: {result['anomaly_score']:.4f}")
        prediction_text = '异常' if result['prediction'] else '正常'
        self.pc_result_text.append(f"预测结果: {prediction_text}")
        self.pc_result_text.append("=============================")

        anomaly_map = result['anomaly_map']
        self.update_canvas(self.pc_heatmap_canvas, anomaly_map, "异常热力图", cmap='jet', add_colorbar=True)

        try:
            original_image = Image.open(self.image_path).convert('RGB')
            h, w = anomaly_map.shape
            original_image_resized = original_image.resize((w, h))
            overlay = np.array(original_image_resized)
            overlay_alpha = 0.6
            heatmap_colored = plt.cm.jet(anomaly_map)
            combined = overlay_alpha * overlay + (1 - overlay_alpha) * (heatmap_colored[:, :, :3] * 255)
            self.update_canvas(self.pc_overlay_canvas, combined.astype(np.uint8), "叠加图像")
        except Exception as e:
            self.pc_result_text.append(f"生成叠加图像时出错: {str(e)}")

        self.set_buttons_enabled(True)

    def show_error(self, error_msg):
        """显示错误信息（保持不变）"""
        current_tab_index = self.tabs.currentIndex()
        if current_tab_index == 0:
            self.seg_result_text.append(f"\n错误: {error_msg}")
        else:
            self.pc_result_text.append(f"\n错误: {error_msg}")
        self.set_buttons_enabled(True)

    def process_image_for_display(self, img):
        """处理图像用于显示（保持不变）"""
        try:
            single_img = np.squeeze(img)
            if single_img.ndim == 3 and single_img.shape[0] in [3, 4]:
                single_img = single_img.transpose(1, 2, 0)
            return single_img
        except Exception as e:
            self.show_error(f"处理显示图像时出错: {str(e)}")
            return None


if __name__ == '__main__':
    app = QApplication(sys.argv)
    font = QFont("SimHei")
    app.setFont(font)
    window = MainApp()
    sys.exit(app.exec_())
