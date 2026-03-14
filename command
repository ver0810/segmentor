python -m segm.train --log-dir seg_tiny_mask --dataset ade20k --backbone vit_tiny_patch16_384 --decoder mask_transformer

python -m segm.inference --model-path vit_small_patch16_384/checkpoint.pth -i images/ -o segmaps/

python -m segm.inference --model-path vit_base_patch16_384_82/checkpoint.pth -i vit_base_patch16_384_82/fp_img -o vit_base_patch16_384_82/fp_inference

python -m segm.inference   获取整个数据集瑕疵分割图
python -m segm.inference1   获取整个数据预测种类csv（使用阈值）
python -m segm.inference2   获取整个数据预测种类csv（使用阈值）/ 12有什么区别，忘了

python -m segm.inference_and_decison   获取整个数据集预测种类csv（使用阈值 和 使用分类网络）
python -m segm.inference_and_decison_cam

python -m segm.train_dec
python -m segm.train    仅训练分割网络 原生的segmenter（使用engine_origin.py  可使用focal loss）
python -m segm.train_dec_biloss
python -m segm.train_dec_biloss_with_val

不同方法训练时，要换engine 将要使用的engine的文件名改称engine.py
engine_origin.py    仅训练分割网络 原生的segmenter
engine_newdec.py    将分割网络设置为eval模式，仅训练分类网络
engine_olddec.py    两个网络同时训练，但是训练独立，反向传播都是独立的
engine_biloss.py（现在的engine.py)    两个网络同时训练，但是训练相关联，主要是为了训练分割网络，可以使用已经训练完的分割网络参数  240行调节loss比例

python -m segm.pyqt_main


Encoder parameters: 5728936  5.72M
Decoder parameters: 1002060  1.00M
总计 6.72M

【分割网络（model）统计信息】
总参数数量: 6.73M (原始值: 6730996)
可训练参数数量: 6.73M (原始值: 6730996)
单张图片FLOPs: 3.70G (原始值: 3697367808.00 FLOPs)

【分类网络（model_dec）统计信息】ConvEnhancedClassifier
总参数数量: 8.15K (原始值: 8146)
可训练参数数量: 8.15K (原始值: 8146)
单张图片FLOPs: 286.11M (原始值: 286106086.00 FLOPs)

修改epoch等参数 segm/config.yml