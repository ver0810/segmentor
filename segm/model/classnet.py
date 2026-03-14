import torch.nn as nn
import torch

def weights_init_normal(m):
    classname = m.__class__.__name__
    if classname.find("Conv2d") != -1:
        torch.nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm2d") != -1:
        torch.nn.init.normal_(m.weight.data, 1.0, 0.02)
        torch.nn.init.constant_(m.bias.data, 0.0)
    elif classname.find("Linear") != -1:
        torch.nn.init.constant_(m.weight.data, 0.0)
        if m.bias is not None:
            torch.nn.init.constant_(m.bias.data, 0.0)



class DecisionNet(nn.Module):

    def __init__(self, init_weights=True):
        super(DecisionNet, self).__init__()

        self.layer_getf = nn.Conv2d(6, 32, 5, 1, 2)
        self.layer_gets = nn.Conv2d(6, 1, 1)  # in_chan是种类数

        self.layer1 = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(33, 8, 5, stride=1, padding=2),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 5, stride=1, padding=2),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 5, stride=1, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )

        self.fc = nn.Sequential(
            nn.Linear(66, 1, bias=False),
            nn.Sigmoid()
        )

        if init_weights == True:
            pass

    def forward(self, f_ori):
        f = self.layer_getf(f_ori)  # c 6->64
        s = self.layer_gets(f_ori)  # c 6->1

        xx = torch.cat((f, s), 1) # c 64+1=65
        x1 = self.layer1(xx)
        x2 = x1.view(x1.size(0), x1.size(1), -1)
        s2 = s.view(s.size(0), s.size(1), -1)

        x_max, x_max_idx = torch.max(x2, dim=2)
        x_avg = torch.mean(x2, dim=2)
        s_max, s_max_idx = torch.max(s2, dim=2)
        s_avg = torch.mean(s2, dim=2)

        y = torch.cat((x_max, x_avg, s_avg, s_max), 1)
        y = y.view(y.size(0), -1)

        return self.fc(y)




import torch
import torch.nn as nn


class EnhancedClassifier(nn.Module):
    def __init__(self, hidden_dim=64, dropout=0.3):
        super().__init__()
        # 双模态空间特征提取
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.maxpool = nn.AdaptiveMaxPool2d(1)

        # 增强的全连接层设计
        self.classifier = nn.Sequential(
            nn.Linear(6 * 2, hidden_dim),  # 输入12维 → 隐藏层
            nn.BatchNorm1d(hidden_dim),  # 加速收敛
            nn.ReLU(inplace=True),  # 引入非线性
            nn.Dropout(dropout),  # 正则化

            nn.Linear(hidden_dim, hidden_dim // 2),  # 特征压缩
            nn.BatchNorm1d(hidden_dim // 2),
            nn.LeakyReLU(0.1, inplace=True),

            nn.Linear(hidden_dim // 2, 2)  # 最终分类
        )

    def forward(self, x):
        avg = self.avgpool(x).flatten(1)  # (B,6)
        mx = self.maxpool(x).flatten(1)  # (B,6)
        features = torch.cat([avg, mx], dim=1)  # (B,12)
        return self.classifier(features)


class EnhancedClassifier_2(nn.Module):
    def __init__(self, hidden_dim=64, dropout=0.3):
        super().__init__()
        # 双模态空间特征提取
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.maxpool = nn.AdaptiveMaxPool2d(1)

        # 增强的全连接层设计
        self.classifier = nn.Sequential(
            nn.Linear(6 * 2, hidden_dim),  # 输入12维 → 隐藏层
            nn.BatchNorm1d(hidden_dim),  # 加速收敛
            nn.ReLU(inplace=True),  # 引入非线性
            nn.Dropout(dropout),  # 正则化

            nn.Linear(hidden_dim, hidden_dim // 2),  # 特征压缩
            nn.BatchNorm1d(hidden_dim // 2),
            nn.LeakyReLU(0.1, inplace=True),

            nn.Linear(hidden_dim // 2, 2)  # 最终分类
        )

    def forward(self, x):
        avg = self.avgpool(x).flatten(1)  # (B,6)
        mx = self.maxpool(x).flatten(1)  # (B,6)
        features = torch.cat([avg, mx], dim=1)  # (B,12)
        return self.classifier(features)


class SimpleClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        # 双路池化：同时捕捉通道的均值和最大值特征
        self.avgpool = nn.AdaptiveAvgPool2d(1)  # 空间维度降为1x1
        self.maxpool = nn.AdaptiveMaxPool2d(1)

        # 单层全连接（可加注释自行决定是否添加正则化）
        self.fc = nn.Sequential(
            nn.Linear(6 * 2, 2)  # 输入12维（6通道×(平均+最大)），输出2维
        )

    def forward(self, x):
        # 输入形状: (B, 6, H, W)
        avg = self.avgpool(x).flatten(1)  # 压缩空间维度 → (B,6)
        mx = self.maxpool(x).flatten(1)  # 同上

        combined = torch.cat([avg, mx], dim=1)  # 拼接特征 → (B,12)
        return self.fc(combined)  # →

class SimpleClassifier_only_maxpool(nn.Module):
    def __init__(self):
        super().__init__()
        # 双路池化：同时捕捉通道的均值和最大值特征
        self.avgpool = nn.AdaptiveAvgPool2d(1)  # 空间维度降为1x1
        self.maxpool = nn.AdaptiveMaxPool2d(1)

        # 单层全连接（可加注释自行决定是否添加正则化）
        self.fc = nn.Sequential(
            nn.Linear(6 , 2)  # 输入12维（6通道×(平均+最大)），输出2维
        )

    def forward(self, x):
        # 输入形状: (B, 6, H, W)
        # avg = self.avgpool(x).flatten(1)  # 压缩空间维度 → (B,6)
        mx = self.maxpool(x).flatten(1)  # 同上

        # combined = torch.cat([avg, mx], dim=1)  # 拼接特征 → (B,12)
        return self.fc(mx)  # →

class SimpleClassifier_only_avgpool(nn.Module):
    def __init__(self):
        super().__init__()
        # 双路池化：同时捕捉通道的均值和最大值特征
        self.avgpool = nn.AdaptiveAvgPool2d(1)  # 空间维度降为1x1
        self.maxpool = nn.AdaptiveMaxPool2d(1)

        # 单层全连接（可加注释自行决定是否添加正则化）
        self.fc = nn.Sequential(
            nn.Linear(6 , 2)  # 输入12维（6通道×(平均+最大)），输出2维
        )

    def forward(self, x):
        # 输入形状: (B, 6, H, W)
        avg = self.avgpool(x).flatten(1)  # 压缩空间维度 → (B,6)
        # mx = self.maxpool(x).flatten(1)  # 同上

        # combined = torch.cat([avg, mx], dim=1)  # 拼接特征 → (B,12)
        return self.fc(avg)  # →


class ConvEnhancedClassifier(nn.Module):
    def __init__(self, conv_channels=16):
        super().__init__()
        # 卷积特征提取分支
        self.conv_branch = nn.Sequential(
            nn.Conv2d(6, conv_channels, 3, padding=1),  # 保持空间维度
            nn.BatchNorm2d(conv_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(conv_channels, conv_channels * 2, 3, padding=1),
            nn.BatchNorm2d(conv_channels * 2),
            nn.ReLU(inplace=True)
        )

        # 双路池化操作（原始输入和卷积输出分别处理）
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.maxpool = nn.AdaptiveMaxPool2d(1)

        # 特征融合全连接层
        self.fc = nn.Sequential(
            nn.Linear(6 * 2 + conv_channels * 2 * 2, 32),  # 原始特征+卷积特征
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 2)
        )

    def forward(self, x):
        # 原始路径
        orig_avg = self.avgpool(x).flatten(1)  # (B,6)
        orig_max = self.maxpool(x).flatten(1)  # (B,6)

        # 卷积路径
        conv_feat = self.conv_branch(x)  # (B, 32, H, W)
        conv_avg = self.avgpool(conv_feat).flatten(1)  # (B,32)
        conv_max = self.maxpool(conv_feat).flatten(1)  # (B,32)

        # 特征拼接
        combined = torch.cat([orig_avg, orig_max, conv_avg, conv_max], dim=1)  # (B,6+6+32+32=76)
        return self.fc(combined)

class SimpleClassifier1(nn.Module):
    def __init__(self):
        super().__init__()
        # 双路池化：同时捕捉通道的均值和最大值特征
        self.avgpool = nn.AdaptiveAvgPool2d(2)  # 空间维度降为1x1
        self.maxpool = nn.AdaptiveMaxPool2d(2)

        # 单层全连接（可加注释自行决定是否添加正则化）
        self.fc = nn.Sequential(
            nn.Linear(24 * 2, 2)  # 输入12维（6通道×(平均+最大)），输出2维
        )

    def forward(self, x):
        # 输入形状: (B, 6, H, W)
        avg = self.avgpool(x).flatten(1)  # 压缩空间维度 → (B,24)
        mx = self.maxpool(x).flatten(1)  # 同上

        combined = torch.cat([avg, mx], dim=1)  # 拼接特征 → (B,48)
        return self.fc(combined)  # → (B,2)


if  __name__=='__main__':
    
    snet = SegmentNet()
    dnet = DecisionNet() 
    img  =  torch.randn(4, 3, 704, 256)

    snet.eval()

    snet = snet.cuda()
    dnet = dnet.cuda()
    img = img.cuda()

    ret = snet(img)
    f = ret["f"]
    s = ret["seg"]

    c = dnet(f, s)
    print(c)
    pass



