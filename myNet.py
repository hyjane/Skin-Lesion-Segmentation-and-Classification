"""最终版-网络"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from skin_seg.Article.pvtv2 import pvt_v2_b2
from skin_seg.RegNet_block import RegNet_stage

# ==============================================
# 轻量解码器
# ==============================================
class DecoderLayer(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x = self.conv(x)
        return x

# ==============================================
# 分类头
# ==============================================
class Cls_Decoder(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

# ==============================================
# ECA 轻量注意力
# ==============================================
class ECA(nn.Module):
    def __init__(self, k_size=3):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size-1)//2, bias=False)

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        return x * torch.sigmoid(y)

# ==============================================
# 【完全修复】支持输入 3×448×338，输出尺寸一致
# ==============================================
class net(nn.Module):
    def __init__(self, num_classes, fusion_method="attention", num_classes_seg=1):
        super().__init__()

        # Transformer
        self.transformer = pvt_v2_b2()
        path = r'C:\Users\XJJ\PycharmProjects\PythonProject\skin_seg\Article\lib/pvt_v2_b2.pth'
        save_model = torch.load(path, weights_only=True)
        model_dict = self.transformer.state_dict()
        state_dict = {k: v for k, v in save_model.items() if k in model_dict.keys()}
        model_dict.update(state_dict)
        self.transformer.load_state_dict(model_dict)

        # RegNet
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.regnet_layer1 = RegNet_stage(32, 64, 2, 2, 16)
        self.regnet_layer2 = RegNet_stage(64, 128, 2, 2, 16)
        self.regnet_layer3 = RegNet_stage(128, 256, 6, 2, 16)
        self.regnet_layer4 = RegNet_stage(256, 512, 1, 2, 16)

        # 注意力
        self.fm1 = ECA()
        self.fm2 = ECA()
        self.fm3 = ECA()
        self.fm4 = ECA()

        # 解码器通道对齐
        self.decoder4 = DecoderLayer(1024, 512)
        self.decoder3 = DecoderLayer(512 + 576, 256)
        self.decoder2 = DecoderLayer(256 + 256, 128)
        self.decoder1 = DecoderLayer(128 + 128, 64)

        # ==============================
        # 【核心修复】输出尺寸 = 输入尺寸 (448, 338)
        # ==============================
        self.final_conv = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, num_classes_seg, 1)
        )

        self.cls = Cls_Decoder(num_classes)
        self.fusion_method = fusion_method

    def forward(self, x):
        # 保存输入尺寸
        input_size = x.shape[2:]

        # 编码器
        pvt = self.transformer(x)
        c0 = self.stem(x)

        c1 = self.regnet_layer1(c0)
        t1 = pvt[0]
        f1 = self.fm1(torch.cat([c1, t1], dim=1))

        c2 = self.regnet_layer2(c1)
        t2 = pvt[1]
        f2 = self.fm2(torch.cat([c2, t2], dim=1))

        c3 = self.regnet_layer3(c2)
        t3 = pvt[2]
        f3 = self.fm3(torch.cat([c3, t3], dim=1))

        c4 = self.regnet_layer4(c3)
        t4 = pvt[3]
        f4 = self.fm4(torch.cat([c4, t4], dim=1))

        # 解码器
        d4 = self.decoder4(f4)
        d3 = self.decoder3(torch.cat([d4, f3], dim=1))
        d2 = self.decoder2(torch.cat([d3, f2], dim=1))
        d1 = self.decoder1(torch.cat([d2, f1], dim=1))

        # ==============================
        # 【关键】强制上采样回原始尺寸 448×448
        # ==============================
        d1 = F.interpolate(d1, size=input_size, mode='bilinear', align_corners=False)
        seg_out = self.final_conv(d1)

        # 分类
        if self.fusion_method == 'attention':
            attn = F.interpolate(seg_out, size=f4.shape[2:], mode='bilinear', align_corners=False)
            attn = torch.sigmoid(attn)
            feat = f4 * attn
        else:
            feat = f4


        cls_output = self.cls(feat)
        return seg_out, cls_output
# def main():
#     # 读取图片
#     path = r'C:\Users\XJJ\Desktop\1.jpg'
#     img = cv2.imread(path)
#     # print("原始图片大小=",img.shape)
#     img = cv2.resize(img,(448,448))
#     print("输入图片大小1=",img.shape)
#     # print("输入类型=",type(img))
#     img = torch.tensor(img)
#     # print("输入类型=", type(img))
#     print("输入大小2=",img.shape)
#     img = torch.unsqueeze(img, dim=0)
#     print("输入大小3=", img.shape)
#     img = img.permute(0,3,1,2)
#     print("输入大小4=", img.shape)
#
#     net1 = net(num_classes=2)
#     #image_size, in_channels,patch_size, embed_dim
#     output,cls= net1(img.to(torch.float32))
#     print("输出结果大小=",output.shape)
#     output = torch.sigmoid(output)
#     print("输出结果的类型=",type(output))
#     print("类别=",torch.sigmoid(cls))
#
# if __name__ == '__main__':
#     main()

