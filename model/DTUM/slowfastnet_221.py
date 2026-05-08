import numpy as np
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange

from .darknet import BaseConv, CSPDarknet, CSPLayer, DWConv
# from darknet import BaseConv, CSPDarknet, CSPLayer, DWConv

# from .DNANet import DNANet
# from .ACMNet import ASKCResUNet
from .dtum import DTUM
from .resUnet import res_UNet
class YOLOPAFPN(nn.Module):
    def __init__(self, depth = 1.0, width = 1.0, in_features = ("dark3", "dark4", "dark5"), in_channels = [256, 512, 1024], depthwise = False, act = "silu"):
        super().__init__()
        Conv                = DWConv if depthwise else BaseConv
        self.backbone       = CSPDarknet(depth, width, depthwise = depthwise, act = act)
        self.in_features    = in_features

        self.upsample       = nn.Upsample(scale_factor=2, mode="nearest")

        #-------------------------------------------#
        #   20, 20, 1024 -> 20, 20, 512
        #-------------------------------------------#
        self.lateral_conv0  = BaseConv(int(in_channels[2] * width), int(in_channels[1] * width), 1, 1, act=act)
    
        #-------------------------------------------#
        #   40, 40, 1024 -> 40, 40, 512
        #-------------------------------------------#
        self.C3_p4 = CSPLayer(
            int(2 * in_channels[1] * width),
            int(in_channels[1] * width),
            round(3 * depth),
            False,
            depthwise = depthwise,
            act = act,
        )  

        #-------------------------------------------#
        #   40, 40, 512 -> 40, 40, 256
        #-------------------------------------------#
        self.reduce_conv1   = BaseConv(int(in_channels[1] * width), int(in_channels[0] * width), 1, 1, act=act)
        #-------------------------------------------#
        #   80, 80, 512 -> 80, 80, 256
        #-------------------------------------------#
        self.C3_p3 = CSPLayer(
            int(2 * in_channels[0] * width),
            int(in_channels[0] * width),
            round(3 * depth),
            False,
            depthwise = depthwise,
            act = act,
        )
        

        # self.bu_conv2       = Conv(int(in_channels[0] * width), int(in_channels[0] * width), 3, 2, act=act)
        # self.C3_n3 = CSPLayer(
        #     int(2 * in_channels[0] * width),
        #     int(in_channels[1] * width),
        #     round(3 * depth),
        #     False,
        #     depthwise = depthwise,
        #     act = act,
        # )
        # self.bu_conv1       = Conv(int(in_channels[1] * width), int(in_channels[1] * width), 3, 2, act=act)
        # self.C3_n4 = CSPLayer(
        #     int(2 * in_channels[1] * width),
        #     int(in_channels[2] * width),
        #     round(3 * depth),
        #     False,
        #     depthwise = depthwise,
        #     act = act,
        # )


    def forward(self, input):
        out_features            = self.backbone.forward(input)
        [feat1, feat2, feat3]   = [out_features[f] for f in self.in_features]

        #-------------------------------------------#
        #   20, 20, 1024 -> 20, 20, 512
        #-------------------------------------------#
        P5          = self.lateral_conv0(feat3)
        #-------------------------------------------#
        #  20, 20, 512 -> 40, 40, 512
        #-------------------------------------------#
        P5_upsample = self.upsample(P5)
        #-------------------------------------------#
        #  40, 40, 512 + 40, 40, 512 -> 40, 40, 1024
        #-------------------------------------------#
        P5_upsample = torch.cat([P5_upsample, feat2], 1)
        #-------------------------------------------#
        #   40, 40, 1024 -> 40, 40, 512
        #-------------------------------------------#
        P5_upsample = self.C3_p4(P5_upsample)

        #-------------------------------------------#
        #   40, 40, 512 -> 40, 40, 256
        #-------------------------------------------#
        P4          = self.reduce_conv1(P5_upsample) 
        #-------------------------------------------#
        #   40, 40, 256 -> 80, 80, 256
        #-------------------------------------------#
        P4_upsample = self.upsample(P4) 
        #-------------------------------------------#
        #   80, 80, 256 + 80, 80, 256 -> 80, 80, 512
        #-------------------------------------------#
        P4_upsample = torch.cat([P4_upsample, feat1], 1) 
        #-------------------------------------------#
        #   80, 80, 512 -> 80, 80, 256
        #-------------------------------------------#
        P3_out      = self.C3_p3(P4_upsample)  

        
        # P3_downsample   = self.bu_conv2(P3_out) 
        # P3_downsample   = torch.cat([P3_downsample, P4], 1) 
        # P4_out          = self.C3_n3(P3_downsample) 
        # P4_downsample   = self.bu_conv1(P4_out)
        # P4_downsample   = torch.cat([P4_downsample, P5], 1)
        # P5_out          = self.C3_n4(P4_downsample)
        # return (P3_out, P4_out, P5_out)
        return P3_out

class YOLOXHead(nn.Module):
    def __init__(self, num_classes, width = 1.0, in_channels = [16, 32, 64], act = "silu"):
        super().__init__()
        Conv            =  BaseConv
        
        self.cls_convs  = nn.ModuleList()
        self.reg_convs  = nn.ModuleList()
        self.cls_preds  = nn.ModuleList()
        self.reg_preds  = nn.ModuleList()
        self.obj_preds  = nn.ModuleList()
        self.stems      = nn.ModuleList()

        for i in range(len(in_channels)):
            self.stems.append(BaseConv(in_channels = int(in_channels[i] * width), out_channels = int(256 * width), ksize = 1, stride = 1, act = act))
            self.cls_convs.append(nn.Sequential(*[
                Conv(in_channels = int(256 * width), out_channels = int(256 * width), ksize = 3, stride = 1, act = act), 
                Conv(in_channels = int(256 * width), out_channels = int(256 * width), ksize = 3, stride = 1, act = act), 
            ]))
            self.cls_preds.append(
                nn.Conv2d(in_channels = int(256 * width), out_channels = num_classes, kernel_size = 1, stride = 1, padding = 0)
            )
            

            self.reg_convs.append(nn.Sequential(*[
                Conv(in_channels = int(256 * width), out_channels = int(256 * width), ksize = 3, stride = 1, act = act), 
                Conv(in_channels = int(256 * width), out_channels = int(256 * width), ksize = 3, stride = 1, act = act)
            ]))
            self.reg_preds.append(
                nn.Conv2d(in_channels = int(256 * width), out_channels = 4, kernel_size = 1, stride = 1, padding = 0)
            )
            self.obj_preds.append(
                nn.Conv2d(in_channels = int(256 * width), out_channels = 1, kernel_size = 1, stride = 1, padding = 0)
            )

    def forward(self, inputs):
        #---------------------------------------------------#
        #   inputs输入
        #   P3_out  80, 80, 256
        #   P4_out  40, 40, 512
        #   P5_out  20, 20, 1024
        #---------------------------------------------------#
        outputs = []
        for k, x in enumerate(inputs):
            #---------------------------------------------------#
            #   利用1x1卷积进行通道整合
            #---------------------------------------------------#
            x       = self.stems[k](x)
            #---------------------------------------------------#
            #   利用两个卷积标准化激活函数来进行特征提取
            #---------------------------------------------------#
            cls_feat    = self.cls_convs[k](x)
            #---------------------------------------------------#
            #   判断特征点所属的种类
            #   80, 80, num_classes
            #   40, 40, num_classes
            #   20, 20, num_classes
            #---------------------------------------------------#
            cls_output  = self.cls_preds[k](cls_feat)

            #---------------------------------------------------#
            #   利用两个卷积标准化激活函数来进行特征提取
            #---------------------------------------------------#
            reg_feat    = self.reg_convs[k](x)
            #---------------------------------------------------#
            #   特征点的回归系数
            #   reg_pred 80, 80, 4
            #   reg_pred 40, 40, 4
            #   reg_pred 20, 20, 4
            #---------------------------------------------------#
            reg_output  = self.reg_preds[k](reg_feat)
            #---------------------------------------------------#
            #   判断特征点是否有对应的物体
            #   obj_pred 80, 80, 1
            #   obj_pred 40, 40, 1
            #   obj_pred 20, 20, 1
            #---------------------------------------------------#
            obj_output  = self.obj_preds[k](reg_feat)

            output      = torch.cat([reg_output, obj_output, cls_output], 1)
            outputs.append(output)
        return outputs
import pdb
class slowfastnet(nn.Module):
    def __init__(self, num_classes=1, fp16=False, num_frame=5):
        super(slowfastnet, self).__init__()
        self.num_frame = num_frame
        # self.backbone = YOLOPAFPN(0.33,0.50) 
        # self.backbone = DNANet(num_classes, 3)
        # self.backbone = ASKCResUNet() #ACMNet
        self.backbone = res_UNet()
        self.conv = nn.Sequential(
            BaseConv(1, 16, 3, 2), # [b, 16, 320, 320]
            BaseConv(16, 64, 3, 2), # [b, 64, 160, 160]
            BaseConv(64, 256, 3, 2), #[b, 256, 80, 80]
        )
        #-----------------------------------------#
        #   尺度感知模块
        #-----------------------------------------#
        # self.neck = Neck(channels=[128,256,512], num_frame=num_frame)
        #----------------------------------------------------------#
        #   head
        #----------------------------------------------------------#
        self.head = YOLOXHead(num_classes=num_classes, width = 1.0, in_channels = [256], act = "silu")

        self.dtum = DTUM(in_channels=1,num_frames=num_frame)#256

    def forward(self, inputs):  #input=[4,3,5,512,512]  B C N H W
        if len(inputs.shape)<5:
            inputs=inputs.unsqueeze(1)
        feats = []  
        for i in range(self.num_frame):
            temp = inputs[:,:,i,:,:]
            temp = self.backbone(temp)
            
            # temp = torch.cat([temp[0], temp[1], temp[2], temp[3]], dim=1) #DNANet concat
            '''检测需要加conv'''
            # x = self.conv(temp)
            # feats.append(x)
            '''end'''
            
            '''分割'''
            feats.append(temp)
            '''end'''

            # feats.append(self.conv(self.backbone(inputs[:,:,i,:,:])))  # feat里是每一帧的特征
        # pdb.set_trace()
        feats = torch.stack(feats, dim=2)  # [4, 256, 5, 80, 80]
        feat = self.dtum(feats)  #feat是5个特征的list

        '''检测需要加head'''
        # fea = []
        # fea.append(feat)
        
        # outputs  = self.head(fea)
        '''end'''
       

        '''分割'''
        outputs=feat 
        # pdb.set_trace()
        return  torch.sigmoid(outputs)    # 计算损失那边 的anchor 应该是 [1, M, 4] size的


if __name__ == "__main__":
    
    # from yolo_training import YOLOLoss
    # net = slowfastnet(num_classes=1, num_frame=5)
    
    # bs = 4
    # a = torch.randn(bs, 3, 5, 512, 512)
    # out = net(a)
    # for item in out:
    #     print(item.size())
        
    # yolo_loss    = YOLOLoss(num_classes=1, fp16=False, strides=[16])

    # target = torch.randn([bs, 1, 5]).cuda()
    # target = nn.Softmax()(target)
    # target = [item for item in target]

    # loss = yolo_loss(out, target)
    # print(loss)

    # net = LFS_Head(64, 10, 6)  #4 128 64 64->4 6 32 32
    # net = FAD_Head(64) # 4 128 64 64 ->4 512 64 64
    net = slowfastnet(num_classes=1, num_frame=5).cuda() # 4 128 64 64->4 128 64 64
    a = torch.randn(4, 5,64,64).cuda() #(4,3,5,64,64)
    out = net(a)  
    print(out.shape)