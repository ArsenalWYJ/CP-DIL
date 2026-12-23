import torch
import torch.nn as nn


class VGG_CBAM_Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.ca = ChannelAttention(out_channels)
        self.sa = SpatialAttention()

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.ca(out) * out
        out = self.sa(out) * out
        out = self.relu(out)
        return out

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1   = nn.Conv2d(in_planes, in_planes // 16, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2   = nn.Conv2d(in_planes // 16, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)

class Res_CBAM_block(nn.Module):
    
    def __init__(self, in_channels, out_channels, stride = 1):
        super(Res_CBAM_block, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size = 3, stride = stride, padding = 1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace = True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size = 3, padding = 1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride != 1 or out_channels != in_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size = 1, stride = stride),
                nn.BatchNorm2d(out_channels))
        else:
            self.shortcut = None
        # 无注意力残差块，则删掉这两个模块
        self.ca = ChannelAttention(out_channels)
        self.sa = SpatialAttention()

    """ ===步骤=== """
    ''''
    1.Input: x
    2.Residual path:
        若需下采样/通道调整 → residual = shortcut(x) (1*1 Conv + BN), 否则 residual = x
    3.主干:
        out = Conv1(x), BN1, ReLU
        out = Conv2(out) ,  BN2
    4.CBAM增强:
        out = ChannelAttention(out) ⊙ out （⊙ 表示逐通道相乘，即加权缩放）
        out = SpatialAttention(out) ⊙ out （逐空间位置相乘，所有通道共享同一空间权重图）
    5.残差融合:
        out = out + residual (这是残差加法,等权相加(1:1 加法)，不是加权求和),也就是固定权重 1:1,不学习；其本质是跳跃连接，非加权融合
    6.最终relu激活: out = ReLU(out)
    '''
    def forward(self, x):
        residual = x
        if self.shortcut is not None:
            residual = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        ''' !!! 为什么在第二个卷积之后才加 CBAM? '''
        # Conv1 之后: 特征较粗糙，通道间关系未充分建立；BN + ReLU 后信息有损，影响注意力建模准确性
        # Conv2 + BN2 之后（当前设计）: 此时特征已经过两层卷积和归一化，信息更稳定、语义更丰富，适合注意力机制进行有效建模
        out = self.ca(out) * out
        out = self.sa(out) * out
        out += residual
        out = self.relu(out)
        return out

class DNANet(nn.Module): # block=Res_CBAM_block
    # model = DNANet(num_classes=1,input_channels=args.in_channels = 3, block=Res_CBAM_block, num_blocks=num_blocks,
    # nb_filter = nb_filter, deep_supervision=args.deep_supervision)
    # nb_filter, num_blocks = load_param(args.channel_size = three, args.backbone=resnet_18) 
    def __init__(self, num_classes, input_channels, block, num_blocks, nb_filter,deep_supervision=False):
        super(DNANet, self).__init__()
        # print(" LOADING MODIFIED DNANet (with return_features support)")

        self.relu = nn.ReLU(inplace = True) # inplace=True 表示直接修改输入张量，节省内存
        self.deep_supervision = deep_supervision
        '''定义上采样（放大）和下采样（缩小）操作'''
        self.pool  = nn.MaxPool2d(2, 2)  # 最大池化2*2步长，下采样 2 倍（尺寸减半）
        self.up    = nn.Upsample(scale_factor=2,   mode='bilinear', align_corners=True) # 上采样 2 倍，双线性插值（常用），对齐角点（避免边界偏差）
        self.down  = nn.Upsample(scale_factor=0.5, mode='bilinear', align_corners=True) # 下采样 2 倍，但用插值而非池化（保持梯度更平滑）
        # 多尺度上采样：把深层小图放大 4/8/16 倍，与浅层对齐后融合
        # ---为了把尺寸保持一致---   用上采样统一空间尺寸（都变成 256×256）
        self.up_4  = nn.Upsample(scale_factor=4,   mode='bilinear', align_corners=True)
        self.up_8  = nn.Upsample(scale_factor=8,   mode='bilinear', align_corners=True)
        self.up_16 = nn.Upsample(scale_factor=16,  mode='bilinear', align_corners=True)

        """ ***构建各层卷积块*** """
        # encoder(下采样)
        # x0_0 x0_1 x0_2 x0_3 x0_4 它们输出通道都被设为 nb_filter[0]
        self.conv0_0 = self._make_layer(block, input_channels, nb_filter[0]) # input_channels = 3
        # nb_filter = [8, 16, 32, 64, 128]   num_blocks = [2, 2, 2, 2]，则都是2次Res_CBAM_block
        self.conv1_0 = self._make_layer(block, nb_filter[0],  nb_filter[1], num_blocks[0]) 
        self.conv2_0 = self._make_layer(block, nb_filter[1],  nb_filter[2], num_blocks[1])
        self.conv3_0 = self._make_layer(block, nb_filter[2],  nb_filter[3], num_blocks[2])
        self.conv4_0 = self._make_layer(block, nb_filter[3],  nb_filter[4], num_blocks[3])
        # conv0_1：融合 x0_0（原图特征） + up(x1_0)（上采样后的深一层特征）→ 通道数 nb0 + nb1 → 输出 nb0；
        # conv1_1：融合 x1_0 + up(x2_0) + down(x0_1) → 三种来源！
        self.conv0_1 = self._make_layer(block, nb_filter[0] + nb_filter[1],  nb_filter[0])
        self.conv1_1 = self._make_layer(block, nb_filter[1] + nb_filter[2] + nb_filter[0],  nb_filter[1], num_blocks[0])
        self.conv2_1 = self._make_layer(block, nb_filter[2] + nb_filter[3] + nb_filter[1],  nb_filter[2], num_blocks[1])
        self.conv3_1 = self._make_layer(block, nb_filter[3] + nb_filter[4] + nb_filter[2],  nb_filter[3], num_blocks[2])
        # conv0_2 输入：x0_0, x0_1, up(x1_1) → 通道数 nb0 + nb0 + nb1 = 2*nb0 + nb1
        self.conv0_2 = self._make_layer(block, nb_filter[0]*2 + nb_filter[1], nb_filter[0])
        self.conv1_2 = self._make_layer(block, nb_filter[1]*2 + nb_filter[2]+ nb_filter[0], nb_filter[1], num_blocks[0])
        self.conv2_2 = self._make_layer(block, nb_filter[2]*2 + nb_filter[3]+ nb_filter[1], nb_filter[2], num_blocks[1])
        # conv0_3：融合 x0_0, x0_1, x0_2, up(x1_2) → 3*nb0 + nb1
        self.conv0_3 = self._make_layer(block, nb_filter[0]*3 + nb_filter[1], nb_filter[0])
        self.conv1_3 = self._make_layer(block, nb_filter[1]*3 + nb_filter[2]+ nb_filter[0], nb_filter[1], num_blocks[0])

        self.conv0_4 = self._make_layer(block, nb_filter[0]*4 + nb_filter[1], nb_filter[0])
        '''上诉，越往右，融合的浅层特征越多 → 感受野更大、细节更丰富。'''

        """ *** 特征金字塔融合模块(FPFM) *** """
        # --- 把不同深度的特征图（x4_0, x3_1, x2_2, x1_3, x0_4）统一到同一尺寸和通道数，再融合 ---
        # 用一个 block 做特征整合，抑制冗余，提升表达能力   
        self.conv0_4_final = self._make_layer(block, nb_filter[0]*5, nb_filter[0]) 
        # --- 用 1×1 卷积统一通道数（都变成 32）---   也就是把通道数“投影”到目标维度（512→32）（H×W不变）
        # 压缩通道：用 1×1 卷积把深层特征通道数统一为 nb0,
        # 是为了后续尺寸对齐：用多尺度上采样
        # !!! 所有 x0_* 都是 256×256×32！因为它们都在第0层（原始分辨率）
        self.conv0_4_1x1 = nn.Conv2d(nb_filter[4], nb_filter[0], kernel_size=1, stride=1) # x4_0 是 nb4 → conv0_4_1x1 → nb0
        self.conv0_3_1x1 = nn.Conv2d(nb_filter[3], nb_filter[0], kernel_size=1, stride=1) # x3_1 是 nb3 → conv0_3_1x1 → nb0
        self.conv0_2_1x1 = nn.Conv2d(nb_filter[2], nb_filter[0], kernel_size=1, stride=1)
        self.conv0_1_1x1 = nn.Conv2d(nb_filter[1], nb_filter[0], kernel_size=1, stride=1)

        """输出层（分类头）"""
        if self.deep_supervision:
            # 把 nb0 通道 → num_classes 通道, 不改变空间尺寸（H×W 不变）
            # --- 目的：将多通道特征整合为单通道输出，nb0个输入通道的线性组合（通过卷积权重矩阵学得的加权求和）---
            # 把不同尺度、不同通道的特征图 统一到 256×256×32，然后融合
            self.final1 = nn.Conv2d (nb_filter[0], num_classes, kernel_size=1)
            self.final2 = nn.Conv2d (nb_filter[0], num_classes, kernel_size=1)
            self.final3 = nn.Conv2d (nb_filter[0], num_classes, kernel_size=1)
            self.final4 = nn.Conv2d (nb_filter[0], num_classes, kernel_size=1)
        else:
            self.final  = nn.Conv2d (nb_filter[0], num_classes, kernel_size=1)

    def _make_layer(self, block, input_channels,  output_channels, num_blocks=1):
        # 构建一个由多个相同 block 组成的序列模块，其中第一个 block 负责调整输入通道数到目标通道数，后续 block 保持通道数不变 
        layers = []
        layers.append(block(input_channels, output_channels))
        for i in range(num_blocks-1): # 因为第一个已单独添加
            layers.append(block(output_channels, output_channels))
        return nn.Sequential(*layers)
    """" ===步骤=== """
    # 1. 编码（下采样） 获取高层语义信息；用pool扩大Receptive Field。提取从低级（边缘/纹理）到 高级（结构/语义）的特征
    # 2. 获取多尺度信息，密集融合（横向 + 斜向跳连）。尺度 = 空间分辨率 + 语义层次
    # 3. 通过上采样，融合多尺度特征
    def forward(self, input, return_features=False):
        x0_0 = self.conv0_0(input)
        x1_0 = self.conv1_0(self.pool(x0_0))
        x0_1 = self.conv0_1(torch.cat([x0_0, self.up(x1_0)], 1))

        x2_0 = self.conv2_0(self.pool(x1_0))
        x1_1 = self.conv1_1(torch.cat([x1_0, self.up(x2_0),self.down(x0_1)], 1))
        x0_2 = self.conv0_2(torch.cat([x0_0, x0_1, self.up(x1_1)], 1))

        x3_0 = self.conv3_0(self.pool(x2_0))
        x2_1 = self.conv2_1(torch.cat([x2_0, self.up(x3_0),self.down(x1_1)], 1))
        x1_2 = self.conv1_2(torch.cat([x1_0, x1_1, self.up(x2_1),self.down(x0_2)], 1))
        x0_3 = self.conv0_3(torch.cat([x0_0, x0_1, x0_2, self.up(x1_2)], 1))

        # 尺寸对齐：用多尺度上采样。例如：x4_0 尺寸最小 → up_16 放大 16 倍 → 与输入同尺寸
        x4_0 = self.conv4_0(self.pool(x3_0))
        x3_1 = self.conv3_1(torch.cat([x3_0, self.up(x4_0),self.down(x2_1)], 1))
        x2_2 = self.conv2_2(torch.cat([x2_0, x2_1, self.up(x3_1),self.down(x1_2)], 1))
        x1_3 = self.conv1_3(torch.cat([x1_0, x1_1, x1_2, self.up(x2_2),self.down(x0_3)], 1))
        x0_4 = self.conv0_4(torch.cat([x0_0, x0_1, x0_2, x0_3, self.up(x1_3)], 1))

        '''多尺度融合(Final fusion)'''
        # 再用一个 block 整合信息（去冗余、增强表达）,输入 160 → 输出 32 通道
        Final_x0_4 = self.conv0_4_final(
            # 拼接融合    通道数 = nb0 * 5（5 个 nb0 拼起来）
            # 拼接：在通道维度（dim=1）合并
            torch.cat([self.up_16(self.conv0_4_1x1(x4_0)),self.up_8(self.conv0_3_1x1(x3_1)),
                       self.up_4 (self.conv0_2_1x1(x2_2)),self.up  (self.conv0_1_1x1(x1_3)), x0_4], dim=1)) # 256×256×(32×5) = 256×256×160
        '''
            对data逐层提取特征(编码 + 解码) → 得到中间特征图（多通道）
            再用 1x1 卷积 把这些特征图变为预测值 → 变成 num_classes 通道 (这里是 1)
            # “3通道 → 1通道” 是模型的正常行为, 也是所有分割网络(U-Net, UNet++等)的标准做法
            '''
        if self.deep_supervision:
            # output是四张图（batch_size=4）,其对应的 GT lable
            output1 = self.final1(x0_1)  # x0_1 是特征图 → final1 是 1x1 卷积 → output1 是预测图
            output2 = self.final2(x0_2)
            output3 = self.final3(x0_3)
            output4 = self.final4(Final_x0_4) # 最终的输出L(0,4)
            output = [output1, output2, output3, output4]
            # output = output4
        else:
            output = self.final(Final_x0_4)
    
        '''返回关键特征'''
        if return_features:
            features = {
                'x1_0': x1_0,
                'x2_0': x2_0,
                'x3_0': x3_0,
                'x4_0': x4_0,
                'x0_4': x0_4, # 第一层
                'x1_3': x1_3,
                'x2_2': x2_2,
                'x3_1': x3_1,
                'Final_x0_4': Final_x0_4,
                'x0_0': x0_0,}
            return output, features
        else:
            return output
