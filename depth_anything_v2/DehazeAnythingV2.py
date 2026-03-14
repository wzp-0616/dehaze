import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import Compose

from .dinov2 import DINOv2
# from .util.blocks import _make_scratch
from .util.blocks import FeatureFusionBlock, _make_scratch
from .util.transform import Resize, NormalizeImage, PrepareForNet
from .dpt import FeatureFusionBlock
# 导入 DehazeFormer 的核心模块
# from .dehazeformer import BasicLayer, SKFusion, RLN


# class DehazeFormerFusionBlock(nn.Module):
#     """
#     使用 DehazeFormer 核心组件进行多尺度特征融合的 Block
#     """
#
#     def __init__(self, dim, network_depth, depth=2, num_heads=4, window_size=8):
#         super(DehazeFormerFusionBlock, self).__init__()
#         self.dim = dim
#
#         # DehazeFormer 使用 SKFusion 进行特征的通道注意力融合
#         self.fusion = SKFusion(dim)
#
#         # DehazeFormer 的基础 Transformer Block (带有基于窗口的自注意力)
#         self.layer = BasicLayer(
#             network_depth=network_depth,
#             dim=dim,
#             depth=depth,
#             num_heads=num_heads,
#             mlp_ratio=4.,
#             norm_layer=RLN,
#             window_size=window_size,
#             attn_ratio=1 / 2,
#             attn_loc='last',
#             conv_type='DWConv'
#         )
#
#     def forward(self, *xs, size=None):
#         if len(xs) == 2:
#             x_deep, x_shallow = xs[0], xs[1]
#             target_size = x_shallow.shape[2:] if size is None else size
#
#             # 对齐分辨率
#             if x_deep.shape[2:] != target_size:
#                 x_deep = F.interpolate(x_deep, size=target_size, mode="bilinear", align_corners=True)
#
#             # 使用 SKFusion 进行融合并添加残差
#             out = self.fusion([x_deep, x_shallow]) + x_shallow
#         else:
#             out = xs[0]
#
#         out = self.layer(out)
#
#         if size is not None and out.shape[2:] != size:
#             out = F.interpolate(out, size=size, mode="bilinear", align_corners=True)
#         elif size is None and len(xs) == 1:
#             out = F.interpolate(out, scale_factor=2, mode="bilinear", align_corners=True)
#
#         return out

def _make_fusion_block(features, use_bn=False, size=None):
    return FeatureFusionBlock(
        features,
        nn.ReLU(False),
        deconv=False,
        bn=use_bn,
        expand=False,
        align_corners=True,
        size=size,
    )
class DehazeFormerHead(nn.Module):
    """
    直接输出清晰图像的 DehazeFormer 检测头
    """

    def __init__(
            self,
            in_channels,  # vitl: 1024
            features=256,
            out_channels=[256, 512, 1024, 1024],
            use_clstoken=False,
            window_size=8
    ):
        super(DehazeFormerHead, self).__init__()
        self.use_clstoken = use_clstoken

        self.projects = nn.ModuleList([
            nn.Conv2d(in_channels=in_channels, out_channels=out_channel, kernel_size=1, stride=1, padding=0)
            for out_channel in out_channels
        ])

        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(in_channels=out_channels[0], out_channels=out_channels[0], kernel_size=4, stride=4,
                               padding=0),
            nn.ConvTranspose2d(in_channels=out_channels[1], out_channels=out_channels[1], kernel_size=2, stride=2,
                               padding=0),
            nn.Identity(),
            nn.Conv2d(in_channels=out_channels[3], out_channels=out_channels[3], kernel_size=3, stride=2, padding=1)
        ])

        if use_clstoken:
            self.readout_projects = nn.ModuleList()
            for _ in range(len(self.projects)):
                self.readout_projects.append(nn.Sequential(nn.Linear(2 * in_channels, in_channels), nn.GELU()))

        self.scratch = _make_scratch(out_channels, features, groups=1, expand=False)
        self.scratch.stem_transpose = None

        network_depth = 8

        # self.scratch.refinenet4 = DehazeFormerFusionBlock(features, network_depth, depth=2, num_heads=4,
        #                                                   window_size=window_size)
        # self.scratch.refinenet3 = DehazeFormerFusionBlock(features, network_depth, depth=2, num_heads=4,
        #                                                   window_size=window_size)
        # self.scratch.refinenet2 = DehazeFormerFusionBlock(features, network_depth, depth=2, num_heads=4,
        #                                                   window_size=window_size)
        # self.scratch.refinenet1 = DehazeFormerFusionBlock(features, network_depth, depth=2, num_heads=4,
        #                                                   window_size=window_size)
        self.scratch.refinenet1 = _make_fusion_block(features, use_bn=False)
        self.scratch.refinenet2 = _make_fusion_block(features, use_bn=False)
        self.scratch.refinenet3 = _make_fusion_block(features, use_bn=False)
        self.scratch.refinenet4 = _make_fusion_block(features, use_bn=False)

        head_features_1 = features
        head_features_2 = 32

        self.scratch.output_conv1 = nn.Conv2d(head_features_1, head_features_1 // 2, kernel_size=3, stride=1, padding=1)

        # 核心修改：输出为 3 个通道（RGB），并加上 Sigmoid 把值映射到 [0, 1] 之间
        out_chans = 3
        self.scratch.output_conv2 = nn.Sequential(
            nn.Conv2d(head_features_1 // 2, head_features_2, kernel_size=3, stride=1, padding=1),
            nn.ReLU(True),
            nn.Conv2d(head_features_2, out_chans, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid(),  # 确保生成的图像像素在有效域[0, 1] 中
        )

    def forward(self, out_features, patch_h, patch_w):
        out = []
        for i, x in enumerate(out_features):
            if self.use_clstoken:
                x, cls_token = x[0], x[1]
                readout = cls_token.unsqueeze(1).expand_as(x)
                x = self.readout_projects[i](torch.cat((x, readout), -1))
            else:
                x = x[0]

            x = x.permute(0, 2, 1).reshape((x.shape[0], x.shape[-1], patch_h, patch_w))
            x = self.projects[i](x)
            x = self.resize_layers[i](x)

            out.append(x)

        layer_1, layer_2, layer_3, layer_4 = out
        layer_1_rn = self.scratch.layer1_rn(layer_1)
        layer_2_rn = self.scratch.layer2_rn(layer_2)
        layer_3_rn = self.scratch.layer3_rn(layer_3)
        layer_4_rn = self.scratch.layer4_rn(layer_4)

        path_4 = self.scratch.refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])
        path_3 = self.scratch.refinenet3(path_4, layer_3_rn, size=layer_2_rn.shape[2:])
        path_2 = self.scratch.refinenet2(path_3, layer_2_rn, size=layer_1_rn.shape[2:])
        path_1 = self.scratch.refinenet1(path_2, layer_1_rn, size=layer_1_rn.shape[2:])

        out = self.scratch.output_conv1(path_1)

        target_h, target_w = int(patch_h * 14), int(patch_w * 14)
        out = F.interpolate(out, (target_h, target_w), mode="bilinear", align_corners=True)

        # 直接输出预测的 RGB 图像 Tensor(B, 3, H, W)
        out_image = self.scratch.output_conv2(out)
        return out_image


class DehazeAnythingV2(nn.Module):
    def __init__(
            self,
            encoder='vitl',
            features=256,
            out_channels=[256, 512, 1024, 1024],
            use_clstoken=False,
            window_size=8
    ):
        super(DehazeAnythingV2, self).__init__()

        self.intermediate_layer_idx = {
            'vits': [2, 5, 8, 11],
            'vitb': [2, 5, 8, 11],
            'vitl': [4, 11, 17, 23],
            'vitg': [9, 19, 29, 39]
        }

        self.encoder = encoder
        self.pretrained = DINOv2(model_name=encoder)

        self.dehaze_head = DehazeFormerHead(
            in_channels=self.pretrained.embed_dim,
            features=features,
            out_channels=out_channels,
            use_clstoken=use_clstoken,
            window_size=window_size
        )

    def forward(self, x):
        patch_h, patch_w = x.shape[-2] // 14, x.shape[-1] // 14

        features = self.pretrained.get_intermediate_layers(x, self.intermediate_layer_idx[self.encoder],
                                                           return_class_token=True)
        dehazed = self.dehaze_head(features, patch_h, patch_w)

        return dehazed

    @torch.no_grad()
    def infer_image(self, raw_image, input_size=518):
        image, (h, w) = self.image2tensor(raw_image, input_size)

        dehazed = self.forward(image)

        # 插值回原始分辨率
        dehazed = F.interpolate(dehazed, (h, w), mode="bilinear", align_corners=True)[0]

        # 从 CHW 转为 HWC
        dehazed = dehazed.cpu().numpy().transpose(1, 2, 0)

        # 还原到[0, 255]的 uint8，并转化为 OpenCV 的 BGR
        dehazed = (np.clip(dehazed, 0, 1) * 255.0).astype(np.uint8)
        dehazed = cv2.cvtColor(dehazed, cv2.COLOR_RGB2BGR)

        return dehazed

    def image2tensor(self, raw_image, input_size=518):
        transform = Compose([
            Resize(
                width=input_size, height=input_size,
                resize_target=False, keep_aspect_ratio=True, ensure_multiple_of=14,
                resize_method='lower_bound', image_interpolation_method=cv2.INTER_CUBIC,
            ),
            NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            PrepareForNet(),
        ])

        h, w = raw_image.shape[:2]
        image = cv2.cvtColor(raw_image, cv2.COLOR_BGR2RGB) / 255.0

        image = transform({'image': image})['image']
        image = torch.from_numpy(image).unsqueeze(0)

        DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'

        return image.to(DEVICE), (h, w)