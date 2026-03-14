# import os
# import cv2
# import torch
# from torch.utils.data import Dataset
#
# def read_img(path):
#     img = cv2.imread(path)
#     if img is None:
#         raise FileNotFoundError(f"Cannot read image: {path}")
#     return img[:, :, ::-1].astype('float32') / 255.0  # HWC, RGB, [0,1]
#
# def hwc_to_chw(img):
#     return img.transpose(2, 0, 1)
#
# class RESIDEDataset(Dataset):
#     def __init__(self, root_dir):
#         self.hazy_dir = os.path.join(root_dir, 'hazy')
#         self.clear_dir = os.path.join(root_dir, 'GT')
#         self.images = sorted(os.listdir(self.hazy_dir))
#
#         missing = [
#             f for f in self.images
#             if not os.path.exists(os.path.join(self.clear_dir, f.split('_')[0] + '.png'))
#         ]
#         if missing:
#             raise RuntimeError(f"Missing clear images for: {missing}")
#
#     def __len__(self):
#         return len(self.images)
#
#     def __getitem__(self, idx):
#         img_name = self.images[idx]
#
#         source_img = read_img(os.path.join(self.hazy_dir, img_name)) * 2 - 1
#         clear_name = img_name.split('_')[0] + '.png'
#         target_img = read_img(os.path.join(self.clear_dir, clear_name)) * 2 - 1
#
#         # HWC -> CHW
#         source_img = torch.from_numpy(hwc_to_chw(source_img)).float()
#         target_img = torch.from_numpy(hwc_to_chw(target_img)).float()
#
#         return {
#             'source': source_img,
#             'target': target_img,
#             'filename': img_name
#         }


import os
import random
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset


def read_img(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img[:, :, ::-1].astype("float32") / 255.0  # RGB, [0,1]


def hwc_to_chw(img):
    return torch.from_numpy(img.transpose(2, 0, 1)).float()


def augment(imgs, size=256, edge_decay=0.0, only_h_flip=False):
    h, w, _ = imgs[0].shape
    hc, wc = size, size

    # 如果原图比 patch 小，先反射填充到至少 size
    if h < hc or w < wc:
        pad_h = max(0, hc - h)
        pad_w = max(0, wc - w)
        imgs = [
            np.pad(
                img,
                ((0, pad_h), (0, pad_w), (0, 0)),
                mode="reflect"
            )
            for img in imgs
        ]
        h, w, _ = imgs[0].shape

    # edge-biased 随机裁剪
    if random.random() < hc / h * edge_decay:
        hs = 0 if random.randint(0, 1) == 0 else h - hc
    else:
        hs = random.randint(0, h - hc)

    if random.random() < wc / w * edge_decay:
        ws = 0 if random.randint(0, 1) == 0 else w - wc
    else:
        ws = random.randint(0, w - wc)

    imgs = [img[hs:hs + hc, ws:ws + wc, :] for img in imgs]

    # 水平翻转
    if random.randint(0, 1) == 1:
        imgs = [np.flip(img, axis=1).copy() for img in imgs]

    # 旋转增强
    if not only_h_flip:
        rot_deg = random.randint(0, 3)
        imgs = [np.rot90(img, rot_deg, (0, 1)).copy() for img in imgs]

    return imgs


def align(imgs, size=256):
    h, w, _ = imgs[0].shape
    hc, wc = size, size

    # 如果原图比 patch 小，先反射填充
    if h < hc or w < wc:
        pad_h = max(0, hc - h)
        pad_w = max(0, wc - w)
        imgs = [
            np.pad(
                img,
                ((0, pad_h), (0, pad_w), (0, 0)),
                mode="reflect"
            )
            for img in imgs
        ]
        h, w, _ = imgs[0].shape

    hs = (h - hc) // 2
    ws = (w - wc) // 2
    imgs = [img[hs:hs + hc, ws:ws + wc, :] for img in imgs]

    return imgs


class RESIDEDataset(Dataset):
    def __init__(self, root_dir, mode="train", size=256, edge_decay=0.0, only_h_flip=False):
        assert mode in ["train", "valid", "test"]

        self.mode = mode
        self.size = size
        self.edge_decay = edge_decay
        self.only_h_flip = only_h_flip

        self.hazy_dir = os.path.join(root_dir, "hazy")
        self.clear_dir = os.path.join(root_dir, "GT")

        if not os.path.isdir(self.hazy_dir):
            raise RuntimeError(f"Hazy dir not found: {self.hazy_dir}")
        if not os.path.isdir(self.clear_dir):
            raise RuntimeError(f"GT dir not found: {self.clear_dir}")

        self.images = sorted([
            f for f in os.listdir(self.hazy_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
        ])

        self.pairs = []
        missing = []

        for hazy_name in self.images:
            gt_stem = hazy_name.split("_")[0]   # 1_1_0.90179.png -> 1 ; 1400_1.png -> 1400
            gt_name = gt_stem + ".png"
            gt_path = os.path.join(self.clear_dir, gt_name)

            if not os.path.exists(gt_path):
                missing.append(hazy_name)
            else:
                self.pairs.append((hazy_name, gt_path))

        if missing:
            print(f"[Warning] Missing GT for {len(missing)} hazy images.")
            print("First 20 missing:", missing[:20])

        if len(self.pairs) == 0:
            raise RuntimeError("No valid hazy-GT pairs found.")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        cv2.setNumThreads(0)
        cv2.ocl.setUseOpenCL(False)

        hazy_name, gt_path = self.pairs[idx]
        hazy_path = os.path.join(self.hazy_dir, hazy_name)

        source_img = read_img(hazy_path) * 2 - 1   # [-1,1]
        target_img = read_img(gt_path) * 2 - 1     # [-1,1]

        if self.mode == "train":
            source_img, target_img = augment(
                [source_img, target_img],
                size=self.size,
                edge_decay=self.edge_decay,
                only_h_flip=self.only_h_flip
            )
        elif self.mode == "valid":
            source_img, target_img = align(
                [source_img, target_img],
                size=self.size
            )
        # test 模式默认整图返回，不裁剪

        return {
            "source": hwc_to_chw(source_img),
            "target": hwc_to_chw(target_img),
            "filename": hazy_name
        }