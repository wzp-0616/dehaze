import os
import argparse
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from utils import AverageMeter
from datasets.loader import RESIDEDataset

# 导入刚刚编写的 DehazeAnythingV2 模型 (假设你保存为 dehaze_dpt.py)
from depth_anything_v2.DehazeAnythingV2 import DehazeAnythingV2

parser = argparse.ArgumentParser()
parser.add_argument('--encoder', default='vits', choices=['vits', 'vitb', 'vitl', 'vitg'], help='DINOv2 encoder size')
parser.add_argument('--num_workers', default=8, type=int, help='number of workers')
parser.add_argument('--no_autocast', action='store_false', default=True, help='disable autocast')
parser.add_argument('--save_dir', default='./saved_models/', type=str, help='path to models saving')
parser.add_argument('--data_dir', default='./data', type=str, help='path to dataset')
parser.add_argument('--log_dir', default='./logs/', type=str, help='path to logs')
parser.add_argument('--dataset', default='RESIDE-IN', type=str, help='dataset name')
parser.add_argument('--exp', default='indoor', type=str, help='experiment setting')
parser.add_argument('--gpu', default='0,1,2,3', type=str, help='GPUs used for training')
args = parser.parse_args()

os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

# DINOv2 要求的 ImageNet 均值和标准差
IMG_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMG_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)



def preprocess_inputs(source_img, target_img):
    """
    DehazeFormer的 PairLoader 默认将图像 Normalize 到了 [-1, 1]。
    在这里我们将它们还原，并为源图像套用 DINOv2 需要的 ImageNet 归一化。
    """
    # 1. 还原到 [0, 1]
    source_01 = source_img * 0.5 + 0.5
    target_01 = target_img * 0.5 + 0.5

    # 2. 为输入图像应用 ImageNet 归一化
    source_norm = (source_01 - IMG_MEAN.to(source_img.device)) / IMG_STD.to(source_img.device)

    # 3. 补齐分辨率为 14 的倍数 (DINOv2 patch size = 14)
    _, _, h, w = source_norm.shape
    pad_h = (14 - h % 14) % 14
    pad_w = (14 - w % 14) % 14

    if pad_h > 0 or pad_w > 0:
        source_norm = F.pad(source_norm, (0, pad_w, 0, pad_h), mode='reflect')

    return source_norm, target_01, h, w


def train(train_loader, network, criterion, optimizer, scaler):
    losses = AverageMeter()
    torch.cuda.empty_cache()
    network.train()

    for batch in train_loader:
        source_img = batch['source'].cuda()
        target_img = batch['target'].cuda()

        print('source shape:', source_img.shape)
        print('target shape:', target_img.shape)
        break

    for batch in train_loader:
        source_img = batch['source'].cuda()
        target_img = batch['target'].cuda()

        # 预处理与反射填充
        source_norm, target_01, orig_h, orig_w = preprocess_inputs(source_img, target_img)

        with autocast(args.no_autocast):
            output = network(source_norm)

            # 如果之前进行了 Padding，将预测结果裁剪回原尺寸以计算 Loss
            if output.shape[2:] != (orig_h, orig_w):
                output = output[:, :, :orig_h, :orig_w]

            loss = criterion(output, target_01)

        losses.update(loss.item())

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    return losses.avg


def valid(val_loader, network):
    PSNR = AverageMeter()
    torch.cuda.empty_cache()
    network.eval()

    for batch in val_loader:
        source_img = batch['source'].cuda()
        target_img = batch['target'].cuda()

        source_norm, target_01, orig_h, orig_w = preprocess_inputs(source_img, target_img)

        with torch.no_grad():
            output = network(source_norm)

            # 裁剪回原尺寸
            if output.shape[2:] != (orig_h, orig_w):
                output = output[:, :, :orig_h, :orig_w]

            # 模型使用了 Sigmoid，将其严格钳制在 [0, 1] 防止浮点溢出
            output = output.clamp_(0, 1)

        # 计算 PSNR (Target 和 Output 都在 [0, 1] 范围)
        mse_loss = F.mse_loss(output, target_01, reduction='none').mean((1, 2, 3))
        psnr = 10 * torch.log10(1 / mse_loss).mean()
        PSNR.update(psnr.item(), source_img.size(0))

    return PSNR.avg


if __name__ == '__main__':
    # 尝试读取配置文件，如果你不需要外部 config，可直接在下面硬编码超参数
    setting_filename = os.path.join('configs', args.exp, 'dehazeformer-s.json')
    if not os.path.exists(setting_filename):
        setting_filename = os.path.join('configs', args.exp, 'default.json')

    with open(setting_filename, 'r') as f:
        setting = json.load(f)

    # 1. 实例化我们的 DehazeAnythingV2
    model_configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
        'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
    }

    print(f"==> Building DehazeAnythingV2 with encoder: {args.encoder}")
    network = DehazeAnythingV2(**model_configs[args.encoder])
    network = nn.DataParallel(network).cuda()

    criterion = nn.L1Loss()

    # 2. 分层学习率：Encoder部分使用较小学习率，Decoder（新初始化的）使用正常学习率
    decoder_lr = setting.get('lr', 0.0001)
    encoder_lr = decoder_lr * 0.1

    param_groups = [
        {'params': [param for name, param in network.named_parameters() if 'pretrained' in name], 'lr': encoder_lr},
        {'params': [param for name, param in network.named_parameters() if 'pretrained' not in name], 'lr': decoder_lr}
    ]

    if setting.get('optimizer', 'adamw') == 'adam':
        optimizer = torch.optim.Adam(param_groups, betas=(0.9, 0.999), weight_decay=0.01)
    else:
        optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999), weight_decay=0.01)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=setting['epochs'],
                                                           eta_min=decoder_lr * 1e-2)
    scaler = GradScaler()

    # 3. 准备数据集
    dataset_train_dir = '/home/wzp/depth_anything_v2/Depth-Anything-V2/data/RESIDE-IN/train'
    dataset_test_dir = '/home/wzp/depth_anything_v2/Depth-Anything-V2/data/RESIDE-IN/test'

    train_dataset = RESIDEDataset(
        dataset_train_dir,
        mode='train',
        size=setting.get('patch_size', 256),
        edge_decay=setting.get('edge_decay', 0),
        only_h_flip=setting.get('only_h_flip', False),
    )

    val_dataset = RESIDEDataset(
        dataset_test_dir,
        mode='valid',
        size=setting.get('patch_size', 256),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=min(setting.get('batch_size', 16), 4),
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        num_workers=args.num_workers,
        pin_memory=True
    )
    # # dataset_dir = os.path.join(args.data_dir, args.dataset)
    # dataset_train_dir = '/home/wzp/depth_anything_v2/Depth-Anything-V2/data/RESIDE-IN/train'
    # dataset_test_dir = '/home/wzp/depth_anything_v2/Depth-Anything-V2/data/RESIDE-IN/test'
    # # train_dataset = RESIDEDataset(dataset_dir, 'train', 'train',
    # #                            setting['patch_size'], setting.get('edge_decay', 0), setting.get('only_h_flip', False))
    # train_dataset = RESIDEDataset(dataset_train_dir)
    # train_loader = DataLoader(train_dataset,
    #                           batch_size=setting['batch_size'],
    #                           shuffle=True,
    #                           num_workers=args.num_workers,
    #                           pin_memory=True,
    #                           drop_last=True)
    #
    # # val_dataset = RESIDEDataset(dataset_dir, 'test', setting.get('valid_mode', 'test'), setting['patch_size'])
    # val_dataset = RESIDEDataset(dataset_test_dir)
    # val_loader = DataLoader(val_dataset,
    #                         batch_size=setting.get('batch_size', 1),  # 测试时 batch 最好可以小一点
    #                         num_workers=args.num_workers,
    #                         pin_memory=True)

    # 4. 日志与模型保存
    save_name = f"DehazeAnythingV2_{args.encoder}"
    save_dir = os.path.join(args.save_dir, args.exp)
    os.makedirs(save_dir, exist_ok=True)

    if not os.path.exists(os.path.join(save_dir, save_name + '.pth')):
        print('==> Start training...')

        writer = SummaryWriter(log_dir=os.path.join(args.log_dir, args.exp, save_name))
        best_psnr = 0

        for epoch in tqdm(range(setting['epochs'] + 1)):
            loss = train(train_loader, network, criterion, optimizer, scaler)
            writer.add_scalar('train_loss', loss, epoch)

            scheduler.step()

            if epoch % setting.get('eval_freq', 1) == 0:
                avg_psnr = valid(val_loader, network)
                writer.add_scalar('valid_psnr', avg_psnr, epoch)

                if avg_psnr > best_psnr:
                    best_psnr = avg_psnr
                    torch.save({'state_dict': network.state_dict()},
                               os.path.join(save_dir, save_name + '.pth'))

                writer.add_scalar('best_psnr', best_psnr, epoch)
                print(f"Epoch: {epoch} | Loss: {loss:.4f} | PSNR: {avg_psnr:.2f} | Best PSNR: {best_psnr:.2f}")

    else:
        print('==> Existing trained model found, exiting or you can write resume logic here.')