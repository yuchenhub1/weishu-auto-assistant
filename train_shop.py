"""CPU training for a single-class, single-anchor shop portrait YOLO.

Input shops.npy = RGB video frames sampled every 30 frames at 60 fps,
cropped to x=361:1674, y=800:1079. Only samples before 145 s may train.
Training dependencies are unnecessary for desktop inference.
Run python train_shop.py shops.npy [--steps 750] [--output assets/shop_yolo.onnx]
"""
from pathlib import Path
import argparse
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def train_labels():
    # Manual slot labels. Omit moving cards during refresh.
    skip = {58, 74, 118, 130, 136, 200, 214, 248, 264}
    labels = {i: "011111" for i in range(0, 270, 2) if i not in skip}
    exceptions = {
        "000000": [68, 70, 72, 156, 158, 162, 164, 166, 168, 170, 260, 262],
        "010111": [116, 152, 154, 160, 172, 174, 176],
        "000111": [146, 148, 150, 254, 256],
        "011101": [222, 224],
        "010101": [226],
        "011011": [258, 266, 268],
    }
    for mask, indices in exceptions.items():
        labels.update(dict.fromkeys(indices, mask))
    assert max(labels) < 290
    return labels


def dataset(path):
    frames = np.load(path, mmap_mode="r", allow_pickle=False)
    tiles = [[], []]
    backgrounds = []
    for i, mask in train_labels().items():
        row = cv2.resize(frames[i], (384, 80), interpolation=cv2.INTER_AREA)
        if "1" not in mask:
            backgrounds.append(row)
        else:
            for tile, label in zip(np.hsplit(row, 6), mask):
                tiles[int(label)].append(tile)
    return tiles, backgrounds


def example(rng, tiles, backgrounds):
    target = np.zeros((5, 5, 24), np.float32)
    if rng.random() < .08:
        row = backgrounds[rng.integers(len(backgrounds))].copy()
        if rng.random() < .4:
            row[:] = rng.integers(0, 256, size=(1, 1, 3))
        positive = []
    else:
        mask = rng.random(6) < rng.uniform(.35, .96)
        groups = [tiles[int(label)] for label in mask]
        row = np.hstack([group[rng.integers(len(group))] for group in groups])
        positive = np.flatnonzero(mask)
    zx, zy = rng.uniform(.96, 1.04), rng.uniform(.9, 1.10)
    tx = 192 * (1 - zx) + rng.uniform(-7, 7)
    ty = 40 * (1 - zy) + rng.uniform(-7, 7)
    row = cv2.warpAffine(row, np.float32([[zx, 0, tx], [0, zy, ty]]),
                         (384, 80), borderMode=cv2.BORDER_REPLICATE)
    row = cv2.convertScaleAbs(row, alpha=rng.uniform(.70, 1.22), beta=rng.uniform(-9, 11))
    if rng.random() < .2:
        row = cv2.GaussianBlur(row, (3, 3), .55)
    # Slot annotations map to the fixed portrait window of the shop card.
    for slot in positive:
        cx = ((64 * slot + 43) * zx + tx) / 16
        cy = (26 * zy + ty) / 16
        target[:, int(cy), int(cx)] = [1, cx % 1, cy % 1, np.log(zx), np.log(zy)]
    return row, target


def block(c, n, s=1):
    return nn.Sequential(nn.Conv2d(c, n, 3, s, 1, bias=False),
                         nn.BatchNorm2d(n), nn.LeakyReLU(.1))


def train(path, steps, output):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(184)
    rng = np.random.default_rng(952)
    tiles, backgrounds = dataset(path)
    print("negative and positive cards:", *map(len, tiles),
          "non-shop rows:", len(backgrounds), flush=True)
    net = nn.Sequential(block(3, 8, 2), block(8, 16, 2), block(16, 24, 2),
                        block(24, 32), block(32, 48, 2), block(48, 48),
                        block(48, 32), nn.Conv2d(32, 5, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00015)
    for k in range(steps):
        images, targets = zip(*(example(rng, tiles, backgrounds) for _ in range(12)))
        x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255.
        y = torch.from_numpy(np.stack(targets))
        p = net(x)
        obj = y[:, 0]
        weight = 1 + obj * 4
        focal = (p[:, 0].sigmoid() - obj).abs().pow(1.5)
        bce = F.binary_cross_entropy_with_logits(p[:, 0], obj, reduction="none")
        loc = ((p[:, 1:3].sigmoid() - y[:, 1:3]) ** 2).sum(1)
        wh = ((p[:, 3:] - y[:, 3:]) ** 2).sum(1)
        loss = ((bce * weight * focal).sum() + ((6 * loc + wh) * obj).sum()) / obj.sum().clamp_min(1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
        if (k + 1) % 100 == 0 or k + 1 == steps:
            print(k + 1, round(loss.item(), 4), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    net.eval()
    torch.onnx.export(net, torch.zeros(1, 3, 80, 384), str(output),
                      opset_version=12, input_names=["rgb"], output_names=["grid"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--steps", type=int, default=750)
    parser.add_argument("--output", type=Path, default=Path("assets/shop_yolo.onnx"))
    args = parser.parse_args()
    train(args.path, args.steps, args.output)
