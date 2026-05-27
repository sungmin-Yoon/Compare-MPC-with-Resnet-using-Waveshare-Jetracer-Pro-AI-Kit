#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_cnn_lstm.py — train or fine-tune the lane-following regressor.

Two model variants (selected with --model-type):
    * cnn        - drop-in replacement for `interactive_regression.ipynb`
                   (ResNet18 + Linear(512, 2), MSE on apex x,y)
    * cnn_lstm   - ResNet18 features + LSTM head; trains on sequences

Continued training from the GitHub checkpoint
---------------------------------------------
Pass ``--pretrained road_following_model.pth`` to warm-start. For ``cnn``
this is a direct ``load_state_dict`` (the checkpoint IS a torchvision
ResNet18 state_dict). For ``cnn_lstm`` only the ResNet18 backbone tensors
are copied; the LSTM head is initialised fresh and the whole network is
fine-tuned end-to-end (use ``--freeze-backbone`` to keep the CNN frozen
and only train the LSTM, which is useful when you have very little
sequence-labelled data).

Datasets follow the JetCam ``XYDataset`` layout:
    <root>/<category>/<x>_<y>_<uuid>.jpg
or, if you collected data via this package's ``data_collect_node.py``:
    <root>/<category>/<ts>_<x>_<y>_<uuid>.jpg     (preferred for cnn_lstm)

Typical usage on Jetson
-----------------------
    # 1) Fine-tune the released GitHub checkpoint on YOUR track images
    rosrun cnn_lstm_jetracer train_cnn_lstm.py \\
        --data ~/cnn_lstm_jetracer/data/road_following_A \\
        --data ~/cnn_lstm_jetracer/data/road_following_B \\
        --pretrained ~/cnn_lstm_jetracer/models/road_following_model.pth \\
        --epochs 30 --batch-size 8 --lr 1e-4 \\
        --out ~/cnn_lstm_jetracer/models/cnn_finetuned.pth \\
        --model-type cnn

    # 2) Train a CNN-LSTM on top of the same backbone
    rosrun cnn_lstm_jetracer train_cnn_lstm.py \\
        --data ~/cnn_lstm_jetracer/data/road_following_A \\
        --pretrained ~/cnn_lstm_jetracer/models/road_following_model.pth \\
        --model-type cnn_lstm --seq-len 5 \\
        --epochs 40 --batch-size 4 --lr 5e-5 \\
        --out ~/cnn_lstm_jetracer/models/cnn_lstm.pth
"""
from __future__ import absolute_import, division, print_function

import os
import sys
import time
import argparse

import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, ConcatDataset, random_split
except Exception as e:
    print("[train] FATAL: PyTorch is required. %s" % e)
    sys.exit(1)

# package imports
try:
    from cnn_lstm_jetracer.model import build_model
    from cnn_lstm_jetracer.dataset import XYDatasetCompat, SequenceXYDataset
except Exception:
    # if running directly from the source tree without `source devel/setup.bash`
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
    from cnn_lstm_jetracer.model import build_model
    from cnn_lstm_jetracer.dataset import XYDatasetCompat, SequenceXYDataset


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', action='append', default=[], required=True,
                    help="Dataset root (repeatable). Each one is an XYDataset "
                         "directory containing CATEGORY subfolders.")
    ap.add_argument('--categories', default='apex',
                    help="Comma-separated list of categories to include.")
    ap.add_argument('--model-type', default='cnn',
                    choices=['cnn', 'cnn_lstm'],
                    help="Model variant.")
    ap.add_argument('--pretrained', default='',
                    help="State-dict (e.g. road_following_model.pth) to load.")
    ap.add_argument('--out', default='./model_out.pth',
                    help="Path to save the trained state_dict.")
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--weight-decay', type=float, default=0.0)
    ap.add_argument('--val-split', type=float, default=0.1)
    ap.add_argument('--seq-len', type=int, default=5,
                    help="Only used for cnn_lstm.")
    ap.add_argument('--num-workers', type=int, default=2)
    ap.add_argument('--freeze-backbone', action='store_true')
    ap.add_argument('--no-cuda', action='store_true')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--log-every', type=int, default=20)
    ap.add_argument('--save-best-only', action='store_true')
    return ap.parse_args()


def build_dataset(args):
    cats = [c.strip() for c in args.categories.split(',') if c.strip()]
    ds_list = []
    for root in args.data:
        if not os.path.isdir(root):
            print("[train] WARN: data path does not exist: %s" % root)
            continue
        if args.model_type == 'cnn_lstm':
            ds = SequenceXYDataset(root, categories=cats,
                                   seq_len=args.seq_len)
        else:
            ds = XYDatasetCompat(root, categories=cats)
        if len(ds) > 0:
            print("[train] %s -> %d samples" % (root, len(ds)))
            ds_list.append(ds)
    if not ds_list:
        print("[train] FATAL: no samples found across the data roots.")
        sys.exit(2)
    full = ConcatDataset(ds_list) if len(ds_list) > 1 else ds_list[0]
    if args.val_split > 0 and len(full) >= 10:
        n_val = max(1, int(len(full) * args.val_split))
        n_trn = len(full) - n_val
        return random_split(full, [n_trn, n_val],
                            generator=torch.Generator().manual_seed(args.seed))
    return full, None


def load_pretrained(model, ckpt_path, model_type, device='cpu'):
    if not ckpt_path:
        return
    if not os.path.isfile(ckpt_path):
        print("[train] WARN: pretrained path missing: %s" % ckpt_path)
        return
    sd = torch.load(ckpt_path, map_location=device)
    if model_type == 'cnn_lstm':
        n, _ = model.load_resnet18_fc_checkpoint(ckpt_path, strict=False)
        print("[train] cnn_lstm warm-start: %d backbone tensors copied" % n)
        return
    # cnn — checkpoint is the bare torchvision ResNet18 state_dict; our
    # CNNBackbone wraps it in `.net`
    own = model.state_dict()
    remapped = {}
    for k, v in sd.items():
        nk = k if k.startswith('net.') else 'net.' + k
        if nk in own and own[nk].shape == v.shape:
            remapped[nk] = v
    own.update(remapped)
    res = model.load_state_dict(own, strict=False)
    print("[train] cnn warm-start: %d/%d tensors loaded "
          "(missing=%d, unexpected=%d)" % (
              len(remapped), len(own),
              len(getattr(res, 'missing_keys',     [])),
              len(getattr(res, 'unexpected_keys', []))))


def mse_loss(pred_xy, target_xy):
    # both (B, 2); use mean over both coords
    return torch.mean((pred_xy - target_xy) ** 2)


def run_epoch(model, loader, optimizer, device, is_train, log_every=20):
    model.train() if is_train else model.eval()
    total, sum_loss = 0, 0.0
    t0 = time.time()
    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for it, batch in enumerate(loader):
            frames, _cat, xy = batch
            frames = frames.to(device, non_blocking=True)
            xy     = xy.to(device, non_blocking=True)
            if is_train:
                optimizer.zero_grad()
            pred = model(frames)
            loss = mse_loss(pred, xy)
            if is_train:
                loss.backward()
                optimizer.step()
            sum_loss += float(loss.item()) * xy.size(0)
            total    += xy.size(0)
            if log_every > 0 and (it + 1) % log_every == 0:
                rate = total / max(time.time() - t0, 1e-6)
                print("    iter %5d  loss=%.5f  %d samples (%.0f/s)"
                      % (it + 1, sum_loss / max(total, 1), total, rate))
    return sum_loss / max(total, 1)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = 'cuda' if (torch.cuda.is_available() and not args.no_cuda) \
                    else 'cpu'
    print("[train] device=%s  model_type=%s  pretrained=%s  out=%s"
          % (device, args.model_type, args.pretrained or '<none>', args.out))

    # data
    trn_ds, val_ds = build_dataset(args)
    print("[train] train size=%d  val size=%s"
          % (len(trn_ds), str(len(val_ds)) if val_ds else '0'))

    trn_loader = DataLoader(trn_ds, batch_size=args.batch_size, shuffle=True,
                            num_workers=args.num_workers, pin_memory=True,
                            drop_last=False)
    val_loader = None
    if val_ds is not None:
        val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                                shuffle=False, num_workers=args.num_workers,
                                pin_memory=True)

    # model
    model = build_model(model_type=args.model_type,
                        freeze_backbone=args.freeze_backbone)
    load_pretrained(model, args.pretrained, args.model_type, device='cpu')
    model = model.to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print("[train] params: trainable=%d / total=%d" % (n_train, n_total))

    # optimiser
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=args.weight_decay)

    best_val = float('inf')
    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    for ep in range(1, args.epochs + 1):
        print("\n[train] epoch %d/%d" % (ep, args.epochs))
        trn_loss = run_epoch(model, trn_loader, optimizer, device,
                             is_train=True, log_every=args.log_every)
        msg = "[train] epoch %d  train_loss=%.5f" % (ep, trn_loss)
        if val_loader is not None:
            val_loss = run_epoch(model, val_loader, None, device,
                                 is_train=False, log_every=0)
            msg += "  val_loss=%.5f" % val_loss
            is_best = val_loss < best_val
        else:
            val_loss = trn_loss
            is_best = val_loss < best_val
        if is_best:
            best_val = val_loss
        print(msg + ("  [BEST]" if is_best else ""))

        # checkpoint
        if args.save_best_only and not is_best:
            continue
        torch.save(model.state_dict(), args.out)
        # also keep a per-epoch backup if not "best-only"
        if not args.save_best_only:
            base, ext = os.path.splitext(args.out)
            torch.save(model.state_dict(),
                       base + ("_ep%03d" % ep) + ext)

    print("\n[train] done. best_val=%.5f  saved -> %s" % (best_val, args.out))


if __name__ == '__main__':
    main()
