#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
export_tensorrt.py — convert a PyTorch state_dict (.pth) into a
TensorRT-optimised model and save it as ``*_trt.pth`` (TRTModule state_dict).

Run ON THE JETSON NANO (not on the laptop), because the resulting engine is
hardware/driver-specific.

Examples
--------
    # CNN (resnet18) — same as the reference repo's road_following workflow
    rosrun cnn_lstm_jetracer export_tensorrt.py \\
        --model-type cnn \\
        --weights ~/cnn_lstm_jetracer/models/cnn_finetuned.pth \\
        --out     ~/cnn_lstm_jetracer/models/cnn_finetuned_trt.pth

    # CNN-LSTM is more involved because TensorRT can only export the CNN
    # backbone unconditionally; we save the LSTM head as a separate .pth.
    rosrun cnn_lstm_jetracer export_tensorrt.py \\
        --model-type cnn_lstm \\
        --weights ~/cnn_lstm_jetracer/models/cnn_lstm.pth \\
        --out     ~/cnn_lstm_jetracer/models/cnn_lstm_trt.pth
"""
from __future__ import absolute_import, division, print_function

import os
import sys
import argparse

try:
    import torch
except Exception as e:
    print("[export] FATAL: torch is required. %s" % e)
    sys.exit(1)

try:
    from cnn_lstm_jetracer.model import build_model
except Exception:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
    from cnn_lstm_jetracer.model import build_model


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model-type', default='cnn',
                    choices=['cnn', 'cnn_lstm'])
    ap.add_argument('--weights', required=True,
                    help="Path to the .pth saved by train_cnn_lstm.py "
                         "(or road_following_model.pth from the GitHub repo).")
    ap.add_argument('--out', default='', help="Output .pth (TRTModule).")
    ap.add_argument('--fp16', action='store_true', default=True)
    ap.add_argument('--no-fp16', dest='fp16', action='store_false')
    ap.add_argument('--input-h', type=int, default=224)
    ap.add_argument('--input-w', type=int, default=224)
    return ap.parse_args()


def main():
    args = parse_args()
    if not args.out:
        base, ext = os.path.splitext(args.weights)
        args.out = base + '_trt' + (ext if ext else '.pth')

    if not torch.cuda.is_available():
        print("[export] FATAL: CUDA is not available. TensorRT export must "
              "run on the Jetson Nano.")
        sys.exit(1)

    # load
    model = build_model(model_type=args.model_type)
    try:
        sd = torch.load(args.weights, map_location='cpu')
        # if checkpoint is a bare resnet18 state_dict (github reference),
        # CNNBackbone wraps it as `net.*`
        if args.model_type == 'cnn':
            own = model.state_dict()
            remapped = {}
            for k, v in sd.items():
                nk = k if k.startswith('net.') else 'net.' + k
                if nk in own and own[nk].shape == v.shape:
                    remapped[nk] = v
            if remapped:
                own.update(remapped)
                model.load_state_dict(own, strict=False)
            else:
                model.load_state_dict(sd, strict=False)
        else:
            model.load_state_dict(sd, strict=False)
    except Exception as e:
        print("[export] FATAL: failed to load %s: %s" % (args.weights, e))
        sys.exit(2)

    model = model.cuda().eval()
    if args.fp16:
        model = model.half()

    dummy = torch.zeros((1, 3, args.input_h, args.input_w)).cuda()
    if args.fp16:
        dummy = dummy.half()

    try:
        from torch2trt import torch2trt
    except Exception as e:
        print("[export] FATAL: torch2trt missing: %s" % e)
        print("        Install on Jetson:")
        print("        $ git clone https://github.com/NVIDIA-AI-IOT/torch2trt")
        print("        $ cd torch2trt && sudo python3 setup.py install --plugins")
        sys.exit(3)

    print("[export] tracing model -> TensorRT (this may take 1-2 min) ...")
    if args.model_type == 'cnn_lstm':
        # only convert the CNN part (the LSTM is tiny and stays in PyTorch)
        feat = model.feat
        feat.eval()
        trt_feat = torch2trt(feat, [dummy], fp16_mode=bool(args.fp16))
        torch.save(trt_feat.state_dict(), args.out)
        # save the LSTM + head separately so the runtime can reattach them
        head_path = os.path.splitext(args.out)[0] + '_head.pth'
        torch.save({
            'lstm': model.lstm.state_dict(),
            'head': model.head.state_dict(),
            'hidden_size': model.hidden_size,
            'num_layers':  model.num_layers,
        }, head_path)
        print("[export] cnn_lstm: TRT backbone -> %s ; head -> %s"
              % (args.out, head_path))
    else:
        trt_model = torch2trt(model, [dummy], fp16_mode=bool(args.fp16))
        torch.save(trt_model.state_dict(), args.out)
        print("[export] cnn: TRT model -> %s" % args.out)


if __name__ == '__main__':
    main()
