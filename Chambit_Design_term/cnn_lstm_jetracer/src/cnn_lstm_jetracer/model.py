# -*- coding: utf-8 -*-
"""
model.py — CNN / CNN-LSTM backbone for end-to-end lane following.

Background
----------
The reference repo (https://github.com/aadil0405/Nvidia-JetRacer-Pro-AI-kit)
uses a ResNet18 trained with MSE on (x, y) apex points (regression). We keep
the ResNet18 backbone so that the pre-trained checkpoint shipped with that
repo (``road_following_model.pth``) can be loaded as a warm start; on top of
that backbone we add an OPTIONAL LSTM head that consumes a short sequence
of consecutive frames so that the model exploits temporal context.

Two model variants
------------------
- ``cnn``       :   ResNet18(features) -> Linear -> (x, y).
                    Direct drop-in for the GitHub checkpoint.
- ``cnn_lstm``  :   ResNet18(features, no fc) -> per-frame 512-D feature
                    -> LSTM(hidden=128, num_layers=1) -> Linear -> (x, y).
                    Works in two modes:
                    * batched sequences during training (B, T, 3, 224, 224)
                    * stateful single-step inference at runtime
                      (hidden state is kept across ROS callbacks).

Coordinate convention
---------------------
Output ``(x, y)`` is in normalised image space (-1, 1) just like the
original JetRacer notebook. The inference node converts ``x`` to a steering
command and (optionally) to an estimated CTE_m using lookahead/lane-width.

This module is import-safe even when PyTorch is missing (so the rest of the
ROS package — for example ``data_collect_node.py`` — can still be loaded
on a host that does not have PyTorch installed). The actual neural network
APIs raise ``ImportError`` only when used.
"""
from __future__ import absolute_import, division, print_function

import os

try:
    import torch
    import torch.nn as nn
    import torchvision
    _HAS_TORCH = True
except Exception as _e:  # noqa
    torch = None
    nn = None
    torchvision = None
    _HAS_TORCH = False
    _IMPORT_ERR = _e


MODEL_INPUT_HW = (224, 224)   # (H, W) used both at train and inference time.


# ============================================================================
#  ResNet18 backbone (matches the GitHub checkpoint exactly)
# ============================================================================
def _require_torch():
    if not _HAS_TORCH:
        raise ImportError(
            "PyTorch is not installed in this environment. "
            "Install with: pip3 install --user torch torchvision  "
            "(on Jetson Nano use the JetPack-matched wheels from "
            "https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048)."
            "  Original error: %r" % (_IMPORT_ERR,))


def load_pretrained_resnet18(num_outputs=2, imagenet=False):
    """Build a ResNet18 with `fc -> Linear(512, num_outputs)`.

    `imagenet=True` downloads ImageNet weights (only useful when training
    from scratch and there is internet). For loading the GitHub checkpoint
    leave it False — the checkpoint already contains all backbone weights.
    """
    _require_torch()
    net = torchvision.models.resnet18(pretrained=bool(imagenet))
    net.fc = nn.Linear(512, int(num_outputs))
    return net


class CNNBackbone(nn.Module if _HAS_TORCH else object):
    """ResNet18 -> Linear(512, 2). 1-to-1 with `interactive_regression.ipynb`.

    Loading the GitHub checkpoint is plain `load_state_dict(...)`.
    """

    def __init__(self, num_outputs=2, imagenet=False):
        _require_torch()
        super(CNNBackbone, self).__init__()
        base = torchvision.models.resnet18(pretrained=bool(imagenet))
        base.fc = nn.Linear(512, int(num_outputs))
        self.net = base
        self.num_outputs = int(num_outputs)

    def forward(self, x):
        # x: (B, 3, 224, 224)
        return self.net(x)


# ============================================================================
#  CNN-LSTM head — ResNet18 features (512) -> LSTM -> (x, y)
# ============================================================================
class _ResNet18Features(nn.Module if _HAS_TORCH else object):
    """ResNet18 with the fc layer stripped; output is a (B, 512) feature."""

    def __init__(self, imagenet=False):
        _require_torch()
        super(_ResNet18Features, self).__init__()
        base = torchvision.models.resnet18(pretrained=bool(imagenet))
        self.stem = nn.Sequential(
            base.conv1, base.bn1, base.relu, base.maxpool,
            base.layer1, base.layer2, base.layer3, base.layer4,
            base.avgpool,
        )

    def forward(self, x):
        # x: (B, 3, 224, 224)  -> (B, 512, 1, 1) -> (B, 512)
        f = self.stem(x)
        return torch.flatten(f, 1)


class CNNLSTM(nn.Module if _HAS_TORCH else object):
    """ResNet18 feature extractor + LSTM + Linear regressor.

    Two ways to call:
      * Training:   ``y_hat = model(frames)`` where
                    ``frames.shape == (B, T, 3, 224, 224)``
                    The output is the prediction for the LAST frame of every
                    sequence: shape ``(B, num_outputs)``.
      * Inference:  ``y_hat, hidden = model.step(frame, hidden)`` where
                    ``frame.shape == (1, 3, 224, 224)``. ``hidden`` is a
                    tuple ``(h, c)`` or ``None`` at startup. Use this in the
                    ROS callback to get stateful per-frame predictions
                    without re-encoding the whole window.
    """

    def __init__(self, num_outputs=2, hidden_size=128, num_layers=1,
                 dropout=0.0, imagenet=False, freeze_backbone=False):
        _require_torch()
        super(CNNLSTM, self).__init__()
        self.feat = _ResNet18Features(imagenet=imagenet)
        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=int(hidden_size),
            num_layers=int(num_layers),
            batch_first=True,
            dropout=float(dropout) if int(num_layers) > 1 else 0.0,
        )
        self.head = nn.Linear(int(hidden_size), int(num_outputs))
        self.num_outputs = int(num_outputs)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        if freeze_backbone:
            for p in self.feat.parameters():
                p.requires_grad = False

    # ------- batched training (full sequence) ------------------------------
    def forward(self, frames):
        # frames: (B, T, 3, H, W)
        if frames.dim() == 4:
            # single frame -> treat as T=1
            frames = frames.unsqueeze(1)
        B, T, C, H, W = frames.shape
        feats = self.feat(frames.view(B * T, C, H, W))   # (B*T, 512)
        feats = feats.view(B, T, 512)
        out, _ = self.lstm(feats)                        # (B, T, hidden)
        return self.head(out[:, -1, :])                  # last-step pred

    # ------- single-step stateful inference --------------------------------
    def step(self, frame, hidden=None):
        # frame: (1, 3, H, W)
        f = self.feat(frame).unsqueeze(1)                # (1, 1, 512)
        out, hidden = self.lstm(f, hidden)
        y = self.head(out[:, -1, :])                     # (1, num_outputs)
        return y, hidden

    def init_hidden(self, batch_size=1, device=None):
        _require_torch()
        if device is None:
            device = next(self.parameters()).device
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size,
                         device=device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size,
                         device=device)
        return (h0, c0)

    # ------- partial transfer from ResNet18 fc checkpoint ------------------
    def load_resnet18_fc_checkpoint(self, ckpt_path, strict=False):
        """Warm-start the backbone from the GitHub checkpoint
        ``road_following_model.pth`` which is a state_dict of
        torchvision.models.resnet18 (with fc=Linear(512,2)). Only the
        ResNet18 feature layers are copied; the LSTM + head stay random.
        """
        _require_torch()
        sd_src = torch.load(ckpt_path, map_location='cpu')
        # collect feature-layer keys
        feat_state = {}
        for k, v in sd_src.items():
            if k.startswith('fc.'):
                continue  # skip the regression head; not compatible
            # the ResNet18 fields live at the top level: conv1.*, bn1.*, ...
            feat_state['stem.' + _resnet_topkey_to_seq(k)] = v
        # build a target state_dict and load
        own = self.feat.state_dict()
        loaded = 0
        for k, v in feat_state.items():
            if k in own and own[k].shape == v.shape:
                own[k] = v
                loaded += 1
        missing = self.feat.load_state_dict(own, strict=strict)
        return loaded, missing


def _resnet_topkey_to_seq(k):
    """Map a flat ResNet18 key (``conv1.weight``, ``layer1.0.conv1.weight``,
    ``avgpool``, ...) onto the indices of ``nn.Sequential`` we used in
    `_ResNet18Features.stem` -- which mirrors the original ResNet18 forward.
    """
    mapping = {
        'conv1': '0',
        'bn1':   '1',
        # idx 2 is ReLU (no params)
        'maxpool': '3',
        'layer1': '4',
        'layer2': '5',
        'layer3': '6',
        'layer4': '7',
        'avgpool': '8',
    }
    top, rest = k.split('.', 1) if '.' in k else (k, '')
    idx = mapping.get(top)
    if idx is None:
        return k  # leave alone, will not match -> skipped silently
    return idx + ('.' + rest if rest else '')


# ============================================================================
#  Factory
# ============================================================================
def build_model(model_type='cnn', num_outputs=2, hidden_size=128,
                num_layers=1, dropout=0.0, imagenet=False,
                freeze_backbone=False):
    """Single entry point used by both the training script and the inference
    node. Returns an `nn.Module` whose `.forward` accepts BGR-preprocessed
    tensors of shape (B, 3, 224, 224) — see ``utils.preprocess_bgr_to_tensor``.
    """
    _require_torch()
    mt = str(model_type).strip().lower()
    if mt in ('cnn', 'resnet18'):
        return CNNBackbone(num_outputs=num_outputs, imagenet=imagenet)
    if mt in ('cnn_lstm', 'cnnlstm', 'lstm', 'resnet18_lstm'):
        return CNNLSTM(num_outputs=num_outputs,
                       hidden_size=hidden_size,
                       num_layers=num_layers,
                       dropout=dropout,
                       imagenet=imagenet,
                       freeze_backbone=freeze_backbone)
    raise ValueError("unknown model_type=%r (expected 'cnn' or 'cnn_lstm')"
                     % (model_type,))


# ============================================================================
#  TensorRT helper (optional — used by export_tensorrt.py at deploy time)
# ============================================================================
def torch_to_tensorrt(model, sample_input, fp16=True):
    """Convert a PyTorch model to TensorRT via torch2trt (Jetson only).
    Returns the TRTModule. Caller is responsible for ``state_dict`` save.
    """
    _require_torch()
    try:
        from torch2trt import torch2trt
    except ImportError:
        raise ImportError(
            "torch2trt is required for TensorRT export. "
            "Install on Jetson with: "
            "git clone https://github.com/NVIDIA-AI-IOT/torch2trt && "
            "cd torch2trt && sudo python3 setup.py install --plugins")
    model.eval()
    return torch2trt(model, [sample_input], fp16_mode=bool(fp16))
