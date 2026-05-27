# -*- coding: utf-8 -*-
"""
dataset.py — dataset compatible with the JetRacer / jetcam ``XYDataset`` used
by `interactive_regression.ipynb`.

The JetCam XYDataset stores samples as:

    <root>/<category>/<xpx>_<ypx>_<uuid>.jpg

where (xpx, ypx) are pixel coordinates within the original camera frame
(the notebook used 224x224, so xpx, ypx ∈ [0, 223]). For training, the
notebook normalises them to [-1, 1] in image space:

    x_norm = 2.0 * (xpx + 0.5) / width  - 1.0
    y_norm = 2.0 * (ypx + 0.5) / height - 1.0

We replicate that here so that the released JetRacer datasets can be used
verbatim. If `random_hflip=True` (also matching the notebook), we mirror
the image AND negate `x_norm` for proper supervision.

There is also a sequence wrapper (``SequenceXYDataset``) for CNN-LSTM
training, which slides a window of length T over chronologically ordered
samples within a single recording folder. Because the JetRacer/jetcam
labelling tool does not record timestamps, we order by filename — when the
user collects data with ``data_collect_node.py`` we name files with the
ROS timestamp prefix to preserve chronology.

Both datasets are import-safe when PyTorch is not installed; the torch
APIs raise ImportError only when used (so the rest of the package keeps
working on machines without torch).
"""
from __future__ import absolute_import, division, print_function

import os
import re
import glob

import cv2
import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
    _HAS_TORCH = True
except Exception:
    torch = None
    Dataset = object
    _HAS_TORCH = False


_FNAME_RE = re.compile(
    r'^(?P<x>-?\d+)_(?P<y>-?\d+)_(?P<rest>.+)\.jpg$', re.IGNORECASE)


# also accept files where we prepend a "ts_" prefix (data_collect_node.py)
_FNAME_RE_TS = re.compile(
    r'^(?P<ts>\d+(?:\.\d+)?)_(?P<x>-?\d+)_(?P<y>-?\d+)_(?P<rest>.+)\.jpg$',
    re.IGNORECASE)


def _parse_xy(fname):
    """Return (x_px, y_px, timestamp_or_None) parsed from a filename in the
    JetCam XYDataset layout (with or without a leading timestamp prefix)."""
    base = os.path.basename(fname)
    m = _FNAME_RE_TS.match(base)
    if m:
        return int(m.group('x')), int(m.group('y')), float(m.group('ts'))
    m = _FNAME_RE.match(base)
    if m:
        return int(m.group('x')), int(m.group('y')), None
    return None


def list_xy_jpgs(root, categories=None, recursive=True):
    """Return [(path, x_px, y_px, ts_or_None, category), ...] for every
    XYDataset-style jpg under ``root``. If ``categories`` is given only
    those subfolders are scanned (matching the notebook's CATEGORIES list).
    """
    if not os.path.isdir(root):
        return []
    pattern = os.path.join(root, '**', '*.jpg') if recursive \
        else os.path.join(root, '*.jpg')
    items = []
    for path in sorted(glob.glob(pattern, recursive=recursive)):
        parsed = _parse_xy(path)
        if parsed is None:
            continue
        x_px, y_px, ts = parsed
        rel = os.path.relpath(os.path.dirname(path), root)
        cat = rel.split(os.sep)[-1] if rel != '.' else ''
        if categories is not None and cat not in categories:
            continue
        items.append((path, x_px, y_px, ts, cat))
    return items


# ============================================================================
#  Single-frame XY dataset (drop-in for `interactive_regression.ipynb`)
# ============================================================================
class XYDatasetCompat(Dataset):
    """
    Parameters
    ----------
    root : str
        Directory containing categories, each with ``<x>_<y>_<uuid>.jpg``.
    categories : list[str]
        Same list as the JetCam notebook. We only emit samples whose
        category matches.
    img_size : tuple
        (H, W) the network expects. Coordinates are renormalised w.r.t. the
        original image size, NOT the resized one, exactly like the notebook.
    random_hflip : bool
        If True, horizontally flip image AND negate ``x_norm`` 50% of the time.
    color_jitter : float
        If >0, apply OpenCV-based brightness/contrast jitter (we avoid
        torchvision.transforms to keep the dataset standalone).
    """

    def __init__(self, root, categories=('apex',), img_size=(224, 224),
                 random_hflip=True, color_jitter=0.2, original_size=(224, 224)):
        if not _HAS_TORCH:
            raise ImportError("XYDatasetCompat requires PyTorch.")
        self.root = root
        self.categories = list(categories)
        self.img_size = tuple(img_size)
        self.random_hflip = bool(random_hflip)
        self.color_jitter = float(color_jitter)
        self.original_w = int(original_size[1])
        self.original_h = int(original_size[0])
        self.items = list_xy_jpgs(root, categories=self.categories)
        if not self.items:
            print("[XYDatasetCompat] WARN: no samples found under %r" % root)

    def __len__(self):
        return len(self.items)

    def _augment(self, bgr, x_norm, y_norm):
        if self.random_hflip and np.random.rand() < 0.5:
            bgr = bgr[:, ::-1, :].copy()
            x_norm = -x_norm
        if self.color_jitter > 0:
            j = self.color_jitter
            alpha = 1.0 + np.random.uniform(-j, j)        # contrast
            beta  = 255.0 * np.random.uniform(-j, j)      # brightness
            bgr = cv2.convertScaleAbs(bgr, alpha=float(alpha),
                                      beta=float(beta))
        return bgr, x_norm, y_norm

    def _load(self, path):
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise IOError("XYDatasetCompat: cannot read %r" % path)
        return bgr

    def __getitem__(self, idx):
        path, x_px, y_px, _ts, cat = self.items[idx]
        bgr = self._load(path)
        h, w = bgr.shape[:2]
        # match the notebook: normalise w.r.t. the captured size,
        # not the resized model input.
        x_norm = 2.0 * (float(x_px) + 0.5) / float(w) - 1.0
        y_norm = 2.0 * (float(y_px) + 0.5) / float(h) - 1.0
        bgr, x_norm, y_norm = self._augment(bgr, x_norm, y_norm)
        # resize to model input (224x224) and apply ImageNet normalisation
        bgr = cv2.resize(bgr, (self.img_size[1], self.img_size[0]),
                         interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - np.array([0.485, 0.456, 0.406], dtype=np.float32)) \
            / np.array([0.229, 0.224, 0.225], dtype=np.float32)
        chw = np.ascontiguousarray(rgb.transpose(2, 0, 1))
        cat_idx = self.categories.index(cat) if cat in self.categories else 0
        xy = np.array([x_norm, y_norm], dtype=np.float32)
        return (torch.from_numpy(chw),
                torch.tensor(int(cat_idx), dtype=torch.int64),
                torch.from_numpy(xy))


# ============================================================================
#  Sequence dataset for CNN-LSTM training
# ============================================================================
class SequenceXYDataset(Dataset):
    """
    Wraps :class:`XYDatasetCompat` to produce sequences of T consecutive
    frames sharing the same recording session. We approximate "session" by
    the timestamp prefix in the filename — if there is no timestamp prefix
    we fall back to filename-sorted neighbours, which is OK for offline
    training but does not guarantee temporal continuity. For best results,
    collect data with ``data_collect_node.py`` which prepends the ROS
    timestamp.

    The target is the LAST frame's (x_norm, y_norm). The network is trained
    to predict the steering for the most recent observation given a short
    history — this matches how ``cnnlstm_inference_node.py`` runs at deploy
    time (stateful single-step inference).
    """

    def __init__(self, root, categories=('apex',), seq_len=5,
                 img_size=(224, 224), random_hflip=True, color_jitter=0.2,
                 original_size=(224, 224), max_gap_s=0.5):
        if not _HAS_TORCH:
            raise ImportError("SequenceXYDataset requires PyTorch.")
        self._inner = XYDatasetCompat(root, categories=categories,
                                      img_size=img_size,
                                      random_hflip=random_hflip,
                                      color_jitter=color_jitter,
                                      original_size=original_size)
        self.seq_len = int(seq_len)
        self.max_gap_s = float(max_gap_s)
        # build sequence anchors (indices into self._inner.items)
        # each anchor i is valid if items[i-T+1..i] share a category and
        # consecutive timestamps differ by <= max_gap_s
        self._anchors = []
        items = self._inner.items
        for i in range(self.seq_len - 1, len(items)):
            valid = True
            base_cat = items[i][4]
            last_ts = items[i][3]
            for j in range(1, self.seq_len):
                cur = items[i - j]
                if cur[4] != base_cat:
                    valid = False
                    break
                if last_ts is not None and cur[3] is not None:
                    if abs(last_ts - cur[3]) > self.max_gap_s * j * 2:
                        valid = False
                        break
            if valid:
                self._anchors.append(i)
        if not self._anchors:
            print("[SequenceXYDataset] WARN: no valid sequences of length %d "
                  "under %r" % (self.seq_len, root))

    def __len__(self):
        return len(self._anchors)

    def __getitem__(self, k):
        i = self._anchors[k]
        # gather T frames ending at i
        frames = []
        cat_idx = None
        xy_last = None
        for j in range(self.seq_len - 1, -1, -1):
            chw, cat_t, xy = self._inner.__getitem__(i - j)
            frames.append(chw.unsqueeze(0))    # (1, 3, H, W)
            if cat_idx is None:
                cat_idx = cat_t
            xy_last = xy                        # last iteration -> i
        # stack to (T, 3, H, W)
        seq = torch.cat(frames, dim=0)
        return seq, cat_idx, xy_last
