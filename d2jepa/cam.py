"""CAMs for a single model pair, aligned to the first convolution's receptive centers."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import TASKS
from .model import validate_input
from .predict import load_models

METHODS = ('Grad-CAM', 'Grad-CAM++', 'LayerCAM', 'EigenCAM')


def attribution(model, windows, valid, task, segments=None):
    """Return four maps on the 9 x 16 input lattice for one clip, without display normalization."""
    validate_input(windows, valid)
    if len(windows) != 1:
        raise ValueError('Explain one window at a time')
    target = TASKS.index(task)
    ids = list(range(8)) if segments is None else sorted(set(segments))
    if not ids or min(ids) < 0 or max(ids) > 7:
        raise ValueError('Expected one or more zero-based segment indices in 0..7')
    branch = model.local if task == 'ELM' else model.jepa
    captured = []
    hook = branch.body[0].register_forward_hook(lambda m, inputs, output: captured.append(output))
    try:
        model.eval()
        with torch.enable_grad():
            a, b = model.branch_logits(windows, valid)
            logit = (b if task == 'ELM' else a)[0, target]
            features = captured[0]
            grad = torch.autograd.grad(logit, features)[0]
    finally:
        hook.remove()
    x, grad = features.detach()[0].float(), grad[0].float()
    axes = (1, 2, 3)
    gc = (x * grad.mean(axes, keepdim=True)).sum(0).relu()
    positive = grad.relu()
    denominator = 2 * grad.square() + x.sum(axes, keepdim=True) * grad.pow(3)
    weights = (grad.square() / (denominator + 1e-6) * positive).sum(axes, keepdim=True)
    plus = (weights * x).sum(0).relu()
    layer = (positive * x).sum(0).relu()
    flat = x.flatten(1).T
    flat = flat - flat.mean(0, keepdim=True)
    principal = flat @ torch.linalg.svd(flat, full_matrices=False).Vh[0]
    if principal[principal.abs().argmax()] < 0:
        principal = -principal
    eigen = principal.relu().reshape(x.shape[1:])
    # Preserve T as the second dimension. No interpolation across event times.
    maps = torch.stack([gc, plus, layer, eigen])
    grid = F.interpolate(maps, size=(9, 15), mode='bilinear', align_corners=True)
    grid = F.pad(grid, (0, 1, 0, 0), mode='replicate')
    return grid[:, ids].mean(dim=1).cpu().numpy()


def coverage20(cam, optical_change):
    """Fraction of nonnegative optical change in the hottest fifth, splitting cutoff ties."""
    cam, ref = np.asarray(cam), np.asarray(optical_change)
    if (cam.shape != ref.shape or not cam.size or not np.isfinite(cam).all()
            or not np.isfinite(ref).all() or ref.min() < 0 or ref.sum() <= 0):
        raise ValueError('Need finite matching maps with positive total optical change')
    k = 0.2 * cam.size
    cutoff = np.sort(cam.ravel())[-int(np.ceil(k))]
    mask = (cam > cutoff).astype(float)
    mask += (cam == cutoff) * ((k - mask.sum()) / (cam == cutoff).sum())
    return float((mask * ref).sum() / ref.sum())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='Use the first clip from this NPZ')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('task', choices=TASKS)
    parser.add_argument('output', type=Path)
    parser.add_argument('--segments', type=int, nargs='+')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    net = load_models([args.checkpoint], args.device).models[0]
    with np.load(args.input, allow_pickle=False) as f:
        x = torch.as_tensor(f['windows'][:1], device=args.device)
        valid = torch.as_tensor(f['valid'][:1], device=args.device)
        maps = attribution(net, x, valid, args.task, args.segments)
    np.savez(args.output, maps=maps, methods=METHODS, task=args.task, device=args.device,
             segments=sorted(set(args.segments)) if args.segments else list(range(8)))
