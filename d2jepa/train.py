"""Fit a pair per seed and fold; write held-out predictions in manifest row order."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import SEEDS, TASKS
from .data import WindowData
from .model import Context, Direct, D2JEPA, summary
from .pretrain import Pretraining


def masked_bce(logits, labels):
    known = labels >= 0
    cells = F.binary_cross_entropy_with_logits(logits, labels.clamp_min(0), reduction='none')
    return cells.masked_fill(~known, 0).sum() / known.sum().clamp_min(1)


def batches(rows, size, rng=None):
    order = rng.permutation(rows) if rng is not None else rows
    for i in range(0, len(order), size):
        yield order[i:i + size]


def pretrain(body, data, rows, args, seed):
    stage = Pretraining(body).to(args.device)
    opt = torch.optim.Adam([*body.parameters(), *stage.predictor.parameters()], lr=8e-4)
    rng = np.random.default_rng(seed)
    for epoch in range(args.pre_epochs):
        losses = []
        for idx in batches(rows, args.batch_size, rng):
            raw = torch.as_tensor(data.fields[idx], device=args.device)
            opt.zero_grad(set_to_none=True)
            loss = stage(raw, args.mixed)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(body.parameters(), 2., error_if_nonfinite=True)
            opt.step()
            stage.update_teacher()
            losses.append(loss.detach())
        print('pretrain', epoch + 1, torch.stack(losses).mean().item(), flush=True)


def supervise(net, data, rows, args, seed):
    opt = torch.optim.Adam(net.parameters(), lr=.002)
    rng = np.random.default_rng(seed)
    net.train()
    for epoch in range(args.epochs):
        if epoch == 8:
            opt.param_groups[0]['lr'] = .0005
        losses = []
        for idx in batches(rows, args.batch_size, rng):
            labels = torch.as_tensor(data.y[idx], device=args.device)
            if isinstance(net, Context):
                windows, valid = data.batch(idx, args.device)
                inputs = (windows[:, -1], summary(windows).flatten(1, 2), valid.repeat_interleave(8, 1))
            else:
                inputs = (torch.as_tensor(data.fields[idx], device=args.device),)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(args.device.type, dtype=torch.bfloat16, enabled=args.mixed):
                logits = net(*inputs)
            loss = masked_bce(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        print(type(net).__name__, epoch + 1, torch.stack(losses).mean().item(), flush=True)


def fit(data, args, fold, seed):
    directory = args.output / f'seed_{seed}'
    directory.mkdir(exist_ok=True, parents=True)
    target = directory / f'fold_{fold}.pt'
    scores = target.with_suffix('.npz')
    if target.exists() or scores.exists():
        raise FileExistsError(f'Use a new output directory; existing run: {target.stem}, seed {seed}')
    pre, train, test = data.split(fold)
    init = seed + fold
    torch.manual_seed(init)
    context = Context().to(args.device)
    pretrain(context.body, data, pre, args, init)
    supervise(context, data, train, args, init)
    torch.manual_seed(init)
    direct = Direct().to(args.device)
    supervise(direct, data, train, args, init)
    net = D2JEPA()
    net.jepa, net.local = context.eval(), direct.eval()
    net.eval()
    outputs = []
    with torch.inference_mode():
        for idx in batches(test, args.batch_size):
            outputs.append(net(*data.batch(idx, args.device)).cpu().numpy())
    probabilities = np.concatenate(outputs)
    if not np.isfinite(probabilities).all():
        raise FloatingPointError('Non-finite held-out score')
    torch.save(dict(model=net.cpu().state_dict(), seed=seed, fold=fold, tasks=TASKS,
                    pre_epochs=args.pre_epochs, epochs=args.epochs, batch_size=args.batch_size,
                    mixed=args.mixed), target)
    np.savez(scores, rows=test, probabilities=probabilities, labels=data.y[test],
             seed=seed, fold=fold, tasks=TASKS)
    print(f'Saved {target} and {scores} ({len(test)} original windows)', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--folds', type=int, choices=range(5), nargs='+', default=range(5))
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--pre-epochs', type=int, default=3)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--fp32', action='store_true', help='Disable CUDA BF16 autocast')
    args = parser.parse_args()
    if min(args.pre_epochs, args.epochs, args.batch_size) < 1:
        parser.error('Epoch counts and batch size must be positive')
    args.device = torch.device(args.device)
    if args.device.type == 'cpu':
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    args.mixed = args.device.type == 'cuda' and not args.fp32 and torch.cuda.is_bf16_supported()
    data = WindowData(args.data)
    for seed in args.seeds:
        for fold in args.folds:
            print('seed', seed, 'fold', fold, 'device', args.device, 'bf16', args.mixed, flush=True)
            fit(data, args, fold, seed)


if __name__ == '__main__':
    main()
