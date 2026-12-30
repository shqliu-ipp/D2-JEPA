"""Pool exactly one held-out prediction per original window and seed."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from . import SEEDS, TASKS
from .data import WindowData


def score(labels, scores):
    rows = []
    for k, task in enumerate(TASKS):
        known = labels[:, k] >= 0
        y, p = labels[known, k].astype(bool), scores[known, k]
        if not y.any():
            raise ValueError(f'No labelled positives for {task} in this evaluation')
        pred = p >= .5
        tp = int((y & pred).sum())
        fp = int((~y & pred).sum())
        fn = int((y & ~pred).sum())
        rows.append(dict(task=task, n=len(y), pos=int(y.sum()), tp=tp, fp=fp, fn=fn,
                         precision=tp / max(1, tp + fp), recall=tp / (tp + fn),
                         f1=2 * tp / (2 * tp + fp + fn), ap=average_precision_score(y, p)))
    frame = pd.DataFrame(rows).set_index('task')
    frame.loc['MACRO', ['f1', 'ap']] = frame[['f1', 'ap']].mean().to_numpy()
    return frame


def evaluate(data, output, seeds):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Use one or more distinct seeds')
    original = ~data.frame.augmented.to_numpy(dtype=bool)
    y = data.y[original]
    total = np.zeros_like(y, dtype=np.float64)
    results = {}
    for seed in seeds:
        scores = np.full(data.y.shape, np.nan)
        for fold in range(5):
            path = output / f'seed_{seed}' / f'fold_{fold}.npz'
            expected = np.flatnonzero(original & (data.frame.fold.to_numpy() == fold))
            with np.load(path, allow_pickle=False) as pred:
                if (int(pred['seed']) != seed or int(pred['fold']) != fold
                        or tuple(pred['tasks']) != TASKS or not np.array_equal(pred['rows'], expected)
                        or not np.array_equal(pred['labels'], data.y[expected])
                        or pred['probabilities'].shape != (len(expected), 3)):
                    raise ValueError(f'Prediction / manifest mismatch: {path}')
                scores[expected] = pred['probabilities']
        p = scores[original]
        if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
            raise ValueError('Invalid or missing probability')
        total += p
        results[str(seed)] = score(y, p)
    single = pd.concat(results, names=['seed', 'task'])
    summary = single.groupby(level='task', sort=False)[['precision', 'recall', 'f1', 'ap']].agg(['mean', 'std'])
    summary.columns = ['_'.join(names) for names in summary.columns]
    summary.to_csv(output / 'seed_summary.csv')
    if len(seeds) > 1:
        results['ensemble'] = score(y, total / len(seeds))
    report = pd.concat(results, names=['seed', 'task'])
    report.to_csv(output / 'metrics.csv')
    return report, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    args = parser.parse_args()
    report, summary = evaluate(WindowData(args.data), args.output, args.seeds)
    print(report[['f1', 'ap']].round(5))
    print(summary.loc['MACRO', ['f1_mean', 'f1_std', 'ap_mean', 'ap_std']])


if __name__ == '__main__':
    main()
