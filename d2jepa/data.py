"""Window features, date-grouped splits and causal same-discharge history."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import CALIBRATION, TASKS


SHAPE = (8, 3, 9, 16)
START = 'source_frame_start'
STOP = 'source_frame_stop_exclusive'


def window_features(frames):
    """Encode one aligned 50 ms luminance clip. Do not use frames outside it."""
    if frames.dtype != np.uint8 or frames.shape[1:] != (288, 512) or len(frames) < 8:
        raise ValueError('Expected at least 8 uint8 luminance frames of size 288 x 512')
    grid = frames.reshape(len(frames), 9, 32, 16, 32).mean((2, 4))
    grid = np.floor(grid + 0.5).astype(np.int16)
    cuts = np.arange(9) * len(frames) // 8
    delta = np.diff(grid, axis=0, prepend=grid[:1])
    level = np.add.reduceat(grid.astype(float), cuts[:-1], axis=0) / np.diff(cuts)[:, None, None]
    rise = np.maximum.reduceat(delta, cuts[:-1], axis=0).clip(0)
    fall = (-np.minimum.reduceat(delta, cuts[:-1], axis=0)).clip(0)
    return np.stack([np.rint(level), rise, fall], axis=1).astype(np.uint8)


def check_manifest(d):
    required = ['shot', 'date', 'fold', 'augmented', START, STOP, *TASKS]
    if d.empty or not set(required).issubset(d) or d[required].isna().any().any():
        raise ValueError(f'Expected nonempty manifest with no nulls in {required}')
    if not d.fold.isin(range(5)).all() or not d.augmented.isin([0, 1]).all():
        raise ValueError('Expected folds 0..4 and boolean or binary augmented values')
    if not d[list(TASKS)].isin([-1, 0, 1]).all().all():
        raise ValueError('Use -1, 0, 1 for unknown, negative, positive')
    if d.groupby('date').fold.nunique().max() != 1 or d.groupby('shot').date.nunique().max() != 1:
        raise ValueError('A shot must belong to one day and a day to one fold')
    if not all(pd.api.types.is_integer_dtype(d[c]) for c in [START, STOP]):
        raise ValueError('Frame indices must be integers')
    if (d[START] < 0).any() or (d[STOP] - d[START] < 8).any() or d.duplicated(['shot', START, STOP]).any():
        raise ValueError('Invalid or duplicate frame intervals')


def history_indices(d):
    """Four previous original windows and current row. -1 means left padding."""
    links = np.full((len(d), 5), -1, dtype=np.int64)
    links[:, -1] = np.arange(len(d))
    for _, group in d.reset_index(drop=True).groupby('shot', sort=False):
        orig = group.loc[~group.augmented.astype(bool)].sort_values(START)
        if orig.empty:
            continue
        ends = orig[STOP].to_numpy()
        if (orig[START].to_numpy()[1:] < ends[:-1]).any():
            raise ValueError('Original windows within a shot must not overlap')
        n = np.searchsorted(ends, group[START].values, side='right')
        k = n[:, None] - np.arange(4, 0, -1)
        links[group.index, :4] = np.where(k < 0, -1, orig.index.to_numpy()[k.clip(min=0)])
    return links


class WindowData:
    def __init__(self, directory):
        path = Path(directory)
        self.frame = pd.read_parquet(path / 'manifest.parquet').reset_index(drop=True)
        check_manifest(self.frame)
        self.fields = np.load(path / 'fields.npy', mmap_mode='r', allow_pickle=False)
        if self.fields.shape != (len(self.frame), *SHAPE) or self.fields.dtype != np.uint8:
            raise ValueError('fields.npy must be uint8 [N,8,3,9,16] in manifest row order')
        self.links = history_indices(self.frame)
        self.y = self.frame[list(TASKS)].to_numpy(dtype=np.float32)

    def split(self, fold):
        days = self.frame.fold.to_numpy()
        original = ~self.frame.augmented.to_numpy(dtype=bool)
        train = (days != fold) & (days != CALIBRATION[fold])
        indices = (train & original, train, (days == fold) & original)
        pre, fit, test = map(np.flatnonzero, indices)
        if not len(pre) or not len(test) or not np.any(days == CALIBRATION[fold]):
            raise ValueError('Each split needs training, reserved and held-out days')
        return pre, fit, test

    def batch(self, rows, device='cpu'):
        idx = self.links[rows]
        valid = idx >= 0
        windows = self.fields[idx.clip(min=0)]
        windows[~valid] = 0
        return torch.as_tensor(windows, device=device), torch.as_tensor(valid, device=device)


def synthetic(path, seed=7):
    """A tiny, artificial fixture for exercising the pipeline, not for scoring science."""
    path = Path(path)
    path.mkdir(exist_ok=True, parents=True)
    if any((path / name).exists() for name in ('manifest.parquet', 'fields.npy', 'example.npz')):
        raise FileExistsError('Use an empty demo directory')
    rng = np.random.default_rng(seed)
    rows, xs = [], []
    for fold in range(5):
        for i in range(9):
            start = 25 * i if i < 8 else 80
            y = [int(i in (1, 5)), int(i in (3, 5, 8)), int(i == 6)]
            if i == 0:
                y[0] = -1
            x = rng.integers(0, 16, SHAPE, dtype=np.uint8)
            if y[0] == 1:
                x[:, 0, 2:4] += 60
            if y[1] == 1:
                x[4, 1, :3, 10:] += 65
            if y[2] == 1:
                x[2, 1] += 90
            rows.append([fold, f'2000-01-0{fold+1}', fold, i == 8, start, start + 25, *y])
            xs.append(x)
    keys = ['shot', 'date', 'fold', 'augmented', START, STOP, *TASKS]
    pd.DataFrame(rows, columns=keys).to_parquet(path / 'manifest.parquet', index=False)
    np.save(path / 'fields.npy', np.stack(xs))
    data = WindowData(path)
    windows, valid = data.batch(data.split(0)[2])
    np.savez(path / 'example.npz', windows=windows.numpy(), valid=valid.numpy())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Create a synthetic demo dataset')
    parser.add_argument('directory', type=Path)
    synthetic(parser.parse_args().directory)
