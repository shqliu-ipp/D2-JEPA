"""Build a feature cache from aligned per-discharge luminance arrays and a manifest."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data import SHAPE, START, STOP, check_manifest, window_features


def prepare(manifest, frames, output):
    d = pd.read_parquet(manifest).reset_index(drop=True)
    check_manifest(d)
    output.mkdir(parents=True, exist_ok=True)
    target = output / 'fields.npy'
    dest = output / 'manifest.parquet'
    tmp = output / 'fields.pending.npy'
    if target.exists() or dest.exists() or tmp.exists():
        raise FileExistsError('Use a new output directory for feature extraction')
    cache = np.lib.format.open_memmap(tmp, mode='w+', dtype='uint8', shape=(len(d), *SHAPE))
    for shot, rows in d.groupby('shot', sort=False):
        if not str(shot).isdigit():
            raise ValueError('Expected numeric discharge identifiers')
        x = np.load(frames / f'{shot}.npy', mmap_mode='r', allow_pickle=False)
        if rows[STOP].max() > len(x):
            raise ValueError(f'Frame interval exceeds the recording for shot {shot}')
        for i, start, stop in rows[[START, STOP]].itertuples(name=None):
            cache[i] = window_features(x[start:stop])
    cache.flush()
    del cache
    d.to_parquet(dest, index=False)
    tmp.replace(target)
    print(f'Prepared {len(d)} windows in {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('frames', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    prepare(args.manifest, args.frames, args.output)
