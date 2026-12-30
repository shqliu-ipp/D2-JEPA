"""Predict on one or more windows or export a same-fold ensemble to TorchScript."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import TASKS
from .model import D2JEPA, validate_input


class Ensemble(nn.Module):
    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, windows, valid):
        scores = torch.stack([m(windows, valid) for m in self.models])
        return scores.double().mean(0)


def load_models(paths, device='cpu'):
    seeds, models, folds = set(), [], set()
    for path in paths:
        state = torch.load(path, map_location='cpu', weights_only=True)
        if tuple(state['tasks']) != TASKS or state['seed'] in seeds:
            raise ValueError('Expected the standard task order and distinct seeds')
        folds.add(state['fold'])
        seeds.add(state['seed'])
        net = D2JEPA()
        net.load_state_dict(state['model'])
        models.append(net)
    if len(folds) != 1:
        raise ValueError('Provide checkpoints from exactly one fold')
    return Ensemble(models).to(device).eval()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='NPZ with windows and valid')
    parser.add_argument('weights', type=Path, nargs='+')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--export', type=Path, help='Optional TorchScript destination')
    parser.add_argument('--output', type=Path, help='Optional NPZ for all probabilities and decisions')
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as sample:
        x = torch.as_tensor(sample['windows'], device=args.device)
        valid = torch.as_tensor(sample['valid'], device=args.device)
    validate_input(x, valid)
    model = load_models(args.weights, args.device)
    p = model(x, valid).cpu().numpy()
    if args.export:
        compiled = torch.jit.trace(model, (x[:1], valid[:1]))
        torch.testing.assert_close(compiled(x, valid).cpu(), torch.from_numpy(p))
        # Python's file API also supports non-ASCII Windows directories.
        with args.export.open('wb') as stream:
            torch.jit.save(compiled, stream)
    if args.output:
        np.savez(args.output, probabilities=p, decisions=p >= .5, tasks=TASKS)
    print(' '.join(TASKS))
    for row in p[:10]:
        print(' '.join(f'{score:.5f}' for score in row))


if __name__ == '__main__':
    main()
