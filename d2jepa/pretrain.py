"""Local masked prediction of teacher state and within-window deviation."""
import copy

import torch
from torch import nn
from torch.nn import functional as F

from .model import channels


def sample_mask(batch, device):
    # Match the training protocol: five possible start times, 2 rows, 3 columns.
    shape = (batch, 1, 1, 1)
    t, y, x = [torch.randint(n, shape, device=device) for n in (5, 2, 3)]
    dt = torch.arange(8, device=device)[:, None, None] - t
    dy = torch.arange(3, device=device)[None, :, None] - y
    dx = torch.arange(4, device=device)[None, None, :] - x
    return (dt >= 0) & (dt < 3) & (dy >= 0) & (dy < 2) & (dx >= 0) & (dx < 2)


def normalize(z):
    return F.layer_norm(z.float().movedim(1, -1), (48,))


class Pretraining(nn.Module):
    def __init__(self, body):
        super().__init__()
        self.student = body
        self.teacher = copy.deepcopy(body).eval().requires_grad_(False)
        self.predictor = nn.Sequential(
            nn.Conv3d(48, 48, (3, 1, 1), padding=(1, 0, 0)), nn.SiLU(),
            nn.Conv3d(48, 96, (1, 3, 3), padding=(0, 1, 1)),
        )

    def forward(self, raw, mixed=False):
        mask = sample_mask(len(raw), raw.device)
        visible = channels(raw, absolute=True, hidden=mask)
        full = channels(raw, absolute=True)
        with torch.autocast(raw.device.type, dtype=torch.bfloat16, enabled=mixed):
            with torch.no_grad():
                target = self.teacher.eval()(full)
            state, change = self.predictor(self.student(visible)).chunk(2, 1)
        z = F.batch_norm(target.float(), None, None, training=True)
        error = (normalize(state) - normalize(z)).abs().mean(-1)
        deviation = z - z.mean(2, keepdim=True)
        delta = (normalize(change) - normalize(deviation)).abs().mean(-1)
        return ((error + 0.35 * delta) * mask).sum() / mask.sum()

    @torch.no_grad()
    def update_teacher(self):
        for slow, fast in zip(self.teacher.parameters(), self.student.parameters()):
            slow.lerp_(fast, 0.01)
        for slow, fast in zip(self.teacher.buffers(), self.student.buffers()):
            slow.copy_(fast)
