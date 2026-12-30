"""Residual encoders, local statistics and fixed logit routing."""
import torch
from torch import nn
from torch.nn import functional as F


def channels(raw, absolute=False, hidden=None):
    """[B,8,3,9,16] -> [B,C,8,9,16]. Only visible cells set the baseline."""
    x = raw.float()
    level, change = x[:, :, :1], x[:, :, 1:]
    if hidden is None:
        reference = level.mean(1, keepdim=True)
    else:
        cells = hidden.repeat_interleave(3, 2).repeat_interleave(4, 3).unsqueeze(2)
        level = level.masked_fill(cells, 0)
        reference = level.sum(1, keepdim=True) / (~cells).sum(1, keepdim=True).clamp_min(1)
        # The next segment may include a difference from a hidden frame.
        invalid = cells.clone()
        invalid[:, 1:] |= cells[:, :-1]
        change = change.masked_fill(invalid, 0)
    parts = [level, change / (1 + reference)]
    if absolute:
        parts.append(change)
    return torch.log1p(torch.cat(parts, dim=2)).transpose(1, 2)


def summary(raw):
    """Six features per segment, computed before the logarithmic transform."""
    x = raw.float()
    return torch.log1p(torch.cat([x.mean((-2, -1)), x.amax((-2, -1))], dim=-1))


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv3d(48, 40, 3, padding=1, bias=False), nn.BatchNorm3d(40), nn.SiLU(),
            nn.Conv3d(40, 48, 3, padding=1, bias=False), nn.BatchNorm3d(48),
        )

    def forward(self, x):
        return F.silu(x + self.layers(x))


def backbone():
    return nn.Sequential(
        nn.Conv3d(3, 24, 3, (1, 2, 2), 1), nn.BatchNorm3d(24), nn.SiLU(),
        nn.Conv3d(24, 48, 3, (1, 2, 2), 1), nn.BatchNorm3d(48), nn.SiLU(),
        Residual(),
    )


def pool(features):
    z = features.flatten(2)
    return torch.cat([z.mean(2), z.amax(2)], dim=1)


class History(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Conv1d(6, 16, 3, padding=1)
        self.second = nn.Conv1d(16, 16, 3, padding=2, dilation=2)

    def forward(self, series, valid):
        keep = valid[:, None, :]
        h = F.silu(self.first(series.transpose(1, 2) * keep)) * keep
        h = F.silu(self.second(h)).float()
        avg = (h * keep).sum(2) / keep.sum(2).clamp_min(1)
        peak = h.masked_fill(~keep, -torch.inf).amax(2)
        return torch.cat([avg, peak], dim=1)


class Direct(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = backbone()
        self.head = nn.Linear(96, 3)

    def forward(self, raw):
        return self.head(pool(self.body(channels(raw)))).float()


class Context(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = backbone()
        first, old_head = self.body[0], nn.Linear(96, 3)
        self.body[0] = nn.Conv3d(5, 24, 3, (1, 2, 2), 1)
        self.context = History()
        self.head = nn.Linear(128, 3)
        # Start the extra absolute channels and the history contribution at zero.
        with torch.no_grad():
            self.body[0].weight.zero_()
            self.body[0].weight[:, :3].copy_(first.weight)
            self.body[0].bias.copy_(first.bias)
            self.head.weight.zero_()
            self.head.weight[:, :96].copy_(old_head.weight)
            self.head.bias.copy_(old_head.bias)

    def forward(self, raw, series, valid):
        visual = pool(self.body(channels(raw, absolute=True)))
        history = self.context(series, valid)
        return self.head(torch.cat([visual, history], dim=1)).float()


def validate_input(windows, valid):
    if windows.dtype != torch.uint8 or windows.ndim != 6 or windows.shape[1:] != (5, 8, 3, 9, 16):
        raise ValueError('Expected uint8 [B,5,8,3,9,16]')
    if valid.shape != windows.shape[:2] or valid.dtype != torch.bool or not len(valid):
        raise ValueError('Expected bool [B,5] for a nonempty batch')
    if not valid[:, -1].all() or (valid[:, :-1] & ~valid[:, 1:]).any():
        raise ValueError('Only left padding is allowed; the current window must be valid')


class D2JEPA(nn.Module):
    """forward returns probabilities in MARFE, ELM, FLASH order."""
    def __init__(self):
        super().__init__()
        self.jepa = Context()
        self.local = Direct()

    def branch_logits(self, windows, valid):
        current = windows[:, -1]
        series = summary(windows).flatten(1, 2)
        a = self.jepa(current, series, valid.repeat_interleave(8, dim=1))
        return a, self.local(current)

    def forward(self, windows, valid):
        if not torch.jit.is_tracing():
            validate_input(windows, valid)
        a, b = self.branch_logits(windows, valid)
        return torch.stack([a[:, 0], b[:, 1], a[:, 2]], dim=1).sigmoid()
