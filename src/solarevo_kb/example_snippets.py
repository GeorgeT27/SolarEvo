"""Three original, local teaching examples; the released snippets are exact source copies."""


def issued_profile_features(hint):
    import torch
    if hint.ndim != 2 or not hint.size(-1):
        raise ValueError("expected nonempty [batch, horizon]")
    level = hint.mean(-1, keepdim=True)
    spread = hint.std(-1, keepdim=True, unbiased=False)
    return torch.stack((hint, level.expand_as(hint), spread.expand_as(hint)), -1)


def patchify_history(history, length=12):
    if history.ndim != 3 or not history.size(-1):
        raise ValueError("expected nonempty [batch, channels, time]")
    if not isinstance(length, int) or length < 1 or history.size(-1) % length:
        raise ValueError("length must divide the history window")
    return history.unfold(-1, length, length)


def split_history(history, window=5):
    import torch.nn.functional as F
    if history.ndim != 2 or not history.size(1):
        raise ValueError("expected nonempty [batch, time]")
    if not isinstance(window, int) or window < 1 or window % 2 == 0:
        raise ValueError("window must be a positive odd integer")
    x = history.unsqueeze(1)
    n = window // 2
    trend = F.avg_pool1d(F.pad(x, (n, n), mode="replicate"), window, stride=1).squeeze(1)
    return trend, history - trend
