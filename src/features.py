import numpy as np
from scipy.signal import welch

FS = 500
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}


def band_power_features(X, fs=FS, bands=BANDS):
    """Log10 mean band power per channel -> (windows, n_bands * n_channels)."""
    freqs, psd = welch(X, fs=fs, nperseg=2 * fs, axis=-1)
    feats = []
    for lo, hi in bands.values():
        idx = (freqs >= lo) & (freqs < hi)
        feats.append(np.log10(psd[:, :, idx].mean(axis=-1)))
    return np.concatenate(feats, axis=1)


def feature_names(ch_names, bands=BANDS):
    return [f"{b}_{ch}" for b in bands for ch in ch_names]


def global_band_features(F, ch_names, bands=BANDS):
    """Average each band over all channels -> (windows, n_bands)."""
    names = feature_names(ch_names, bands)
    return np.column_stack([
        F[:, [i for i, f in enumerate(names) if f.startswith(b + "_")]].mean(axis=1)
        for b in bands
    ])


def normalise(F, y, groups, mode):
    """Subtract each subject's own baseline. mode: 'pooled' or 'rest'."""
    Fn = F.copy()
    for s in np.unique(groups):
        m = groups == s
        Fn[m] -= F[m].mean(axis=0) if mode == "pooled" else F[m & (y == 0)].mean(axis=0)
    return Fn
