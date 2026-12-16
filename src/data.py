import os
import re
import numpy as np
import mne

DROP = ["EEG A2-A1", "ECG ECG"]   # non-scalp channels
SEG_SEC = 60.0                    # seconds used per condition
EPOCH_SEC = 4.0                   # window length


def load_condition(data_dir, subj, cond):
    """cond 1 = rest, cond 2 = mental arithmetic."""
    raw = mne.io.read_raw_edf(f"{data_dir}Subject{subj:02d}_{cond}.edf", preload=True)
    raw.drop_channels(DROP)
    raw.rename_channels(lambda n: n.replace("EEG ", ""))
    if cond == 1:  # last 60 s of rest, closest in time to the task
        raw.crop(tmin=raw.times[-1] - SEG_SEC)
    return mne.make_fixed_length_epochs(raw, duration=EPOCH_SEC, preload=True)


def load_dataset(data_dir):
    edfs = sorted(f for f in os.listdir(data_dir) if f.endswith(".edf"))
    ids = sorted({int(re.search(r"Subject(\d+)_", f).group(1)) for f in edfs})
    complete = [s for s in ids
                if f"Subject{s:02d}_1.edf" in edfs and f"Subject{s:02d}_2.edf" in edfs]
    X_list, y_list, g_list = [], [], []
    for s in complete:
        for cond, label in [(1, 0), (2, 1)]:
            d = load_condition(data_dir, s, cond).get_data()
            X_list.append(d)
            y_list += [label] * len(d)
            g_list += [s] * len(d)
    ch_names = load_condition(data_dir, complete[0], 1).ch_names
    return np.concatenate(X_list), np.array(y_list), np.array(g_list), ch_names
