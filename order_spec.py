"""Build high-resolution order spectra and envelope order spectra."""
import sys
import numpy as np
import pandas as pd
from scipy import signal

FS = 2048
N = 2048
CHUNK = 1000
WIN = signal.get_window('hann', N).astype(np.float32)
CG = WIN.sum()
ENV_SOS = signal.butter(4, [400, 1000], btype='bandpass', fs=FS, output='sos')
ORDERS = np.arange(0.10, 16.001, 0.02, dtype=np.float64)


def interp_order(A, f_est, orders):
    n = A.shape[0]
    freqs = orders[None, :] * f_est[:, None]
    freqs = np.clip(freqs, 0.0, A.shape[1] - 1.001)
    lo = np.floor(freqs).astype(np.int32)
    frac = (freqs - lo).astype(np.float32)
    rows = np.arange(n)[:, None]
    return (A[rows, lo] * (1.0 - frac) + A[rows, lo + 1] * frac).astype(np.float32)


def build(npy_path, feat_path, out_prefix):
    feat = pd.read_pickle(feat_path)
    f_est = feat['shaft_freq_est'].to_numpy(dtype=np.float64)
    X = np.load(npy_path, mmap_mode='r')
    n = len(f_est)
    O = np.empty((n, len(ORDERS)), dtype=np.float32)
    OE = np.empty((n, len(ORDERS)), dtype=np.float32)
    for start in range(0, n, CHUNK):
        stop = min(start + CHUNK, n)
        print(f'  {start:6d}..{stop:6d}', flush=True)
        x = np.asarray(X[start:stop], dtype=np.float32)
        xc = x - x.mean(1, keepdims=True)
        rms = xc.std(1)
        A = np.abs(np.fft.rfft(xc * WIN, axis=1)) * (2.0 / CG)
        O[start:stop] = interp_order(A, f_est[start:stop], ORDERS)
        O[start:stop] /= (rms[:, None] + 1e-9)
        xb = signal.sosfiltfilt(ENV_SOS, x, axis=1)
        env = np.abs(signal.hilbert(xb, axis=1))
        env_c = env - env.mean(1, keepdims=True)
        E = np.abs(np.fft.rfft(env_c * WIN, axis=1)) * (2.0 / CG)
        OE[start:stop] = interp_order(E, f_est[start:stop], ORDERS)
        OE[start:stop] /= (rms[:, None] + 1e-9)
    np.save(f'{out_prefix}_order.npy', O)
    np.save(f'{out_prefix}_envorder.npy', OE)
    print('saved', out_prefix, O.shape, OE.shape)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        build('test_vibration.npy', 'features_test.pkl', 'test')
    else:
        build('train_vibration.npy', 'features_train.pkl', 'train')
