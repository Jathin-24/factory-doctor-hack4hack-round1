"""Build normalized log magnitude and envelope spectra for a CNN."""
import sys
import numpy as np
from scipy import signal

FS = 2048
N = 2048
CHUNK = 1000
WIN = signal.get_window('hann', N).astype(np.float32)
CG = WIN.sum()
ENV_SOS = signal.butter(4, [400, 1000], btype='bandpass', fs=FS, output='sos')


def build(npy_path, out_path):
    X = np.load(npy_path, mmap_mode='r')
    n = len(X)
    out = np.empty((n, 2, N // 2 + 1), dtype=np.float32)
    for start in range(0, n, CHUNK):
        stop = min(start + CHUNK, n)
        print(f'  {start:6d}..{stop:6d}', flush=True)
        x = np.asarray(X[start:stop], dtype=np.float32)
        xc = x - x.mean(1, keepdims=True)
        rms = xc.std(1)
        A = np.abs(np.fft.rfft(xc * WIN, axis=1)) * (2.0 / CG)
        out[start:stop, 0] = np.log1p(A / (rms[:, None] + 1e-9))
        xb = signal.sosfiltfilt(ENV_SOS, x, axis=1)
        env = np.abs(signal.hilbert(xb, axis=1))
        env_c = env - env.mean(1, keepdims=True)
        E = np.abs(np.fft.rfft(env_c * WIN, axis=1)) * (2.0 / CG)
        out[start:stop, 1] = np.log1p(E / (rms[:, None] + 1e-9))
    np.save(out_path, out)
    print('saved', out_path, out.shape)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        build('test_vibration.npy', 'test_spec.npy')
    else:
        build('train_vibration.npy', 'train_spec.npy')
