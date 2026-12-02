"""Feature engineering for the Factory Doctor vibration challenge.

Builds order-tracked spectral features, envelope/bearing features and
diagnostic time-domain statistics for each 1-second vibration record.
"""
import sys
import numpy as np
import pandas as pd
from scipy import signal, stats

FS = 2048
N = FS
CHUNK = 1000

WIN = signal.get_window('hann', N).astype(np.float32)
CG = WIN.sum()

ENV_SOS = signal.butter(4, [400, 1000], btype='bandpass', fs=FS, output='sos')
LOW_SOS = signal.butter(4, 400, btype='lowpass', fs=FS, output='sos')
FB_BANDS = [(200, 400), (300, 600), (500, 800), (700, 1023)]
FB_SOS = [signal.butter(3, [a, b], btype='bandpass', fs=FS, output='sos')
          for a, b in FB_BANDS]

ORDERS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0,
          6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
# bands in Hz (rfft bins are Hz)
BANDS = [(0, 10), (10, 25), (25, 50), (50, 75), (75, 100),
         (100, 150), (150, 200), (200, 300), (300, 400),
         (400, 500), (500, 600), (600, 700), (700, 800),
         (800, 900), (900, 1025)]
ENV_BANDS = [(0, 5), (5, 10), (10, 20), (20, 40), (40, 80),
             (80, 150), (150, 300), (300, 500)]


def _max_in_windows(A, freqs, rel_tol=0.008, abs_tol=0.75):
    """Max amplitude in a small window around each target frequency."""
    n, m = A.shape
    tol = np.maximum(abs_tol, rel_tol * freqs)
    lo = np.clip(np.floor(freqs - tol).astype(int), 0, m - 1)
    hi = np.clip(np.ceil(freqs + tol).astype(int), 0, m - 1)
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        out[i] = A[i, lo[i]:hi[i] + 1].max()
    return out


def _sum_in_windows(S, freqs, rel_tol=0.008, abs_tol=0.75):
    """Sum of power in a small window around each target frequency."""
    n, m = S.shape
    tol = np.maximum(abs_tol, rel_tol * freqs)
    lo = np.clip(np.floor(freqs - tol).astype(int), 0, m - 1)
    hi = np.clip(np.ceil(freqs + tol).astype(int), 0, m - 1)
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        out[i] = S[i, lo[i]:hi[i] + 1].sum()
    return out


def _amp_snr(A, freqs, rel_tol=0.008, abs_tol=0.75, noise_half=30):
    """Peak amplitude and local peak-to-median SNR around target frequencies."""
    n, m = A.shape
    tol = np.maximum(abs_tol, rel_tol * freqs)
    lo = np.clip(np.floor(freqs - tol).astype(int), 0, m - 1)
    hi = np.clip(np.ceil(freqs + tol).astype(int), 0, m - 1)
    amp = np.empty(n, dtype=np.float32)
    snr = np.empty(n, dtype=np.float32)
    for i in range(n):
        l, h = lo[i], hi[i]
        amp[i] = A[i, l:h + 1].max()
        nl = max(0, l - noise_half)
        nh = min(m, h + noise_half + 1)
        seg = A[i, nl:nh]
        # exclude the target peak window from the noise estimate
        mask = np.ones(len(seg), dtype=bool)
        mask[l - nl:h - nl + 1] = False
        med = np.median(seg[mask]) if mask.any() else np.median(seg)
        snr[i] = amp[i] / (med + 1e-9)
    return amp, snr


def _refine_freq(A, f0, rel=0.018):
    """Estimate the true shaft frequency from the strongest peak near nominal 1X."""
    n, m = A.shape
    est = np.empty(n, dtype=np.float32)
    prom = np.empty(n, dtype=np.float32)
    for i in range(n):
        lo = max(1, int(np.floor((1.0 - rel) * f0[i])))
        hi = min(m - 2, int(np.ceil((1.0 + rel) * f0[i])))
        j = lo + int(np.argmax(A[i, lo:hi + 1]))
        y0, y1, y2 = A[i, j - 1], A[i, j], A[i, j + 1]
        den = y0 - 2.0 * y1 + y2
        d = 0.5 * (y0 - y2) / den if abs(den) > 1e-12 else 0.0
        d = float(np.clip(d, -0.5, 0.5))
        est[i] = j + d
        nl = max(1, int(np.floor(0.5 * f0[i])))
        nh = min(m - 1, int(np.ceil(2.5 * f0[i])))
        prom[i] = y1 / (np.median(A[i, nl:nh]) + 1e-9)
    return est, prom


def chunk_features(X, df, bear_map):
    x = np.asarray(X, dtype=np.float32)
    n = len(x)
    f0 = df['rpm'].to_numpy(dtype=np.float64) / 60.0
    out = {}

    # ---------------- time domain ----------------
    mean = x.mean(1)
    xc = x - mean[:, None]
    rms = xc.std(1)
    absx = np.abs(x)
    peak = absx.max(1)
    mean_abs = absx.mean(1)
    p1, p5, p25, p50, p75, p95, p99 = np.percentile(
        x, [1, 5, 25, 50, 75, 95, 99], axis=1)
    out['mean'] = mean
    out['rms'] = rms
    out['peak'] = peak
    out['crest'] = peak / (rms + 1e-9)
    out['shape'] = rms / (mean_abs + 1e-9)
    out['impulse'] = peak / (mean_abs + 1e-9)
    out['clearance'] = peak / (np.mean(np.sqrt(absx), 1) ** 2 + 1e-9)
    out['kurtosis'] = stats.kurtosis(x, axis=1)
    out['skew'] = stats.skew(x, axis=1)
    out['p1'] = p1; out['p5'] = p5; out['p25'] = p25
    out['p50'] = p50; out['p75'] = p75; out['p95'] = p95; out['p99'] = p99
    out['iqr'] = p75 - p25
    out['range'] = x.max(1) - x.min(1)
    out['zcr'] = np.mean(np.diff(np.signbit(x), axis=1), axis=1)
    out['asym'] = (x.max(1) + x.min(1)) / (rms + 1e-9)
    # squared-signal kurtosis (envelope-like impulsiveness)
    out['sq_kurtosis'] = stats.kurtosis(x * x, axis=1)
    out['min'] = x.min(1)
    out['max'] = x.max(1)
    out['p001'] = np.percentile(x, 0.1, axis=1)
    out['p999'] = np.percentile(x, 99.9, axis=1)
    # derivative / roughness statistics
    dx = np.diff(x, axis=1)
    d2x = np.diff(x, n=2, axis=1)
    out['diff_rms'] = dx.std(1)
    out['diff_rms_ratio'] = dx.std(1) / (rms + 1e-9)
    out['diff_kurtosis'] = stats.kurtosis(dx, axis=1)
    out['diff_crest'] = np.abs(dx).max(1) / (dx.std(1) + 1e-9)
    out['diff_skew'] = stats.skew(dx, axis=1)
    out['d2_rms_ratio'] = d2x.std(1) / (rms + 1e-9)
    out['d2_kurtosis'] = stats.kurtosis(d2x, axis=1)
    out['d2_crest'] = np.abs(d2x).max(1) / (d2x.std(1) + 1e-9)

    # ---------------- spectrum ----------------
    Xw = xc * WIN
    A = np.abs(np.fft.rfft(Xw, axis=1)) * (2.0 / CG)
    S = A * A
    total = S.sum(1) + 1e-12
    freqs = np.arange(A.shape[1], dtype=np.float64)
    # actual running speed can differ from the tachometer reading by ~0.5%
    f_est, f_prom = _refine_freq(A, f0)
    out['shaft_freq_est'] = f_est
    out['shaft_freq_rel'] = f_est / (f0 + 1e-9) - 1.0
    out['shaft_peak_prom'] = f_prom
    out['log_total'] = np.log(total)
    for a, b in BANDS:
        out[f'band_{a}_{b}'] = np.log(S[:, a:b].sum(1) + 1e-12)
        out[f'rel_{a}_{b}'] = S[:, a:b].sum(1) / total
    # spectral shape
    centroid = (S * freqs).sum(1) / total
    out['centroid'] = centroid
    out['bandwidth'] = np.sqrt((S * (freqs - centroid[:, None]) ** 2).sum(1) / total)
    p = S / total[:, None]
    out['entropy'] = -(p * np.log(p + 1e-12)).sum(1) / np.log(A.shape[1])
    out['flatness'] = np.exp(np.log(S + 1e-12).mean(1)) / (S.mean(1) + 1e-12)
    cumsum = np.cumsum(S, axis=1)
    out['rolloff85'] = np.argmax(cumsum >= 0.85 * total[:, None], axis=1)
    out['rolloff95'] = np.argmax(cumsum >= 0.95 * total[:, None], axis=1)
    dominant = np.argmax(A[:, 1:], axis=1) + 1
    out['dominant_f'] = dominant
    out['dominant_amp'] = A[np.arange(n), dominant]
    out['dominant_rel'] = out['dominant_amp'] / (np.sqrt(total) + 1e-9)
    # electrical hum
    for hz in (50.0, 100.0, 150.0):
        a50, s50 = _amp_snr(A, np.full(n, hz), rel_tol=0.0, abs_tol=1.0, noise_half=15)
        out[f'hum_{int(hz)}'] = a50
        out[f'hum_{int(hz)}_snr'] = s50

    # ---------------- running-speed orders ----------------
    order_amp = {}
    for o in ORDERS:
        target = o * f0
        amp, snr = _amp_snr(A, target, rel_tol=0.008, abs_tol=0.75)
        order_amp[o] = amp
        tag = str(o).replace('.', 'p')
        out[f'o{tag}_amp'] = amp
        out[f'o{tag}_snr'] = snr
        out[f'o{tag}_logn'] = np.log(amp / (np.sqrt(total) + 1e-9) + 1e-9)

    ref = order_amp[1.0] + 1e-9
    for o in ORDERS:
        tag = str(o).replace('.', 'p')
        out[f'o{tag}_r1'] = order_amp[o] / ref
    # aggregate harmonic structure
    out['h13_sum_r1'] = sum(order_amp[o] for o in (1.0, 2.0, 3.0)) / ref
    out['h410_sum_r1'] = sum(order_amp[o] for o in (4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0)) / ref
    out['half_sum_r1'] = sum(order_amp[o] for o in (0.5, 1.5, 2.5, 3.5, 4.5)) / ref
    out['o2_o1'] = order_amp[2.0] / ref
    out['o3_o1'] = order_amp[3.0] / ref
    out['o2_o3'] = order_amp[2.0] / (order_amp[3.0] + 1e-9)
    out['harm_peak_ratio'] = (order_amp[2.0] + order_amp[3.0]) / (order_amp[1.0] + 1e-9)
    # odd / even harmonic character (looseness has both)
    out['odd_sum_r1'] = sum(order_amp[o] for o in (1.0, 3.0, 5.0, 7.0, 9.0)) / ref
    out['even_sum_r1'] = sum(order_amp[o] for o in (2.0, 4.0, 6.0, 8.0, 10.0)) / ref

    # order-tracked features at the refined (actual) running speed
    order_amp_e = {}
    for o in ORDERS:
        amp, snr = _amp_snr(A, o * f_est, rel_tol=0.008, abs_tol=0.75)
        order_amp_e[o] = amp
        tag = str(o).replace('.', 'p')
        out[f'e_o{tag}_amp'] = amp
        out[f'e_o{tag}_snr'] = snr
        out[f'e_o{tag}_logn'] = np.log(amp / (np.sqrt(total) + 1e-9) + 1e-9)
    ref_e = order_amp_e[1.0] + 1e-9
    for o in ORDERS:
        tag = str(o).replace('.', 'p')
        out[f'e_o{tag}_r1'] = order_amp_e[o] / ref_e
    out['e_h13_sum_r1'] = sum(order_amp_e[o] for o in (1.0, 2.0, 3.0)) / ref_e
    out['e_h410_sum_r1'] = sum(order_amp_e[o] for o in (4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0)) / ref_e
    out['e_half_sum_r1'] = sum(order_amp_e[o] for o in (0.5, 1.5, 2.5, 3.5, 4.5)) / ref_e
    out['e_o2_o1'] = order_amp_e[2.0] / ref_e
    out['e_o3_o1'] = order_amp_e[3.0] / ref_e
    out['e_o2_o3'] = order_amp_e[2.0] / (order_amp_e[3.0] + 1e-9)
    out['e_harm_peak_ratio'] = (order_amp_e[2.0] + order_amp_e[3.0]) / ref_e
    out['e_odd_sum_r1'] = sum(order_amp_e[o] for o in (1.0, 3.0, 5.0, 7.0, 9.0)) / ref_e
    out['e_even_sum_r1'] = sum(order_amp_e[o] for o in (2.0, 4.0, 6.0, 8.0, 10.0)) / ref_e
    pe1 = _sum_in_windows(S, 1.0 * f_est) / total
    pe2 = _sum_in_windows(S, 2.0 * f_est) / total
    pe3 = _sum_in_windows(S, 3.0 * f_est) / total
    out['e_o1_power_frac'] = pe1
    out['e_o2_power_frac'] = pe2
    out['e_o3_power_frac'] = pe3
    out['e_o123_power_frac'] = pe1 + pe2 + pe3
    out['e_residual_power_frac'] = 1.0 - (pe1 + pe2 + pe3)
    out['e_sine_purity'] = order_amp_e[1.0] / (np.sqrt(2.0) * rms + 1e-9)
    out['e_o1_over_rms'] = order_amp_e[1.0] / (rms + 1e-9)
    out['e_o2_over_rms'] = order_amp_e[2.0] / (rms + 1e-9)

    # refined shaft-speed estimate: strongest bin near nominal 1X
    est, _ = _amp_snr(A, f0, rel_tol=0.03, abs_tol=1.5, noise_half=8)
    out['shaft_amp_wide'] = est
    out['shaft_amp_wide_rel'] = est / (np.sqrt(total) + 1e-9)

    # fraction of total power in the first few running-speed orders
    p1 = _sum_in_windows(S, 1.0 * f0) / total
    p2 = _sum_in_windows(S, 2.0 * f0) / total
    p3 = _sum_in_windows(S, 3.0 * f0) / total
    out['o1_power_frac'] = p1
    out['o2_power_frac'] = p2
    out['o3_power_frac'] = p3
    out['o123_power_frac'] = p1 + p2 + p3
    out['residual_power_frac'] = 1.0 - (p1 + p2 + p3)
    out['sine_purity'] = order_amp[1.0] / (np.sqrt(2.0) * rms + 1e-9)
    out['o1_over_rms'] = order_amp[1.0] / (rms + 1e-9)
    out['o2_over_rms'] = order_amp[2.0] / (rms + 1e-9)

    # autocorrelation at the shaft and harmonic periods
    Fp = np.abs(np.fft.rfft(xc, axis=1)) ** 2
    ac = np.fft.irfft(Fp, axis=1)
    ac = ac / (ac[:, :1] + 1e-12)
    for order, tag in ((0.5, '0p5'), (1.0, '1'), (2.0, '2'), (3.0, '3')):
        lags = FS / (order * f0)
        lo = np.clip(np.floor(lags).astype(int) - 1, 1, N - 1)
        hi = np.clip(np.ceil(lags).astype(int) + 1, 1, N - 1)
        val = np.empty(n, dtype=np.float32)
        for i in range(n):
            val[i] = ac[i, lo[i]:hi[i] + 1].max()
        out[f'ac_{tag}'] = val
    lags_free = np.arange(2, N // 2)
    out['ac_max_free'] = ac[:, lags_free].max(1)
    out['ac_abs_mean_free'] = np.abs(ac[:, lags_free]).mean(1)
    for order, tag in ((0.5, '0p5'), (1.0, '1'), (2.0, '2'), (3.0, '3')):
        lags = FS / (order * f_est)
        lo = np.clip(np.floor(lags).astype(int) - 1, 1, N - 1)
        hi = np.clip(np.ceil(lags).astype(int) + 1, 1, N - 1)
        val = np.empty(n, dtype=np.float32)
        for i in range(n):
            val[i] = ac[i, lo[i]:hi[i] + 1].max()
        out[f'e_ac_{tag}'] = val

    # ---------------- high-frequency band / envelope ----------------
    xb = signal.sosfiltfilt(ENV_SOS, x, axis=1)
    bp_rms = xb.std(1)
    out['bp_rms'] = bp_rms
    out['bp_rms_ratio'] = bp_rms / (rms + 1e-9)
    out['bp_kurtosis'] = stats.kurtosis(xb, axis=1)
    out['bp_crest'] = np.abs(xb).max(1) / (bp_rms + 1e-9)
    out['bp_skew'] = stats.skew(xb, axis=1)

    env = np.abs(signal.hilbert(xb, axis=1))
    env_c = env - env.mean(1, keepdims=True)
    out['env_mean'] = env.mean(1) / (rms + 1e-9)
    out['env_std'] = env_c.std(1) / (rms + 1e-9)
    out['env_kurtosis'] = stats.kurtosis(env_c, axis=1)
    out['env_crest'] = env.max(1) / (env.mean(1) + 1e-9)
    out['env_skew'] = stats.skew(env_c, axis=1)
    E = np.abs(np.fft.rfft(env_c * WIN, axis=1)) * (2.0 / CG)
    etot = (E * E).sum(1) + 1e-12
    out['env_log_total'] = np.log(etot)
    for a, b in ENV_BANDS:
        out[f'env_band_{a}_{b}'] = np.log((E[:, a:b] ** 2).sum(1) + 1e-12)
        out[f'env_rel_{a}_{b}'] = (E[:, a:b] ** 2).sum(1) / etot
    # strongest envelope peak in the useful range
    lo, hi = 5, 500
    epeak_i = np.argmax(E[:, lo:hi], axis=1) + lo
    out['env_peak_f'] = epeak_i
    out['env_peak_amp'] = E[np.arange(n), epeak_i]
    out['env_peak_snr'] = out['env_peak_amp'] / (np.median(E[:, lo:hi], axis=1) + 1e-9)

    # ---------------- bearing fault envelope orders ----------------
    # candidate orders, computed per bearing model present in this chunk
    for bmodel in pd.unique(df['bearing_model']):
        idx = np.where(df['bearing_model'].to_numpy() == bmodel)[0]
        if len(idx) == 0:
            continue
        b = bear_map[bmodel]
        cand = {
            'bpfo': b['bpfo_order'],
            'bpfi': b['bpfi_order'],
            'bsf2': 2.0 * b['bsf_order'],
            'ftf': b['ftf_order'],
        }
        for name, order in cand.items():
            target = order * f0[idx]
            amp, snr = _amp_snr(E[idx], target, rel_tol=0.012, abs_tol=1.5, noise_half=30)
            out.setdefault(f'{name}_amp', np.zeros(n, dtype=np.float32))[idx] = amp
            out.setdefault(f'{name}_snr', np.zeros(n, dtype=np.float32))[idx] = snr
            out.setdefault(f'{name}_rel', np.zeros(n, dtype=np.float32))[idx] = \
                amp / (np.sqrt(etot[idx]) + 1e-9)
            # harmonics of the fault frequency
            for k in (2.0, 3.0):
                a2, s2 = _amp_snr(E[idx], k * target, rel_tol=0.012, abs_tol=1.5,
                                  noise_half=30)
                out.setdefault(f'{name}{int(k)}_amp', np.zeros(n, dtype=np.float32))[idx] = a2
                out.setdefault(f'{name}{int(k)}_snr', np.zeros(n, dtype=np.float32))[idx] = s2
            # shaft-rate sidebands around the fault frequency (inner race)
            aL, sL = _amp_snr(E[idx], target - f0[idx], rel_tol=0.012, abs_tol=1.5,
                              noise_half=30)
            aR, sR = _amp_snr(E[idx], target + f0[idx], rel_tol=0.012, abs_tol=1.5,
                              noise_half=30)
            out.setdefault(f'{name}_sb', np.zeros(n, dtype=np.float32))[idx] = (aL + aR) / 2.0

    # combined bearing health score: best harmonic-family SNR across fault types
    bpfo = out['bpfo_snr']
    bpfi = out['bpfi_snr']
    bsf2 = out['bsf2_snr']
    out['bearing_score'] = np.maximum.reduce([
        bpfo + 0.5 * out['bpfo2_snr'] + 0.25 * out['bpfo3_snr'],
        bpfi + 0.5 * out['bpfi2_snr'] + 0.25 * out['bpfi3_snr'],
        bsf2 + 0.5 * out['bsf22_snr'] + 0.25 * out['bsf23_snr'],
    ])
    out['bearing_amp_max'] = np.maximum.reduce([
        out['bpfo_rel'], out['bpfi_rel'], out['bsf2_rel']])

    # same bearing family features, but using the refined running speed
    for bmodel in pd.unique(df['bearing_model']):
        idx = np.where(df['bearing_model'].to_numpy() == bmodel)[0]
        if len(idx) == 0:
            continue
        b = bear_map[bmodel]
        cand = {
            'bpfo': b['bpfo_order'],
            'bpfi': b['bpfi_order'],
            'bsf2': 2.0 * b['bsf_order'],
            'ftf': b['ftf_order'],
        }
        for name, order in cand.items():
            target = order * f_est[idx]
            amp, snr = _amp_snr(E[idx], target, rel_tol=0.012, abs_tol=1.5, noise_half=30)
            out.setdefault(f'e_{name}_amp', np.zeros(n, dtype=np.float32))[idx] = amp
            out.setdefault(f'e_{name}_snr', np.zeros(n, dtype=np.float32))[idx] = snr
            out.setdefault(f'e_{name}_rel', np.zeros(n, dtype=np.float32))[idx] = \
                amp / (np.sqrt(etot[idx]) + 1e-9)
            for k in (2.0, 3.0):
                a2, s2 = _amp_snr(E[idx], k * target, rel_tol=0.012, abs_tol=1.5,
                                  noise_half=30)
                out.setdefault(f'e_{name}{int(k)}_amp', np.zeros(n, dtype=np.float32))[idx] = a2
                out.setdefault(f'e_{name}{int(k)}_snr', np.zeros(n, dtype=np.float32))[idx] = s2
            aL, sL = _amp_snr(E[idx], target - f_est[idx], rel_tol=0.012, abs_tol=1.5,
                              noise_half=30)
            aR, sR = _amp_snr(E[idx], target + f_est[idx], rel_tol=0.012, abs_tol=1.5,
                              noise_half=30)
            out.setdefault(f'e_{name}_sb', np.zeros(n, dtype=np.float32))[idx] = (aL + aR) / 2.0
    out['e_bearing_score'] = np.maximum.reduce([
        out['e_bpfo_snr'] + 0.5 * out['e_bpfo2_snr'] + 0.25 * out['e_bpfo3_snr'],
        out['e_bpfi_snr'] + 0.5 * out['e_bpfi2_snr'] + 0.25 * out['e_bpfi3_snr'],
        out['e_bsf2_snr'] + 0.5 * out['e_bsf22_snr'] + 0.25 * out['e_bsf23_snr'],
    ])
    out['e_bearing_amp_max'] = np.maximum.reduce([
        out['e_bpfo_rel'], out['e_bpfi_rel'], out['e_bsf2_rel']])

    # ---------------- filter-bank envelope features ----------------
    fb_scores = []
    fb_scores_e = []
    fb_peaks = []
    for bi, (blo, bhi) in enumerate(FB_BANDS):
        xb = signal.sosfiltfilt(FB_SOS[bi], x, axis=1)
        brms = xb.std(1)
        out[f'fb{bi}_rms_ratio'] = brms / (rms + 1e-9)
        out[f'fb{bi}_kurtosis'] = stats.kurtosis(xb, axis=1)
        out[f'fb{bi}_crest'] = np.abs(xb).max(1) / (brms + 1e-9)
        env = np.abs(signal.hilbert(xb, axis=1))
        env_c = env - env.mean(1, keepdims=True)
        out[f'fb{bi}_env_kurtosis'] = stats.kurtosis(env_c, axis=1)
        out[f'fb{bi}_env_std'] = env_c.std(1) / (rms + 1e-9)
        out[f'fb{bi}_env_crest'] = env.max(1) / (env.mean(1) + 1e-9)
        Eb = np.abs(np.fft.rfft(env_c * WIN, axis=1)) * (2.0 / CG)
        etot_b = (Eb * Eb).sum(1) + 1e-12
        pk = np.argmax(Eb[:, 5:500], axis=1) + 5
        pamp = Eb[np.arange(n), pk]
        out[f'fb{bi}_env_peak_snr'] = pamp / (np.median(Eb[:, 5:500], axis=1) + 1e-9)
        band_score = np.zeros(n, dtype=np.float32)
        band_score_e = np.zeros(n, dtype=np.float32)
        for bmodel in pd.unique(df['bearing_model']):
            idx = np.where(df['bearing_model'].to_numpy() == bmodel)[0]
            if len(idx) == 0:
                continue
            b = bear_map[bmodel]
            for order in (b['bpfo_order'], b['bpfi_order'], 2.0 * b['bsf_order']):
                target = order * f0[idx]
                _, s1 = _amp_snr(Eb[idx], target, rel_tol=0.012, abs_tol=1.5, noise_half=30)
                _, s2 = _amp_snr(Eb[idx], 2.0 * target, rel_tol=0.012, abs_tol=1.5,
                                 noise_half=30)
                _, s3 = _amp_snr(Eb[idx], 3.0 * target, rel_tol=0.012, abs_tol=1.5,
                                 noise_half=30)
                score = s1 + 0.5 * s2 + 0.25 * s3
                band_score[idx] = np.maximum(band_score[idx], score)
                target_e = order * f_est[idx]
                _, s1 = _amp_snr(Eb[idx], target_e, rel_tol=0.012, abs_tol=1.5, noise_half=30)
                _, s2 = _amp_snr(Eb[idx], 2.0 * target_e, rel_tol=0.012, abs_tol=1.5,
                                 noise_half=30)
                _, s3 = _amp_snr(Eb[idx], 3.0 * target_e, rel_tol=0.012, abs_tol=1.5,
                                 noise_half=30)
                score_e = s1 + 0.5 * s2 + 0.25 * s3
                band_score_e[idx] = np.maximum(band_score_e[idx], score_e)
        out[f'fb{bi}_fault_score'] = band_score
        out[f'e_fb{bi}_fault_score'] = band_score_e
        fb_scores.append(band_score)
        fb_scores_e.append(band_score_e)
        fb_peaks.append(out[f'fb{bi}_env_peak_snr'])
    fb_mat = np.vstack(fb_scores)
    fb_mat_e = np.vstack(fb_scores_e)
    out['fb_best_score'] = fb_mat.max(0)
    out['fb_best_band'] = fb_mat.argmax(0)
    out['fb_score_margin'] = fb_mat.max(0) - np.sort(fb_mat, axis=0)[-2]
    out['fb_best_peak_snr'] = np.max(np.vstack(fb_peaks), axis=0)
    out['e_fb_best_score'] = fb_mat_e.max(0)
    out['e_fb_best_band'] = fb_mat_e.argmax(0)
    out['e_fb_score_margin'] = fb_mat_e.max(0) - np.sort(fb_mat_e, axis=0)[-2]

    # ---------------- metadata ----------------
    out['rpm'] = df['rpm'].to_numpy(dtype=np.float32)
    out['load_pct'] = df['load_pct'].to_numpy(dtype=np.float32)
    out['power_kw'] = df['power_kw'].to_numpy(dtype=np.float32)
    out['age_years'] = df['age_years'].to_numpy(dtype=np.float32)
    out['temperature_c'] = df['temperature_c'].to_numpy(dtype=np.float32)
    out['motor_base'] = (df['sensor_mount'].to_numpy() == 'motor_base').astype(np.float32)
    for ty in ['pump', 'fan', 'compressor', 'conveyor_motor']:
        out[f'type_{ty}'] = (df['machine_type'].to_numpy() == ty).astype(np.float32)
    for bm in ['6205', '6206', '6305', '6308', 'NU206', '22310']:
        out[f'brg_{bm}'] = (df['bearing_model'].to_numpy() == bm).astype(np.float32)
    out['shaft_hz'] = f0.astype(np.float32)
    out['load_x_power'] = out['load_pct'] * out['power_kw']
    out['age_x_temp'] = out['age_years'] * out['temperature_c']

    return pd.DataFrame(out)


def build(npy_path, csv_path, bear_map, out_path):
    df = pd.read_csv(csv_path)
    X = np.load(npy_path, mmap_mode='r')
    parts = []
    for start in range(0, len(df), CHUNK):
        stop = min(start + CHUNK, len(df))
        print(f'  {start:6d}..{stop:6d}', flush=True)
        parts.append(chunk_features(np.asarray(X[start:stop]), df.iloc[start:stop], bear_map))
    F = pd.concat(parts, ignore_index=True)
    F.to_pickle(out_path)
    print('saved', out_path, F.shape)
    return F


if __name__ == '__main__':
    bear = pd.read_csv('bearings.csv').set_index('bearing_model').to_dict('index')
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        build('test_vibration.npy', 'test_machines.csv', bear, 'features_test.pkl')
    else:
        build('train_vibration.npy', 'train_machines.csv', bear, 'features_train.pkl')
