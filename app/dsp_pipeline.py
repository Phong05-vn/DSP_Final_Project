"""
Core DSP Pipeline for ECG Denoising, Pan-Tompkins R-Peak Detection,
Spectral Analysis (FFT), Feature Extraction, and 5-Class Arrhythmia Classification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal as sp_signal


@dataclass
class FilterConfig:
    enable_highpass: bool = True
    highpass_hz: float = 0.5
    enable_notch: bool = True
    notch_hz: float = 50.0
    notch_q: float = 30.0
    enable_lowpass: bool = True
    lowpass_hz: float = 40.0


@dataclass
class PWaveInfo:
    present: bool
    mode: str  # "peak" | "shoulder" | "absent"
    pr_ms: float
    amp_ratio: float
    snr: float
    p_consistency: float
    p_peak_indices: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))


@dataclass
class ECGAnalysisResult:
    fs: float
    raw_signal: np.ndarray
    filtered_signal: np.ndarray
    r_peaks: np.ndarray
    rr_intervals_s: np.ndarray
    bpm_mean: float
    bpm_min: float
    bpm_max: float
    sdnn_ms: float
    rmssd_ms: float
    pnn50_pct: float
    qrs_width_ms: float
    qrs_widths_per_beat: np.ndarray
    fft_freqs: np.ndarray
    fft_mag_raw: np.ndarray
    fft_mag_filtered: np.ndarray
    snr_estimate_db: float
    diagnosis_code: str
    diagnosis_label: str
    severity: str  # "normal" | "warning" | "danger"
    explanation: str
    abnormal_beat_indices: List[int] = field(default_factory=list)
    metrics_vs_ann: Optional[Dict[str, float]] = None
    p_wave: Optional[PWaveInfo] = None


def design_ecg_sos_filters(fs: float, cfg: FilterConfig) -> Tuple[Optional[np.ndarray], Optional[Tuple[np.ndarray, np.ndarray]]]:
    """Design Butterworth SOS (HP + LP) and Notch IIR coefficients."""
    nyq = 0.5 * fs
    sos_blocks = []

    if cfg.enable_highpass and 0 < cfg.highpass_hz < nyq:
        sos_hp = sp_signal.butter(2, cfg.highpass_hz / nyq, btype="highpass", output="sos")
        sos_blocks.append(sos_hp)

    if cfg.enable_lowpass and 0 < cfg.lowpass_hz < nyq:
        sos_lp = sp_signal.butter(4, cfg.lowpass_hz / nyq, btype="lowpass", output="sos")
        sos_blocks.append(sos_lp)

    sos_combined = np.vstack(sos_blocks) if sos_blocks else None

    notch_ba = None
    if cfg.enable_notch and 0 < cfg.notch_hz < nyq:
        b_n, a_n = sp_signal.iirnotch(cfg.notch_hz, cfg.notch_q, fs=fs)
        notch_ba = (b_n, a_n)

    return sos_combined, notch_ba


def denoise_ecg(raw: np.ndarray, fs: float, cfg: FilterConfig, zero_phase: bool = True) -> np.ndarray:
    """
    Apply 3-stage ECG denoising:
      1. High-pass 0.5 Hz (Baseline wander removal)
      2. Notch 50/60 Hz (Powerline interference removal)
      3. Low-pass 40 Hz (EMG & high-frequency noise removal)
    """
    x = np.asarray(raw, dtype=np.float64)
    x = x - np.mean(x)

    if len(x) < 30:
        return x.copy()

    sos_combined, notch_ba = design_ecg_sos_filters(fs, cfg)
    y = x.copy()

    if sos_combined is not None:
        if zero_phase and len(y) > 3 * (sos_combined.shape[0] * 2 + 1):
            # đệm 3 s ở hai đầu để high-pass 0.5 Hz không tạo gợn ở mép tín hiệu
            y = sp_signal.sosfiltfilt(sos_combined, y, padlen=min(len(y) - 1, int(3 * fs)))
        else:
            y = sp_signal.sosfilt(sos_combined, y)

    if notch_ba is not None:
        b_n, a_n = notch_ba
        if zero_phase and len(y) > 3 * max(len(a_n), len(b_n)):
            y = sp_signal.filtfilt(b_n, a_n, y)
        else:
            y = sp_signal.lfilter(b_n, a_n, y)

    return y


def detect_r_peaks_pan_tompkins(ecg_filtered: np.ndarray, fs: float) -> np.ndarray:
    """
    Pan-Tompkins algorithm for QRS / R-peak detection:
      1. Bandpass 5–15 Hz to isolate QRS energy
      2. 5-point derivative
      3. Squaring
      4. Moving Window Integration (150 ms)
      5. Adaptive thresholding + 200 ms refractory period + local R refinement
    """
    y = np.asarray(ecg_filtered, dtype=np.float64)
    n = len(y)
    if n < int(0.5 * fs):
        return np.array([], dtype=int)

    nyq = 0.5 * fs
    low = min(5.0 / nyq, 0.9)
    high = min(15.0 / nyq, 0.95)
    if low < high:
        sos_bp = sp_signal.butter(2, [low, high], btype="bandpass", output="sos")
        bp = sp_signal.sosfiltfilt(sos_bp, y) if n > 24 else sp_signal.sosfilt(sos_bp, y)
    else:
        bp = y.copy()

    # Derivative (emphasize steep QRS slopes)
    diff_sig = np.gradient(bp)
    # Squaring
    sq_sig = diff_sig ** 2
    # Moving window integration (~150 ms)
    win_len = max(1, int(round(0.150 * fs)))
    kernel = np.ones(win_len, dtype=np.float64) / win_len
    mwi = np.convolve(sq_sig, kernel, mode="same")

    # Initial candidate peaks with refractory period 220 ms
    min_dist = max(1, int(round(0.220 * fs)))
    # Robust threshold using percentile to resist motion spikes
    p95 = np.percentile(mwi, 95)
    p50 = np.percentile(mwi, 50)
    init_prominence = max(0.12 * (p95 - p50), 1e-8)

    cand_peaks, _ = sp_signal.find_peaks(mwi, distance=min_dist, prominence=init_prominence)
    if len(cand_peaks) == 0:
        return np.array([], dtype=int)

    # Pan-Tompkins adaptive threshold pass (SPKI / NPKI)
    spki = float(np.median(mwi[cand_peaks]))
    npki = float(np.percentile(mwi, 40))
    threshold_i1 = npki + 0.25 * (spki - npki)

    # Ngưỡng thích nghi, có 2 lớp bảo vệ:
    #  - chặn giá trị cập nhật SPKI (một xung nhiễu lớn không kéo ngưỡng lên quá cao)
    #  - search-back: nếu quá 1.66 * RR mà chưa có nhịp, xét lại với nửa ngưỡng
    accepted: List[int] = []
    for idx in cand_peaks:
        if len(accepted) >= 3:
            rr_ref = float(np.median(np.diff(accepted[-9:])))
            if idx - accepted[-1] > 1.66 * rr_ref:
                missed = cand_peaks[(cand_peaks >= accepted[-1] + min_dist) & (cand_peaks <= idx - min_dist)]
                if len(missed):
                    best = int(missed[np.argmax(mwi[missed])])
                    if mwi[best] >= 0.5 * threshold_i1:
                        accepted.append(best)
        val = mwi[idx]
        if val >= threshold_i1:
            accepted.append(int(idx))
            spki = 0.125 * min(val, 3.0 * spki) + 0.875 * spki
        else:
            npki = 0.125 * val + 0.875 * npki
        threshold_i1 = npki + 0.25 * (spki - npki)

    if not accepted:
        accepted = cand_peaks.tolist()
    accepted = sorted(set(accepted))

    # Refine each peak to the true local extremum on the filtered ECG (+/- 75 ms)
    search_rad = max(1, int(round(0.075 * fs)))
    # Determine dominant R polarity (positive or negative)
    pos_score = np.percentile(y, 99) - np.median(y)
    neg_score = np.median(y) - np.percentile(y, 1)
    use_abs = neg_score > 1.25 * pos_score

    refined = []
    for p in accepted:
        start = max(0, p - search_rad)
        end = min(n, p + search_rad + 1)
        seg = np.abs(y[start:end]) if use_abs else y[start:end]
        r_idx = start + int(np.argmax(seg))
        if not refined or (r_idx - refined[-1]) >= min_dist:
            refined.append(r_idx)

    return np.asarray(refined, dtype=int)


def estimate_qrs_widths_ms(ecg_filtered: np.ndarray, r_peaks: np.ndarray, fs: float) -> np.ndarray:
    """Estimate QRS complex duration (ms) around each R-peak using 15% amplitude crossings."""
    widths = []
    n = len(ecg_filtered)
    half_win = int(round(0.110 * fs))  # +/- 110 ms around R
    baseline_win = int(round(0.200 * fs))

    for r in r_peaks:
        b_start = max(0, r - baseline_win)
        b_end = min(n, r + baseline_win)
        base = float(np.median(ecg_filtered[b_start:b_end]))
        r_amp = abs(ecg_filtered[r] - base)
        if r_amp < 1e-6:
            widths.append(90.0)
            continue

        thresh = 0.15 * r_amp
        left = r
        while left > max(0, r - half_win) and abs(ecg_filtered[left] - base) > thresh:
            left -= 1
        right = r
        while right < min(n - 1, r + half_win) and abs(ecg_filtered[right] - base) > thresh:
            right += 1

        # Add small onset/offset margin (~18 ms) to approximate full Q-onset to S-offset
        width_ms = ((right - left) / fs) * 1000.0 + 18.0
        widths.append(float(np.clip(width_ms, 55.0, 220.0)))

    return np.asarray(widths, dtype=np.float64)


def measure_qrs_duration_ms(ecg_filtered: np.ndarray, r_peaks: np.ndarray, fs: float) -> np.ndarray:
    """
    Thời gian QRS theo độ dốc: từ R đi ra hai phía đến khi |đạo hàm| < 7% độ dốc lớn nhất
    liên tục 16 ms. Dùng để HIỂN THỊ; luật phân loại vẫn dùng estimate_qrs_widths_ms
    (chỉ số tương đối mà các ngưỡng đã được chỉnh theo).
    """
    slope = np.abs(np.gradient(ecg_filtered))
    n, quiet = len(slope), max(2, int(round(0.016 * fs)))
    half, core = int(round(0.160 * fs)), int(round(0.060 * fs))
    widths = []
    for r in r_peaks:
        thr = 0.07 * float(np.max(slope[max(0, r - core) : r + core + 1]))
        edges = []
        for step in (-1, 1):
            i, run, moved = int(r), 0, False
            while 0 < i < n - 1 and abs(i - r) < half and run < quiet:
                i += step
                if slope[i] >= thr:
                    run, moved = 0, True
                elif moved or abs(i - r) > quiet:
                    run += 1
            edges.append(i - step * run)
        widths.append((edges[1] - edges[0]) / fs * 1000.0)
    return np.asarray(widths, dtype=np.float64)


def compute_fft_spectrum(sig: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    """Compute single-sided Hanning-windowed FFT amplitude spectrum."""
    x = np.asarray(sig, dtype=np.float64)
    n = len(x)
    if n < 8:
        return np.array([0.0]), np.array([0.0])
    x = x - np.mean(x)
    window = np.hanning(n)
    spec = np.fft.rfft(x * window)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    mag = (2.0 / np.sum(window)) * np.abs(spec)
    return freqs, mag


def estimate_snr_improvement_db(raw: np.ndarray, filtered: np.ndarray) -> float:
    """Estimate SNR improvement (dB) based on removed out-of-band noise power."""
    r = raw - np.mean(raw)
    f = filtered - np.mean(filtered)
    noise = r - f
    p_sig = float(np.mean(f ** 2)) + 1e-12
    p_noise = float(np.mean(noise ** 2)) + 1e-12
    return float(10.0 * np.log10(p_sig / p_noise))


def evaluate_against_annotations(detected: np.ndarray, truth: np.ndarray, fs: float, tol_ms: float = 100.0) -> Dict[str, float]:
    """Compute Sensitivity (Se), Positive Predictivity (+P), and F1-score vs ground-truth R-peaks."""
    tol = int(round((tol_ms / 1000.0) * fs))
    matched_truth = set()
    tp = 0
    for d in detected:
        diffs = np.abs(truth - d)
        if len(diffs) == 0:
            continue
        best_i = int(np.argmin(diffs))
        if diffs[best_i] <= tol and best_i not in matched_truth:
            matched_truth.add(best_i)
            tp += 1
    fp = len(detected) - tp
    fn = len(truth) - tp
    se = (tp / (tp + fn)) * 100.0 if (tp + fn) > 0 else 0.0
    ppv = (tp / (tp + fp)) * 100.0 if (tp + fp) > 0 else 0.0
    f1 = (2 * se * ppv / (se + ppv)) if (se + ppv) > 0 else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "Sensitivity_%": se, "PPV_%": ppv, "F1_%": f1}


def beat_similarity(ecg_filtered: np.ndarray, r_peaks: np.ndarray, fs: float) -> Optional[float]:
    """Độ tương quan của mỗi nhịp với nhịp giống nó nhất (trung vị). ECG thật gần 1, nhiễu thấp."""
    before, after = int(0.25 * fs), int(0.40 * fs)
    beats = [ecg_filtered[r - before : r + after] for r in r_peaks if r >= before and r + after <= len(ecg_filtered)]
    if len(beats) < 4:
        return None
    if len(beats) > 200:  # giới hạn thời gian tính với bản ghi dài
        beats = [beats[i] for i in np.linspace(0, len(beats) - 1, 200).astype(int)]
    corr = np.corrcoef(np.asarray(beats))
    np.fill_diagonal(corr, -1.0)
    return float(np.median(corr.max(axis=1)))


def find_early_odd_beats(ecg_filtered: np.ndarray, r_peaks: np.ndarray, rr_s: np.ndarray,
                         flagged: List[int], fs: float) -> List[int]:
    """
    PVC hẹp ở chuyển đạo đang đo: nhịp đến sớm VÀ hình dạng khác nhịp nền.
    Nhịp nền = trung vị các nhịp không đến sớm, chưa bị đánh dấu.
    """
    if len(rr_s) < 4:
        return []
    before, after = int(0.10 * fs), int(0.15 * fs)
    ref_rr = float(np.percentile(rr_s, 75))  # trung vị sai khi nhịp đôi
    usable = [i for i in range(1, len(r_peaks))
              if r_peaks[i] >= before and r_peaks[i] + after <= len(ecg_filtered)]
    beat = {i: ecg_filtered[r_peaks[i] - before : r_peaks[i] + after] for i in usable}
    early = {i for i in usable if rr_s[i - 1] < 0.80 * ref_rr}
    base = [beat[i] for i in usable if i not in early and i not in flagged]
    if len(base) < 4:
        return []
    template = np.median(np.asarray(base), axis=0)
    return [i for i in sorted(early) if i not in flagged and np.corrcoef(beat[i], template)[0, 1] < 0.80]


def beat_features(ecg_filtered: np.ndarray, r_peaks: np.ndarray, rr_s: np.ndarray, fs: float):
    """
    Đặc trưng từng nhịp:
      early  - RR đứng trước / trung vị 8 khoảng RR trước đó (< 1 là đến sớm)
      qrs_c  - tương quan QRS với QRS mẫu của các nhịp không đến sớm
      p_c    - tương quan đoạn sóng P (250 đến 60 ms trước R) với đoạn P mẫu
    """
    n = len(r_peaks)
    early = np.ones(n)
    for i in range(1, n):
        prev = rr_s[max(0, i - 9) : i - 1]
        early[i] = rr_s[i - 1] / np.median(prev if len(prev) >= 3 else rr_s)

    def corr_with_template(lo: float, hi: float) -> np.ndarray:
        a, b = int(round(lo * fs)), int(round(hi * fs))
        ok = [i for i in range(n) if r_peaks[i] + a >= 0 and r_peaks[i] + b <= len(ecg_filtered)]
        out = np.full(n, np.nan)
        if len(ok) < 4:
            return out
        seg = {i: ecg_filtered[r_peaks[i] + a : r_peaks[i] + b] for i in ok}
        base = [seg[i] for i in ok if early[i] >= 0.85]
        template = np.median(np.asarray(base if len(base) >= 4 else list(seg.values())), axis=0)
        for i in ok:
            out[i] = np.corrcoef(seg[i], template)[0, 1]
        return out

    return early, corr_with_template(-0.10, 0.15), corr_with_template(-0.25, -0.06)


def detect_p_wave_features(
    ecg_filtered: np.ndarray,
    r_peaks: np.ndarray,
    rr_s: np.ndarray,
    fs: float,
) -> PWaveInfo:
    """
    Phát hiện sóng P bằng nhịp mẫu trung vị (ensemble median template) để tăng SNR ~sqrt(M),
    cửa sổ tìm kiếm thích nghi theo RR:
      - Nhánh 1 ("peak"): sóng P dương tách biệt rõ trong cửa sổ W_P (dùng prominence + MAD SNR).
      - Nhánh 2 ("shoulder"): sóng P nằm trên sườn xuống sóng T (P-on-T) khi nhịp nhanh
        (dùng độ cong âm -d²/dt² trên template để nhận diện nhịp nhanh xoang).
    """
    empty = PWaveInfo(
        present=False, mode="absent", pr_ms=0.0, amp_ratio=0.0,
        snr=0.0, p_consistency=0.0, p_peak_indices=np.array([], dtype=int),
    )
    if len(r_peaks) < 3 or len(rr_s) < 2:
        return empty

    med_rr = float(np.median(rr_s))
    win_lo_s = max(-0.24, -0.44 * med_rr)
    win_hi_s = -0.055
    if win_hi_s - win_lo_s < 0.05:
        return empty

    a_all, b_all = int(round(-0.32 * fs)), int(round(0.15 * fs))
    early, _, pc = beat_features(ecg_filtered, r_peaks, rr_s, fs)
    r_p_med = float(np.nanmedian(pc)) if np.isfinite(pc).any() else 0.0

    ok = [i for i in range(len(r_peaks)) if r_peaks[i] + a_all >= 0 and r_peaks[i] + b_all <= len(ecg_filtered)]
    base_idx = [i for i in ok if early[i] >= 0.85]
    if len(base_idx) < 3:
        base_idx = ok
    if len(base_idx) < 3:
        empty.p_consistency = r_p_med
        return empty

    beats = np.asarray([ecg_filtered[r_peaks[i] + a_all : r_peaks[i] + b_all] for i in base_idx])
    tmpl = np.median(beats, axis=0)
    r_pos = -a_all

    # Làm mượt nhẹ nhịp mẫu (LP Butterworth bậc 2 @ 15 Hz) để loại nhiễu cao tần trên sóng P nhỏ
    nyq = 0.5 * fs
    if len(tmpl) > 24 and 15.0 < nyq * 0.9:
        sos_p = sp_signal.butter(2, 15.0 / nyq, btype="lowpass", output="sos")
        tmpl_s = sp_signal.sosfiltfilt(sos_p, tmpl)
    else:
        tmpl_s = tmpl.copy()

    r_amp = float(abs(tmpl[r_pos] - np.median(tmpl))) + 1e-9
    p_a = max(0, r_pos + int(round(win_lo_s * fs)))
    p_b = min(len(tmpl_s) - 1, r_pos + int(round(win_hi_s * fs)))
    if p_b - p_a < 4:
        empty.p_consistency = r_p_med
        return empty

    # Nhánh 1: đỉnh dương tách biệt bằng prominence (có đệm ±40 ms để thấy đáy hai bên)
    pad = int(round(0.04 * fs))
    off = max(0, p_a - pad)
    sl = tmpl_s[off : min(len(tmpl_s), p_b + pad)]
    pks_pos, prop_pos = sp_signal.find_peaks(sl, prominence=0.0)
    best_prom, best_pr = 0.0, 0.0
    for idx_k, pk in enumerate(pks_pos):
        g = off + int(pk)
        if p_a <= g <= p_b:
            prom = float(prop_pos["prominences"][idx_k])
            if prom > best_prom:
                best_prom = prom
                best_pr = (r_pos - g) * 1000.0 / fs

    p_beats = beats[:, p_a:p_b]
    mad = float(np.median(np.abs(p_beats - np.median(p_beats, axis=0)))) + 1e-9
    snr_pos = best_prom / (1.4826 * mad)

    clear_p = (
        (best_prom / r_amp >= 0.035)
        and (snr_pos >= 2.0)
        and (r_p_med >= 0.65)
        and (95.0 <= best_pr <= 230.0)
    )

    # Nhánh 2: vai sóng P nằm trên sườn xuống sóng T (P-on-T shoulder) khi nhịp nhanh
    shoulder_p = False
    sh_amp, sh_pr = 0.0, 0.0
    if not clear_p and med_rr < 0.58 and r_p_med >= 0.75:
        sh_a = max(0, r_pos + int(round(max(-0.20, -0.38 * med_rr) * fs)))
        sh_b = min(len(tmpl_s), r_pos + int(round(-0.095 * fs)))
        pr_lo = max(0, r_pos + int(round(-0.09 * fs)))
        pr_hi = min(len(tmpl_s), r_pos + int(round(-0.045 * fs)))
        if sh_b - sh_a >= 4 and pr_hi > pr_lo:
            d2 = -np.gradient(np.gradient(tmpl_s))
            pr_trough = float(np.min(tmpl_s[pr_lo:pr_hi]))
            sh_pk = sh_a + int(np.argmax(d2[sh_a:sh_b]))
            sh_amp = float(tmpl_s[sh_pk] - pr_trough) / r_amp
            sh_d2 = float(d2[sh_pk]) / (float(np.std(d2[p_a:p_b])) + 1e-9)
            sh_pr = (r_pos - sh_pk) * 1000.0 / fs
            shoulder_p = (sh_amp >= 0.08) and (sh_d2 >= 1.2) and (110.0 <= sh_pr <= 200.0)

    present = bool(clear_p or shoulder_p)
    mode = "peak" if clear_p else ("shoulder" if shoulder_p else "absent")
    pr_ms = float(best_pr if clear_p else (sh_pr if shoulder_p else best_pr))
    amp_ratio = float((best_prom / r_amp) if clear_p else (sh_amp if shoulder_p else best_prom / r_amp))

    # Định vị chỉ số mẫu sóng P trên từng nhịp hợp lệ để hiển thị lên GUI
    p_indices: List[int] = []
    if present:
        pr_samp = int(round((pr_ms / 1000.0) * fs))
        rad = max(2, int(round(0.025 * fs)))
        for r in r_peaks:
            c = int(r) - pr_samp
            lo = max(0, c - rad)
            hi = min(len(ecg_filtered), c + rad + 1)
            if lo < hi and c >= 0:
                if mode == "peak":
                    p_indices.append(lo + int(np.argmax(ecg_filtered[lo:hi])))
                else:
                    p_indices.append(c)

    return PWaveInfo(
        present=present,
        mode=mode,
        pr_ms=pr_ms,
        amp_ratio=amp_ratio,
        snr=float(snr_pos),
        p_consistency=r_p_med,
        p_peak_indices=np.asarray(p_indices, dtype=int),
    )


def classify_ecg_pathology(
    r_peaks: np.ndarray,
    rr_s: np.ndarray,
    qrs_widths_ms: np.ndarray,
    ecg_filtered: np.ndarray,
    fs: float,
    p_wave: Optional[PWaveInfo] = None,
) -> Tuple[str, str, str, str, List[int]]:
    """
    Rule-based DSP arrhythmia classifier covering 5 clinical categories:
      1. NSR  - Nhịp xoang bình thường (Normal Sinus Rhythm)
      2. BRADY / TACHY - Nhịp chậm (<60 BPM) / Nhịp nhanh (>100 BPM)
      3. PVC  - Ngoại tâm thu thất (Premature Ventricular Contraction)
      4. AFIB - Rung nhĩ (Atrial Fibrillation)
      5. PAC  - Ngoại tâm thu nhĩ (Premature Atrial Contraction)
    """
    if len(r_peaks) < 3 or len(rr_s) < 2:
        return (
            "UNKNOWN",
            "Không đủ dữ liệu phân loại",
            "warning",
            "Số lượng đỉnh R phát hiện được quá ít (< 3 nhịp). Hãy kiểm tra lại tần số lấy mẫu (fs) hoặc file đầu vào.",
            [],
        )

    # Kiểm tra chất lượng tín hiệu trước khi chẩn đoán
    similarity = beat_similarity(ecg_filtered, r_peaks, fs)
    if similarity is not None and similarity < 0.90:
        return (
            "NOISY",
            "Tín hiệu quá nhiễu, không đủ tin cậy",
            "warning",
            (
                f"Hình dạng các nhịp không giống nhau (tương quan {similarity:.2f} < 0.90). "
                "Hãy kiểm tra điện cực, tần số lấy mẫu hoặc đo lại."
            ),
            [],
        )

    med_rr = float(np.median(rr_s))
    bpm_mean = 60.0 / (float(np.mean(rr_s)) + 1e-9)
    cv_rr = float(np.std(rr_s) / (np.mean(rr_s) + 1e-9))
    rmssd_ms = float(np.sqrt(np.mean(np.diff(rr_s) ** 2)) * 1000.0) if len(rr_s) >= 2 else 0.0
    pnn50 = float(np.mean(np.abs(np.diff(rr_s)) > 0.050) * 100.0) if len(rr_s) >= 2 else 0.0
    med_qrs = float(np.median(qrs_widths_ms))

    # Detect premature beats (RR_prev < 0.82 * median_RR)
    pvc_indices: List[int] = []
    pac_indices: List[int] = []
    for i in range(1, len(r_peaks)):
        rr_prev = rr_s[i - 1]
        rr_next = rr_s[i] if i < len(rr_s) else med_rr
        is_early = rr_prev < 0.82 * med_rr
        has_pause = rr_next > 1.12 * med_rr
        is_wide_qrs = (qrs_widths_ms[i] > 122.0) or (qrs_widths_ms[i] > 1.28 * med_qrs)

        # Also check morphological dissimilarity vs median beat
        if is_early and is_wide_qrs:
            pvc_indices.append(i)
        elif is_wide_qrs and has_pause:
            pvc_indices.append(i)
        elif is_early and not is_wide_qrs:
            pac_indices.append(i)

    # Compute f-wave spectral ratio (4-10 Hz vs 1-40 Hz) for AFib support
    freqs, mag = compute_fft_spectrum(ecg_filtered, fs)
    f_band = (freqs >= 4.0) & (freqs <= 10.0)
    tot_band = (freqs >= 1.0) & (freqs <= 40.0)
    f_ratio = float(np.sum(mag[f_band] ** 2) / (np.sum(mag[tot_band] ** 2) + 1e-12))

    # Decision priority:
    # 1. PVC: premature wide QRS beats (often with compensatory pause) when rhythm isn't totally chaotic AFib
    # PVC phải rộng rõ rệt so với nhịp hẹp của chính bản ghi (bách phân vị 25, vẫn đúng khi nhịp đôi)
    # và đến sớm hơn khoảng nghỉ ngay sau nó.
    narrow_qrs = float(np.percentile(qrs_widths_ms, 25))
    paired = [
        i for i in range(1, len(r_peaks) - 1)
        if qrs_widths_ms[i] >= max(90.0, 1.35 * narrow_qrs) and rr_s[i - 1] < 0.85 * rr_s[i]
    ]
    if len(paired) >= 2:
        pvc_indices = paired

    early, qrs_c, p_c = beat_features(ecg_filtered, r_peaks, rr_s, fs)
    odd = [i for i in range(1, len(r_peaks)) if early[i] < 0.85 and qrs_c[i] < 0.75]
    # Sóng P lặp lại giống nhau trước mỗi nhịp thì không phải rung nhĩ
    p_consistency = float(np.nanmedian(p_c)) if np.isfinite(p_c).any() else 0.0
    p_absent = p_consistency < 0.60

    # PVC trên nền rung nhĩ: bỏ các khoảng RR sát PVC, nếu phần còn lại vẫn loạn thì báo AFib.
    # Chỉ xét nền rung nhĩ khi PVC thưa (<= 10% số nhịp); PVC dày thì phần RR còn lại không đáng tin.
    if 2 <= len(paired) <= 0.10 * len(r_peaks):
        keep = np.ones(len(rr_s), dtype=bool)
        for i in paired:
            keep[i - 1 : i + 1] = False
        rest = rr_s[keep]
        both = keep[1:] & keep[:-1]
        steps = np.abs(np.diff(rr_s))[both]
        if len(rest) >= 12 and len(steps) >= 8:
            rest_cv = float(np.std(rest) / np.mean(rest))
            rest_pnn50 = float(np.mean(steps > 0.050) * 100.0)
            if rest_cv > 0.16 and rest_pnn50 > 50.0 and p_absent:
                return (
                    "AFIB",
                    "Rung nhĩ (AFib), có ngoại tâm thu thất",
                    "danger",
                    (
                        f"Sau khi loại {len(paired)} nhịp PVC, khoảng RR còn lại vẫn không đều "
                        f"(CV_RR = {rest_cv*100:.1f}%, pNN50 = {rest_pnn50:.1f}%)."
                    ),
                    paired,  # chỉ đánh dấu nhịp PVC
                )

    pvc_indices = sorted(set(pvc_indices) | set(odd))

    # Giữ luật cũ cho trường hợp PVC đơn lẻ; bỏ điều kiện pNN50 khi đã có từ 2 nhịp PVC điển hình.
    if len(paired) >= 2 or len(odd) >= 2 or (len(pvc_indices) >= 1 and pnn50 < 65.0):
        return (
            "PVC",
            "Ngoại tâm thu thất (PVC)",
            "warning",
            (
                f"Phát hiện {len(pvc_indices)} nhịp đến sớm có phức bộ QRS giãn rộng "
                f"(rộng hơn {np.max(qrs_widths_ms[pvc_indices]) / max(med_qrs, 1.0):.1f} lần nhịp điển hình) "
                f"kèm khoảng nghỉ bù phía sau."
            ),
            pvc_indices,
        )

    # 2. AFib: persistently irregular RR across the whole recording (high CV_RR, RMSSD & pNN50)
    if cv_rr > 0.16 and rmssd_ms > 85.0 and pnn50 > 50.0 and p_absent:
        return (
            "AFIB",
            "Rung nhĩ (Atrial Fibrillation - AFib)",
            "danger",
            (
                f"Khoảng RR biến thiên rất mạnh và không theo quy luật "
                f"(CV_RR = {cv_rr*100:.1f}%, RMSSD = {rmssd_ms:.1f} ms, pNN50 = {pnn50:.1f}%), "
                f"tỷ lệ năng lượng dải 4–10 Hz = {f_ratio*100:.1f}% (tham khảo)."
            ),
            [],  # AFib là bất thường của cả chuỗi RR, không của riêng nhịp nào
        )

    if p_wave is None:
        p_wave = detect_p_wave_features(ecg_filtered, r_peaks, rr_s, fs)

    # 3. PAC: premature narrow QRS beats
    if len(pac_indices) >= 1 and cv_rr > 0.08:
        early_pc = p_c[pac_indices]
        if np.isfinite(early_pc).any():
            p_note = (
                f"tương quan sóng P nhịp sớm r_P = {float(np.nanmedian(early_pc)):.2f} "
                f"(nhịp nền r_P = {p_consistency:.2f})"
            )
        else:
            p_note = f"tương quan sóng P nền r_P = {p_consistency:.2f}"
        return (
            "PAC",
            "Ngoại tâm thu nhĩ (PAC / APB)",
            "warning",
            (
                f"Phát hiện {len(pac_indices)} nhịp đến sớm bất thường (RR ngắn hơn 82% trung vị) "
                f"nhưng phức bộ QRS không giãn rộng, gợi ý ngoại tâm thu nhĩ ({p_note})."
            ),
            pac_indices,
        )

    # 4. Bradycardia / Tachycardia với kiểm định sóng P (phân biệt nguồn gốc xoang vs SVT)
    if bpm_mean < 60.0:
        if p_wave.present:
            return (
                "BRADY",
                "Nhịp chậm xoang (Sinus Bradycardia)",
                "warning",
                (
                    f"Nhịp tim trung bình {bpm_mean:.1f} BPM (< 60 BPM), khoảng RR kéo dài "
                    f"({med_rr:.2f} s), CV_RR = {cv_rr*100:.1f}%. Đã xác nhận có sóng P dương trước mỗi QRS "
                    f"(PR ≈ {p_wave.pr_ms:.0f} ms, A_P/A_R = {p_wave.amp_ratio*100:.1f}%, r_P = {p_wave.p_consistency:.2f})."
                ),
                [],
            )
        return (
            "BRADY",
            "Nhịp chậm không rõ sóng P (nghi suy nút xoang / bộ nối)",
            "warning",
            (
                f"Nhịp tim trung bình {bpm_mean:.1f} BPM (< 60 BPM), khoảng RR kéo dài "
                f"({med_rr:.2f} s), CV_RR = {cv_rr*100:.1f}%. Không phát hiện sóng P xoang dương rõ trước QRS "
                f"(r_P = {p_wave.p_consistency:.2f})."
            ),
            [],
        )

    if bpm_mean > 100.0:
        if p_wave.present:
            mode_txt = "vai P-trên-T" if p_wave.mode == "shoulder" else "sóng P tách biệt"
            return (
                "TACHY",
                "Nhịp nhanh xoang (Sinus Tachycardia)",
                "warning",
                (
                    f"Nhịp tim trung bình {bpm_mean:.1f} BPM (> 100 BPM), khoảng RR rút ngắn "
                    f"({med_rr:.2f} s), CV_RR = {cv_rr*100:.1f}%. Đã xác nhận có sóng P dương trước mỗi QRS "
                    f"({mode_txt}, PR ≈ {p_wave.pr_ms:.0f} ms, A_P/A_R = {p_wave.amp_ratio*100:.1f}%, r_P = {p_wave.p_consistency:.2f})."
                ),
                [],
            )
        if bpm_mean > 155.0:
            return (
                "TACHY",
                "Nhịp nhanh (> 150 BPM — nghi P chồng T / SVT)",
                "danger",
                (
                    f"Nhịp tim trung bình {bpm_mean:.1f} BPM (> 155 BPM), khoảng RR rất ngắn ({med_rr:.2f} s). "
                    f"Không tách được sóng P dương riêng biệt (có thể bị che lấp trong sóng T hoặc là SVT; r_P = {p_wave.p_consistency:.2f})."
                ),
                [],
            )
        return (
            "TACHY",
            "Nhịp nhanh trên thất (nghi SVT / SVTA)",
            "danger",
            (
                f"Nhịp tim trung bình {bpm_mean:.1f} BPM (> 100 BPM), khoảng RR rút ngắn ({med_rr:.2f} s), "
                f"CV_RR = {cv_rr*100:.1f}%. Không phát hiện sóng P xoang dương trước QRS "
                f"(r_P = {p_wave.p_consistency:.2f}, SNR_P = {p_wave.snr:.1f})."
            ),
            [],
        )

    # 5. Normal Sinus Rhythm
    p_info = (
        f"Sóng P xoang đều (PR ≈ {p_wave.pr_ms:.0f} ms, A_P/A_R = {p_wave.amp_ratio*100:.1f}%, r_P = {p_wave.p_consistency:.2f})."
        if p_wave.present
        else f"Độ lặp lại tiền tâm thu r_P = {p_wave.p_consistency:.2f}."
    )
    return (
        "NSR",
        "Nhịp xoang bình thường (Normal Sinus Rhythm)",
        "normal",
        (
            f"Nhịp tim ổn định {bpm_mean:.1f} BPM (trong ngưỡng 60–100 BPM), "
            f"khoảng RR đều (CV_RR = {cv_rr*100:.1f}%, RMSSD = {rmssd_ms:.1f} ms), "
            f"không phát hiện nhịp đến sớm. {p_info}"
        ),
        [],
    )


def run_full_analysis(
    raw_signal: np.ndarray,
    fs: float,
    cfg: Optional[FilterConfig] = None,
    annotations: Optional[np.ndarray] = None,
) -> ECGAnalysisResult:
    """Execute complete PC DSP pipeline on an ECG recording."""
    if cfg is None:
        cfg = FilterConfig()

    raw_signal = np.asarray(raw_signal, dtype=np.float64)
    finite = np.isfinite(raw_signal)
    if not finite.all():  # nội suy các mẫu NaN/Inf, nếu không toàn bộ bộ lọc thành NaN
        if not finite.any():
            raise ValueError("Tín hiệu không có mẫu hợp lệ.")
        idx = np.arange(len(raw_signal))
        raw_signal = np.interp(idx, idx[finite], raw_signal[finite])

    filtered = denoise_ecg(raw_signal, fs, cfg, zero_phase=True)
    r_peaks = detect_r_peaks_pan_tompkins(filtered, fs)
    n_artifacts = 0
    if len(r_peaks) >= 5:  # loại "đỉnh" có biên độ bất thường (chạm điện cực, xung nhiễu)
        amp = np.abs(filtered[r_peaks] - np.median(filtered))
        keep = amp <= 3.5 * np.median(amp)
        n_artifacts = int((~keep).sum())
        r_peaks = r_peaks[keep]
    rr_s = np.diff(r_peaks) / fs if len(r_peaks) >= 2 else np.array([], dtype=np.float64)

    if len(rr_s) > 0:
        inst_bpm = 60.0 / (rr_s + 1e-9)
        bpm_mean = float(60.0 / (np.mean(rr_s) + 1e-9))  # cùng công thức với luật phân loại
        bpm_min = float(np.min(inst_bpm))
        bpm_max = float(np.max(inst_bpm))
        sdnn_ms = float(np.std(rr_s) * 1000.0)
        rmssd_ms = float(np.sqrt(np.mean(np.diff(rr_s) ** 2)) * 1000.0) if len(rr_s) >= 2 else 0.0
        pnn50_pct = float(np.mean(np.abs(np.diff(rr_s)) > 0.050) * 100.0) if len(rr_s) >= 2 else 0.0
    else:
        bpm_mean = bpm_min = bpm_max = sdnn_ms = rmssd_ms = pnn50_pct = 0.0

    qrs_widths = estimate_qrs_widths_ms(filtered, r_peaks, fs) if len(r_peaks) > 0 else np.array([0.0])
    qrs_med = float(np.median(measure_qrs_duration_ms(filtered, r_peaks, fs))) if len(r_peaks) > 0 else 0.0

    freqs, mag_raw = compute_fft_spectrum(raw_signal, fs)
    _, mag_filt = compute_fft_spectrum(filtered, fs)
    snr_db = estimate_snr_improvement_db(raw_signal, filtered)

    p_wave = detect_p_wave_features(filtered, r_peaks, rr_s, fs)
    code, label, severity, explanation, abnormal_beats = classify_ecg_pathology(
        r_peaks, rr_s, qrs_widths, filtered, fs, p_wave=p_wave
    )

    # Chỉ đánh dấu thêm khi bản ghi đã được kết luận là PVC: không làm đổi chẩn đoán.
    if code == "PVC":
        extra_beats = find_early_odd_beats(filtered, r_peaks, rr_s, abnormal_beats, fs)
        abnormal_beats = sorted(set(abnormal_beats) | set(extra_beats))
        # Câu giải thích đếm đúng số nhịp được đánh dấu, tách nhịp rộng và không rộng
        narrow_ref = float(np.percentile(qrs_widths, 25))
        med_w = float(np.median(qrs_widths))
        limit = min(max(90.0, 1.35 * narrow_ref), 1.28 * med_w, 122.0)
        n_wide = int(sum(qrs_widths[i] >= limit for i in abnormal_beats))
        explanation = (
            f"Đánh dấu {len(abnormal_beats)} nhịp nghi ngoại tâm thu thất: {n_wide} nhịp có QRS giãn rộng, "
            f"{len(abnormal_beats) - n_wide} nhịp QRS không rộng nhưng đến sớm và khác hình dạng."
        )

    if n_artifacts:
        explanation += (
            f" Cảnh báo: đã bỏ qua {n_artifacts} xung biên độ bất thường; "
            "tín hiệu nhiễu nên kết quả kém tin cậy."
        )

    ann_metrics = None
    if annotations is not None and len(annotations) > 0:
        ann_metrics = evaluate_against_annotations(r_peaks, annotations, fs)

    return ECGAnalysisResult(
        fs=fs,
        raw_signal=np.asarray(raw_signal, dtype=np.float64),
        filtered_signal=filtered,
        r_peaks=r_peaks,
        rr_intervals_s=rr_s,
        bpm_mean=bpm_mean,
        bpm_min=bpm_min,
        bpm_max=bpm_max,
        sdnn_ms=sdnn_ms,
        rmssd_ms=rmssd_ms,
        pnn50_pct=pnn50_pct,
        qrs_width_ms=qrs_med,
        qrs_widths_per_beat=qrs_widths,
        fft_freqs=freqs,
        fft_mag_raw=mag_raw,
        fft_mag_filtered=mag_filt,
        snr_estimate_db=snr_db,
        diagnosis_code=code,
        diagnosis_label=label,
        severity=severity,
        explanation=explanation,
        abnormal_beat_indices=abnormal_beats,
        metrics_vs_ann=ann_metrics,
        p_wave=p_wave,
    )