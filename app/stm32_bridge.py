"""
Cầu nối Hardware-in-the-Loop với NUCLEO-F411RE (UART 115200), và bản mô phỏng trên PC.

Giao thức: xem đầu file stm32_firmware/main.c.
Bản mô phỏng dùng cùng hệ số lọc (float32) và bản Python của ecg_detect.c.
Mô phỏng KHÔNG đo được thời gian thực thi của vi điều khiển.
Firmware chạy ở 360 Hz: tín hiệu fs khác được lấy mẫu lại trên PC trước khi gửi.
"""

from __future__ import annotations

import struct
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import List, Optional

import numpy as np
from scipy import signal as sp_signal

from app.dsp_pipeline import FilterConfig

try:
    import serial
    import serial.tools.list_ports
except ImportError:  # pragma: no cover
    serial = None

FS_STM = 360
CHUNK = 512


@dataclass
class STM32HILResult:
    mode: str  # "STM32_UART" | "STM32_SIM_F32"
    filtered_signal: np.ndarray
    r_peaks: np.ndarray
    exec_time_ms: Optional[float]  # None khi mô phỏng
    rmse_vs_pc: float
    r_peak_match_pct: float
    status_message: str


def design_stm32_sections(cfg: Optional[FilterConfig] = None):
    """Các khối SOS (HP, LP, Notch, bandpass dò QRS) ở 360 Hz."""
    cfg = cfg or FilterConfig()
    nyq = FS_STM / 2
    hp = sp_signal.butter(2, cfg.highpass_hz / nyq, "highpass", output="sos")
    lp = sp_signal.butter(4, cfg.lowpass_hz / nyq, "lowpass", output="sos")
    notch = sp_signal.tf2sos(*sp_signal.iirnotch(50.0, cfg.notch_q, fs=FS_STM))
    bp = sp_signal.butter(2, [5 / nyq, 15 / nyq], "bandpass", output="sos")
    return hp, lp, notch, bp


class StreamDetector:
    """Bản Python của stm32_firmware/ecg_detect.c (giữ hai bên giống nhau)."""

    MWI, REFRAC, SEARCH, LEARN, MAXLEARN = 54, 79, 72, 720, 16

    def __init__(self) -> None:
        bp = design_stm32_sections()[3].astype(np.float32)
        self.sos = [(s[0], s[1], s[2], -s[4], -s[5]) for s in bp]
        zero = np.float32(0)
        self.z = [[zero, zero], [zero, zero]]
        self.prev_bp = self.prev_mwi = zero
        self.sq = np.zeros(self.MWI, dtype=np.float32)
        self.hist: List[float] = []
        self.cand = self.missed = None
        self.cand_at = 0
        self.learn: list = []
        self.learned = False
        self.spki = self.npki = 0.0
        self.peaks: List[int] = []
        self.rr: List[int] = []

    def _threshold(self) -> float:
        return self.npki + 0.25 * (self.spki - self.npki)

    def _emit(self, r: int) -> None:
        if self.peaks:
            if r < self.peaks[-1] + self.REFRAC:
                return
            self.rr = (self.rr + [r - self.peaks[-1]])[-8:]
        self.peaks.append(r)
        self.missed = None

    def _judge(self, c) -> None:
        val, r = c
        if val >= self._threshold():
            self.spki = 0.125 * min(val, 3.0 * self.spki) + 0.875 * self.spki
            self._emit(r)
        else:
            self.npki = 0.125 * val + 0.875 * self.npki
            if self.missed is None or val > self.missed[0]:
                self.missed = c

    def _finish_learning(self) -> None:
        self.learned = True
        if not self.learn:
            return
        v = sorted(c[0] for c in self.learn)
        self.spki, self.npki = v[(3 * (len(v) - 1)) // 4], 0.0
        for c in self.learn:
            self._judge(c)

    def _close(self) -> None:
        c, self.cand = self.cand, None
        if self.learned:
            self._judge(c)
        elif len(self.learn) < self.MAXLEARN:
            self.learn.append(c)

    def push(self, x: np.float32) -> None:
        n = len(self.hist)
        self.hist.append(float(x))
        y = x
        for s, (b0, b1, b2, a1, a2) in enumerate(self.sos):
            z = self.z[s]
            o = b0 * y + z[0]
            z[0] = b1 * y + a1 * o + z[1]
            z[1] = b2 * y + a2 * o
            y = o
        diff = y - self.prev_bp
        self.prev_bp = y
        self.sq[n % self.MWI] = diff * diff
        mwi = np.float32(self.sq.sum()) / np.float32(self.MWI)
        if mwi > self.prev_mwi and (self.cand is None or mwi > self.cand[0]):
            lo = max(0, n - self.SEARCH)
            window = self.hist[lo : n + 1]
            top, bottom = max(window), min(window)
            pick = bottom if abs(bottom) > 1.25 * abs(top) else top
            self.cand = (float(mwi), lo + window.index(pick))
            self.cand_at = n
        self.prev_mwi = mwi
        if self.cand is not None and n - self.cand_at >= self.REFRAC:
            self._close()
        if not self.learned and n + 1 >= self.LEARN:
            self._finish_learning()
        if self.missed is not None and len(self.rr) >= 2:
            if n - self.peaks[-1] > 1.66 * sum(self.rr) / len(self.rr):
                if self.missed[0] >= 0.5 * self._threshold():
                    self._emit(self.missed[1])
                self.missed = None
        if self.learned and self.peaks and n - self.peaks[-1] > 3 * FS_STM and n % FS_STM == 0:
            self.spki *= 0.5

    def flush(self) -> None:
        if self.cand is not None:
            self._close()
        if not self.learned:
            self._finish_learning()


def _prepare(raw: np.ndarray, fs: float) -> np.ndarray:
    """Nội suy NaN, đưa về 360 Hz, trừ trung bình, ép float32."""
    x = np.asarray(raw, dtype=np.float64)
    ok = np.isfinite(x)
    if not ok.all():
        idx = np.arange(len(x))
        x = np.interp(idx, idx[ok], x[ok])
    if abs(fs - FS_STM) > 0.01:
        frac = Fraction(FS_STM / fs).limit_denominator(1000)
        x = sp_signal.resample_poly(x, frac.numerator, frac.denominator, padtype="line")
    return (x - x.mean()).astype(np.float32)


def _result(mode, y, peaks, fs, exec_ms, pc_filtered, pc_r_peaks, message) -> STM32HILResult:
    """Đưa kết quả 360 Hz về thang thời gian gốc rồi so với PC (bù trễ của lọc nhân quả)."""
    y = np.asarray(y, dtype=np.float64)
    peaks = np.asarray(peaks, dtype=np.float64)
    n = len(pc_filtered)
    if abs(fs - FS_STM) > 0.01:
        y = np.interp(np.arange(n) / fs, np.arange(len(y)) / FS_STM, y)
        peaks = peaks * fs / FS_STM
    y = y[:n]
    peaks = np.clip(np.round(peaks).astype(int), 0, n - 1)
    max_lag = min(int(0.08 * fs), len(y) // 4)
    rmse = min(
        float(np.sqrt(np.mean((y[lag:] - pc_filtered[: len(y) - lag]) ** 2))) for lag in range(max_lag + 1)
    )
    return STM32HILResult(mode, y, peaks, exec_ms, rmse, _compute_match_pct(peaks, pc_r_peaks, fs), message)


def list_serial_ports() -> List[str]:
    """Return available COM ports (highlighting ST-LINK Virtual COM Port if found)."""
    if serial is None:
        return []
    ports = []
    for p in serial.tools.list_ports.comports():
        label = f"{p.device} ({p.description})" if p.description else p.device
        ports.append(label)
    return ports


def _compute_match_pct(stm_peaks: np.ndarray, pc_peaks: np.ndarray, fs: float) -> float:
    if len(pc_peaks) == 0:
        return 100.0 if len(stm_peaks) == 0 else 0.0
    tol = int(round(0.080 * fs))
    matched = 0
    for p in pc_peaks:
        if len(stm_peaks) > 0 and np.min(np.abs(stm_peaks - p)) <= tol:
            matched += 1
    return (matched / len(pc_peaks)) * 100.0


def simulate_stm32_float32_hil(raw_signal, fs, cfg: FilterConfig, pc_filtered, pc_r_peaks) -> STM32HILResult:
    """Mô phỏng firmware trên PC (không có số đo thời gian)."""
    y = _prepare(raw_signal, fs)
    hp, lp, notch, _ = design_stm32_sections(cfg)
    for enabled, sos in ((cfg.enable_highpass, hp), (cfg.enable_lowpass, lp), (cfg.enable_notch, notch)):
        if enabled:
            y = sp_signal.sosfilt(sos.astype(np.float32), y).astype(np.float32)
    det = StreamDetector()
    for v in y:
        det.push(v)
    det.flush()
    return _result("STM32_SIM_F32", y, det.peaks, fs, None, pc_filtered, pc_r_peaks,
                   "Mô phỏng thuật toán firmware trên PC (chưa chạy trên kit, không đo thời gian).")


def _read_exact(ser, size: int) -> bytes:
    data = ser.read(size)
    if len(data) < size:
        raise TimeoutError("STM32 không phản hồi đủ dữ liệu. Kiểm tra đã nạp firmware mới (giao thức ECG2) chưa.")
    return data


def run_stm32_uart_hil(port_name, raw_signal, fs, cfg: FilterConfig, pc_filtered, pc_r_peaks,
                       baudrate: int = 115200, timeout_s: float = 3.0) -> STM32HILResult:
    """Gửi cả bản ghi xuống kit theo từng khung 512 mẫu."""
    if serial is None:
        raise RuntimeError("Thiếu thư viện pyserial. Cài bằng: pip install pyserial")
    com_port = port_name.split()[0].strip()
    x = _prepare(raw_signal, fs)
    base = (1 if cfg.enable_highpass else 0) | (2 if cfg.enable_lowpass else 0) | (4 if cfg.enable_notch else 0)
    chunks, peaks, total_us = [], [], 0
    with serial.Serial(com_port, baudrate=baudrate, timeout=timeout_s) as ser:
        ser.reset_input_buffer()
        ser.reset_output_buffer()
        time.sleep(0.05)
        for offset in range(0, len(x), CHUNK):
            chunk = x[offset : offset + CHUNK]
            flags = base | (0x40 if offset == 0 else 0) | (0x80 if offset + CHUNK >= len(x) else 0)
            ser.write(struct.pack("<4sHB", b"ECG2", len(chunk), flags) + chunk.astype("<f4").tobytes())
            ser.flush()
            magic, n_out, exec_us = struct.unpack("<4sHI", _read_exact(ser, 10))
            if magic != b"RES2" or n_out != len(chunk):
                raise ValueError(f"Gói phản hồi STM32 không hợp lệ (magic={magic!r}, n={n_out}).")
            chunks.append(np.frombuffer(_read_exact(ser, 4 * n_out), dtype="<f4").copy())
            (n_peaks,) = struct.unpack("<H", _read_exact(ser, 2))
            if n_peaks:
                peaks.extend(np.frombuffer(_read_exact(ser, 4 * n_peaks), dtype="<u4").tolist())
            total_us += exec_us
    return _result("STM32_UART", np.concatenate(chunks), peaks, fs, total_us / 1000.0, pc_filtered, pc_r_peaks,
                   f"Đã xử lý trên STM32F411RE ({com_port}) trong {total_us / 1000.0:.2f} ms.")
