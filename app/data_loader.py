"""Flexible ECG file loader supporting .csv, .txt, and .mat formats."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.io import loadmat


@dataclass
class ECGData:
    signal: np.ndarray
    fs: float
    source_name: str
    annotations: Optional[np.ndarray] = None
    note: str = ""
    fs_assumed: bool = False  # file không chứa fs, đang dùng giá trị mặc định


def _try_load_companion_annotations(filepath: str) -> Optional[np.ndarray]:
    """Load *_ann.csv if present next to a MIT-BIH style CSV file."""
    base, _ = os.path.splitext(filepath)
    ann_path = f"{base}_ann.csv"
    if os.path.exists(ann_path):
        try:
            ann = np.loadtxt(ann_path, delimiter=",")
            ann = np.atleast_1d(ann).astype(int)
            return ann
        except Exception:
            return None
    return None


def load_ecg_file(filepath: str, default_fs: float = 360.0) -> ECGData:
    """
    Load an ECG signal from .csv, .txt, or .mat.

    Supported formats:
    - 1-column CSV/TXT (e.g., MIT-BIH 118e00.csv, fs = 360 Hz)
    - 2-column CSV/TXT (time, voltage) -> auto-estimates fs from time column
    - Multi-column CSV with header containing 'ecg'/'mlii'/'signal'/'val'
    - MATLAB .mat (e.g., PhysioNet Challenge A00027_AtrialPremature.mat, fs = 300 Hz)
    """
    ext = os.path.splitext(filepath)[1].lower()
    name = os.path.basename(filepath)

    if ext == ".mat":
        mat = loadmat(filepath)
        # Pick the first numeric 1D/2D array that isn't MATLAB metadata
        sig = None
        fs = default_fs
        fs_found = False
        for k in ("fs", "Fs", "FS", "sampling_rate"):
            if k in mat:
                try:
                    fs = float(np.squeeze(mat[k]))
                    fs_found = True
                except Exception:
                    pass
        for k, v in mat.items():
            if k.startswith("__"):
                continue
            arr = np.asarray(v)
            if np.issubdtype(arr.dtype, np.number) and arr.size > 50:
                sig = arr.astype(np.float64).ravel()
                # PhysioNet 2017 Challenge .mat files are typically 300 Hz
                if "val" in mat and fs == default_fs and name.startswith("A"):
                    fs = 300.0
                break
        if sig is None:
            raise ValueError(f"Không tìm thấy mảng tín hiệu ECG trong file {name}")
        return ECGData(
            signal=sig,
            fs=fs,
            source_name=name,
            note=f"Tải từ file MATLAB (.mat), {len(sig)} mẫu @ {fs:.0f} Hz",
            fs_assumed=not fs_found,
        )

    if ext in (".csv", ".txt"):
        # Inspect first line to see if there is a header
        with open(filepath, "r", encoding="utf-8-sig", errors="ignore") as f:
            first_line = f.readline().strip()

        has_header = False
        header_cols = []
        if first_line:
            parts = [p.strip() for p in first_line.replace(";", ",").split(",")]
            try:
                [float(p) for p in parts if p]
            except ValueError:
                has_header = True
                header_cols = [p.lower() for p in parts]

        delimiter = ";" if (";" in first_line and "," not in first_line) else ","
        if delimiter not in first_line and "\t" in first_line:
            delimiter = "\t"
        elif delimiter not in first_line:
            delimiter = None  # whitespace

        data = np.loadtxt(
            filepath,
            delimiter=delimiter,
            skiprows=1 if has_header else 0,
            dtype=np.float64,
        )

        fs = default_fs
        note = ""
        if data.ndim == 1:
            sig = data
            note = f"CSV 1 cột, {len(sig)} mẫu @ {fs:.0f} Hz"
        else:
            rows, cols = data.shape
            if cols == 2:
                col0, col1 = data[:, 0], data[:, 1]
                diffs = np.diff(col0)
                # Check if col0 is monotonic time in seconds or milliseconds
                if np.all(diffs > 0) and np.std(diffs) / (np.mean(diffs) + 1e-12) < 0.05:
                    dt = float(np.median(diffs))
                    if dt > 0.5:  # likely milliseconds or sample index
                        if abs(dt - 1.0) > 1e-3:
                            fs = round(1000.0 / dt, 2)
                    elif dt > 1e-5:
                        fs = round(1.0 / dt, 2)
                    sig = col1
                    note = f"CSV 2 cột (thời gian, biên độ), {len(sig)} mẫu @ {fs:.1f} Hz"
                else:
                    sig = col1
                    note = f"CSV 2 cột, lấy cột 2, {len(sig)} mẫu @ {fs:.0f} Hz"
            elif cols > 20:
                # Row-based beat dataset (e.g., ECG5000): concatenate first 10 beats or pick row 0
                sig = data[0, :-1]
                fs = 125.0
                note = f"Dataset dạng hàng ({rows}x{cols}), hiển thị nhịp đầu tiên @ {fs:.0f} Hz"
            else:
                # Pick column matching ECG keywords, otherwise column 1
                chosen = 1 if cols > 1 else 0
                for idx, cname in enumerate(header_cols):
                    if any(k in cname for k in ("ecg", "mlii", "signal", "lead", "val")):
                        chosen = idx
                        break
                sig = data[:, chosen]
                if "time" in header_cols[0] if header_cols else False:
                    dt = float(np.median(np.diff(data[:, 0])))
                    if 1e-5 < dt < 0.5:
                        fs = round(1.0 / dt, 2)
                note = f"CSV {cols} cột (cột #{chosen + 1}), {len(sig)} mẫu @ {fs:.1f} Hz"

        ann = _try_load_companion_annotations(filepath)
        timed = data.ndim == 2 and (data.shape[1] == 2 or bool(header_cols and "time" in header_cols[0]))
        return ECGData(signal=sig, fs=fs, source_name=name, annotations=ann, note=note, fs_assumed=not timed)

    raise ValueError(f"Định dạng file không hỗ trợ: {ext}. Hãy dùng .csv, .txt hoặc .mat.")
