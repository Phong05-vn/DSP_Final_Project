"""
CustomTkinter + Matplotlib Desktop GUI for ECG Denoising, Pan-Tompkins R-Peak Detection,
5-Class Arrhythmia Classification, and STM32F411RE Hardware-in-the-Loop Comparison.
"""

from __future__ import annotations

import os
import tkinter as tk
from tkinter import filedialog, messagebox
from typing import Optional

import customtkinter as ctk
import matplotlib
import numpy as np

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from app.data_loader import ECGData, load_ecg_file
from app.dsp_pipeline import ECGAnalysisResult, FilterConfig, run_full_analysis
from app.stm32_bridge import (
    STM32HILResult,
    list_serial_ports,
    run_stm32_uart_hil,
    simulate_stm32_float32_hil,
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

CATEGORY_LABELS = {
    "00_data_mau": "0. Data mẫu & Nhiễu",
    "01_nhip_binh_thuong_NSR": "1. Bình thường (NSR)",
    "02_nhip_cham_nhanh_BRADY_TACHY": "2. Chậm / Nhanh (BRADY/TACHY)",
    "03_ngoai_tam_thu_that_PVC": "3. Ngoại tâm thu thất (PVC)",
    "04_rung_nhi_AFIB": "4. Rung nhĩ (AFib)",
    "05_ngoai_tam_thu_nhi_PAC": "5. Ngoại tâm thu nhĩ (PAC)",
}


class ECGAnalyzerApp(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        ctk.set_appearance_mode("Light")
        ctk.set_default_color_theme("blue")

        self.title("ECG DSP Analyzer — Phân tích Điện tim & STM32F411RE HIL")
        self.geometry("1280x820")
        self.minsize(1040, 700)

        self.current_data: Optional[ECGData] = None
        self.current_result: Optional[ECGAnalysisResult] = None
        self.current_stm32: Optional[STM32HILResult] = None

        self._category_map: dict[str, str] = {}
        self._build_layout()
        self._refresh_sample_list()
        self._refresh_com_ports()

        # Auto-load first available sample if present
        first_path = self._get_current_selected_path()
        if first_path and os.path.exists(first_path):
            self._load_and_analyze(first_path)

    def _build_layout(self) -> None:
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # ================= LEFT SIDEBAR =================
        sidebar = ctk.CTkFrame(self, width=270, corner_radius=0)
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)

        # File status info at bottom of sidebar
        self.status_lbl = ctk.CTkLabel(
            sidebar,
            text="Sẵn sàng. Hãy mở file ECG.",
            font=ctk.CTkFont(size=11),
            text_color="gray",
            wraplength=235,
            justify="left",
        )
        self.status_lbl.pack(padx=16, pady=(4, 12), anchor="w", side="bottom")

        title_lbl = ctk.CTkLabel(
            sidebar,
            text="ECG DSP Analyzer",
            font=ctk.CTkFont(size=20, weight="bold"),
        )
        title_lbl.pack(padx=16, pady=(18, 2), anchor="w")

        sub_lbl = ctk.CTkLabel(
            sidebar,
            text="Lập trình DSP · STM32F411RE",
            font=ctk.CTkFont(size=12),
            text_color="gray",
        )
        sub_lbl.pack(padx=16, pady=(0, 14), anchor="w")

        # File open button
        ctk.CTkButton(
            sidebar,
            text="Mở file ECG (.csv / .mat / .txt)",
            height=36,
            command=self._on_open_file,
        ).pack(padx=16, pady=(0, 8), fill="x")

        # Quick category & sample selector
        ctk.CTkLabel(sidebar, text="Chọn nhóm bệnh / dữ liệu:", font=ctk.CTkFont(size=12)).pack(
            padx=16, pady=(2, 2), anchor="w"
        )
        self.cat_var = ctk.StringVar(value="(Chưa có nhóm)")
        self.cat_menu = ctk.CTkOptionMenu(
            sidebar,
            variable=self.cat_var,
            values=["(Chưa có nhóm)"],
            command=self._on_select_category,
        )
        self.cat_menu.pack(padx=16, pady=(0, 6), fill="x")

        ctk.CTkLabel(sidebar, text="Chọn file trong nhóm:", font=ctk.CTkFont(size=12)).pack(
            padx=16, pady=(0, 2), anchor="w"
        )
        self.sample_var = ctk.StringVar(value="(Chưa có file mẫu)")
        self.sample_menu = ctk.CTkOptionMenu(
            sidebar,
            variable=self.sample_var,
            values=["(Chưa có file mẫu)"],
            command=self._on_select_sample,
        )
        self.sample_menu.pack(padx=16, pady=(0, 8), fill="x")

        # Sampling rate override
        fs_frame = ctk.CTkFrame(sidebar, fg_color="transparent")
        fs_frame.pack(padx=16, pady=(0, 10), fill="x")
        ctk.CTkLabel(fs_frame, text="Tần số lấy mẫu fs (Hz):", font=ctk.CTkFont(size=12)).pack(side="left")
        self.fs_entry = ctk.CTkEntry(fs_frame, width=75, justify="center")
        self.fs_entry.insert(0, "360")
        self.fs_entry.pack(side="right")

        # Filter toggles
        filter_box = ctk.CTkFrame(sidebar)
        filter_box.pack(padx=16, pady=(0, 12), fill="x")
        ctk.CTkLabel(
            filter_box,
            text="Cấu hình bộ lọc DSP (3 tầng)",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).pack(padx=10, pady=(8, 4), anchor="w")

        self.var_hp = ctk.BooleanVar(value=True)
        self.var_notch = ctk.BooleanVar(value=True)
        self.var_notch_freq = ctk.StringVar(value="50 Hz (VN)")
        self.var_lp = ctk.BooleanVar(value=True)
        self.var_show_raw = ctk.BooleanVar(value=True)
        self.var_show_p = ctk.BooleanVar(value=True)

        ctk.CTkCheckBox(filter_box, text="High-pass 0.5 Hz (Baseline)", variable=self.var_hp, command=self._rerun_pc).pack(
            padx=10, pady=3, anchor="w"
        )
        notch_row = ctk.CTkFrame(filter_box, fg_color="transparent")
        notch_row.pack(padx=10, pady=3, fill="x")
        ctk.CTkCheckBox(notch_row, text="Notch", variable=self.var_notch, width=72, command=self._rerun_pc).pack(
            side="left"
        )
        ctk.CTkOptionMenu(
            notch_row,
            variable=self.var_notch_freq,
            values=["50 Hz (VN)", "60 Hz (MIT/US)"],
            width=125,
            height=24,
            command=lambda _v: self._rerun_pc(),
        ).pack(side="right")
        ctk.CTkCheckBox(filter_box, text="Low-pass 40 Hz (EMG)", variable=self.var_lp, command=self._rerun_pc).pack(
            padx=10, pady=3, anchor="w"
        )
        ctk.CTkCheckBox(filter_box, text="Hiển thị tín hiệu nhiễu gốc", variable=self.var_show_raw, command=self._update_plots).pack(
            padx=10, pady=3, anchor="w"
        )
        ctk.CTkCheckBox(filter_box, text="Đánh dấu sóng P (xoang)", variable=self.var_show_p, command=self._update_plots).pack(
            padx=10, pady=(3, 8), anchor="w"
        )

        # Action button: PC
        ctk.CTkButton(
            sidebar,
            text="Chạy phân tích trên PC",
            height=34,
            fg_color="#1f6aa5",
            command=self._rerun_pc,
        ).pack(padx=16, pady=(0, 10), fill="x")

        # STM32 HIL section
        stm_box = ctk.CTkFrame(sidebar)
        stm_box.pack(padx=16, pady=(0, 12), fill="x")
        ctk.CTkLabel(
            stm_box,
            text="STM32F411RE HIL (UART)",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).pack(padx=10, pady=(8, 4), anchor="w")

        port_row = ctk.CTkFrame(stm_box, fg_color="transparent")
        port_row.pack(padx=10, pady=(0, 6), fill="x")
        self.com_var = ctk.StringVar(value="Mô phỏng Float32")
        self.com_menu = ctk.CTkOptionMenu(port_row, variable=self.com_var, values=["Mô phỏng Float32"], width=155)
        self.com_menu.pack(side="left", fill="x", expand=True)
        ctk.CTkButton(port_row, text="↻", width=32, command=self._refresh_com_ports).pack(side="right", padx=(6, 0))

        ctk.CTkButton(
            stm_box,
            text="Chạy & So sánh với STM32",
            height=32,
            fg_color="#2e7d32",
            hover_color="#1b5e20",
            command=self._on_run_stm32,
        ).pack(padx=10, pady=(0, 10), fill="x")

        # Export button
        ctk.CTkButton(
            sidebar,
            text="Lưu biểu đồ PNG (300 DPI)",
            height=34,
            fg_color="#455a64",
            hover_color="#37474f",
            command=self._on_export_png,
        ).pack(padx=16, pady=(0, 10), fill="x")

        # ================= MAIN CONTENT =================
        main = ctk.CTkFrame(self, fg_color="transparent")
        main.grid(row=0, column=1, sticky="nsew", padx=14, pady=12)
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(1, weight=1)

        # Top KPI Cards
        kpi_frame = ctk.CTkFrame(main, fg_color="transparent")
        kpi_frame.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        kpi_frame.grid_columnconfigure((0, 1, 2, 3), weight=1)

        self.card_diag, self.lbl_diag = self._make_kpi_card(kpi_frame, "CHẨN ĐOÁN BỆNH LÝ", "—", col=0)
        _, self.lbl_bpm = self._make_kpi_card(kpi_frame, "NHỊP TIM & KHOẢNG RR", "—", col=1)
        _, self.lbl_hrv = self._make_kpi_card(kpi_frame, "HRV · QRS · SÓNG P", "—", col=2)
        _, self.lbl_stm = self._make_kpi_card(kpi_frame, "ĐỐI CHIẾU STM32F411RE", "Chưa chạy HIL", col=3)

        # Matplotlib Figure Container
        plot_frame = ctk.CTkFrame(main)
        plot_frame.grid(row=1, column=0, sticky="nsew")
        plot_frame.grid_rowconfigure(0, weight=1)
        plot_frame.grid_columnconfigure(0, weight=1)

        self.fig = Figure(figsize=(9.5, 5.8), dpi=100)
        self.ax_ecg = self.fig.add_subplot(2, 1, 1)
        self.ax_fft = self.fig.add_subplot(2, 1, 2)
        self.fig.subplots_adjust(left=0.07, right=0.98, top=0.93, bottom=0.10, hspace=0.38)

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew", padx=6, pady=(6, 0))

        toolbar_frame = tk.Frame(plot_frame)
        toolbar_frame.grid(row=1, column=0, sticky="ew", padx=6, pady=(0, 6))
        self.toolbar = NavigationToolbar2Tk(self.canvas, toolbar_frame)
        self.toolbar.update()

        # Bottom Explanation / Clinical Notes Box
        note_frame = ctk.CTkFrame(main)
        note_frame.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        self.lbl_explain = ctk.CTkLabel(
            note_frame,
            text="Giải thích đặc trưng DSP & Chẩn đoán sẽ hiển thị tại đây sau khi phân tích.",
            font=ctk.CTkFont(size=12),
            justify="left",
            wraplength=920,
        )
        self.lbl_explain.pack(padx=12, pady=8, anchor="w")
        # tự xuống dòng theo bề rộng khung (đúng cả khi Windows phóng to 125–200%)
        note_frame.bind(
            "<Configure>",
            lambda e: self.lbl_explain.configure(
                wraplength=max(200, int(note_frame._reverse_widget_scaling(e.width)) - 40)
            ),
        )

    def _make_kpi_card(self, parent, title: str, value: str, col: int):
        card = ctk.CTkFrame(parent)
        card.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 6, 0))
        ctk.CTkLabel(card, text=title, font=ctk.CTkFont(size=11, weight="bold"), text_color="gray").pack(
            padx=12, pady=(8, 2), anchor="w"
        )
        val_lbl = ctk.CTkLabel(
            card,
            text=value,
            font=ctk.CTkFont(size=14, weight="bold"),
            wraplength=220,
            justify="left",
        )
        val_lbl.pack(padx=12, pady=(0, 8), anchor="w")
        return card, val_lbl

    def _get_categories(self) -> dict[str, str]:
        """Return mapping {display_label: folder_abs_path} for organized subfolders in data/."""
        cats: dict[str, str] = {}
        if not os.path.isdir(DATA_DIR):
            return cats
        subdirs = sorted(
            d for d in os.listdir(DATA_DIR)
            if os.path.isdir(os.path.join(DATA_DIR, d)) and d.lower() != "dev" and not d.startswith(".")
        )
        for d in subdirs:
            label = CATEGORY_LABELS.get(d, d)
            cats[label] = os.path.join(DATA_DIR, d)
        # Also include root data/ if there are loose files
        root_files = [
            f for f in os.listdir(DATA_DIR)
            if os.path.isfile(os.path.join(DATA_DIR, f))
            and f.lower().endswith((".csv", ".mat", ".txt"))
            and not f.lower().endswith("_ann.csv")
        ]
        if root_files or not cats:
            cats["Thư mục data/ gốc"] = DATA_DIR
        return cats

    def _get_sample_files(self, folder: Optional[str] = None):
        target = folder or self._category_map.get(self.cat_var.get(), DATA_DIR)
        if not os.path.isdir(target):
            return []
        return sorted(
            f
            for f in os.listdir(target)
            if os.path.isfile(os.path.join(target, f))
            and f.lower().endswith((".csv", ".mat", ".txt"))
            and not f.lower().endswith(("_ann.csv", "_beats.txt"))
        )

    def _get_current_selected_path(self) -> Optional[str]:
        folder = self._category_map.get(self.cat_var.get(), DATA_DIR)
        fname = self.sample_var.get()
        if not fname or fname.startswith("("):
            return None
        return os.path.join(folder, fname)

    def _refresh_sample_list(self) -> None:
        self._category_map = self._get_categories()
        if self._category_map:
            labels = list(self._category_map.keys())
            self.cat_menu.configure(values=labels)
            if self.cat_var.get() not in self._category_map:
                self.cat_var.set(labels[0])
            self._populate_files_for_current_cat()
        else:
            self.cat_menu.configure(values=["(Chưa có nhóm)"])
            self.sample_menu.configure(values=["(Chưa có file mẫu)"])

    def _populate_files_for_current_cat(self) -> None:
        folder = self._category_map.get(self.cat_var.get(), DATA_DIR)
        files = self._get_sample_files(folder)
        if files:
            self.sample_menu.configure(values=files)
            self.sample_var.set(files[0])
        else:
            self.sample_menu.configure(values=["(Chưa có file mẫu)"])
            self.sample_var.set("(Chưa có file mẫu)")

    def _on_select_category(self, _cat_label: str) -> None:
        self._populate_files_for_current_cat()
        full = self._get_current_selected_path()
        if full and os.path.exists(full):
            self._load_and_analyze(full)

    def _refresh_com_ports(self) -> None:
        ports = ["Mô phỏng Float32"] + list_serial_ports()
        self.com_menu.configure(values=ports)
        if self.com_var.get() not in ports:
            self.com_var.set(ports[0])

    def _get_filter_config(self) -> FilterConfig:
        notch_hz = 60.0 if self.var_notch_freq.get().startswith("60") else 50.0
        return FilterConfig(
            enable_highpass=self.var_hp.get(),
            enable_notch=self.var_notch.get(),
            notch_hz=notch_hz,
            enable_lowpass=self.var_lp.get(),
        )

    def _on_open_file(self) -> None:
        init_dir = self._category_map.get(self.cat_var.get(), DATA_DIR)
        if not os.path.isdir(init_dir):
            init_dir = PROJECT_ROOT
        path = filedialog.askopenfilename(
            title="Chọn file dữ liệu ECG",
            initialdir=init_dir,
            filetypes=[("ECG Data", "*.csv *.mat *.txt"), ("All Files", "*.*")],
        )
        if path:
            self._load_and_analyze(path)

    def _on_select_sample(self, filename: str) -> None:
        if filename.startswith("("):
            return
        folder = self._category_map.get(self.cat_var.get(), DATA_DIR)
        full = os.path.join(folder, filename)
        if os.path.exists(full):
            self._load_and_analyze(full)

    def _load_and_analyze(self, filepath: str) -> None:
        # Mỗi file mới bắt đầu từ 360 Hz, không lấy fs của file trước.
        # File 1 cột có fs khác: sửa ô fs rồi bấm "Chạy phân tích trên PC".
        try:
            data = load_ecg_file(filepath, default_fs=360.0)
        except Exception as exc:
            messagebox.showerror("Lỗi đọc file", str(exc))
            return

        self.current_data = data
        self.current_stm32 = None
        self.fs_entry.delete(0, "end")
        self.fs_entry.insert(0, f"{data.fs:g}")
        warn = "\n⚠ File không ghi fs. Hãy kiểm tra ô fs." if data.fs_assumed else ""
        self.status_lbl.configure(text=f"File: {data.source_name}\n{data.note}{warn}")
        self._rerun_pc()

    def _rerun_pc(self) -> None:
        if self.current_data is None:
            return
        try:
            fs = float(self.fs_entry.get().strip())
            if fs <= 10:
                raise ValueError
        except ValueError:
            messagebox.showwarning("Thông số không hợp lệ", "Tần số lấy mẫu fs phải > 10 Hz.")
            return

        cfg = self._get_filter_config()
        try:
            self.current_result = run_full_analysis(
                self.current_data.signal,
                fs=fs,
                cfg=cfg,
                annotations=self.current_data.annotations,
            )
        except Exception as exc:
            messagebox.showerror("Lỗi phân tích", str(exc))
            return
        self.current_stm32 = None
        self.lbl_stm.configure(text="Chưa chạy HIL", text_color="gray")
        self._update_cards()
        self._update_plots()

    def _on_run_stm32(self) -> None:
        if self.current_data is None or self.current_result is None:
            messagebox.showinfo("Chưa có dữ liệu", "Hãy mở một file ECG trước khi gửi xuống STM32.")
            return

        selected = self.com_var.get()
        res = self.current_result
        cfg = self._get_filter_config()

        try:
            if selected == "Mô phỏng Float32":
                hil = simulate_stm32_float32_hil(
                    res.raw_signal, res.fs, cfg, res.filtered_signal, res.r_peaks
                )
            else:
                hil = run_stm32_uart_hil(
                    selected, res.raw_signal, res.fs, cfg, res.filtered_signal, res.r_peaks
                )
        except Exception as exc:
            messagebox.showerror("Lỗi giao tiếp STM32", str(exc))
            return

        self.current_stm32 = hil
        tag = "STM32 UART" if hil.mode == "STM32_UART" else "Mô phỏng"
        timing = f"{hil.exec_time_ms:.2f} ms" if hil.exec_time_ms is not None else "không đo thời gian"
        self.lbl_stm.configure(
            text=f"{tag}: {timing}\nKhớp R: {hil.r_peak_match_pct:.1f}% · RMSE {hil.rmse_vs_pc:.4f}",
            text_color="#2e7d32",
        )
        status_msg = hil.status_message
        if hil.mode == "STM32_UART" and cfg.enable_notch and abs(cfg.notch_hz - 50.0) > 0.1:
            status_msg += " (Lưu ý: Notch trong Flash STM32 cố định 50 Hz.)"
        self.status_lbl.configure(text=status_msg)
        self._update_plots()

    def _update_cards(self) -> None:
        res = self.current_result
        if res is None:
            return

        color_map = {"normal": "#2e7d32", "warning": "#e65100", "danger": "#c62828"}
        diag_color = color_map.get(res.severity, "#1f6aa5")
        self.lbl_diag.configure(text=res.diagnosis_label, text_color=diag_color)

        med_rr = float(np.median(res.rr_intervals_s)) if len(res.rr_intervals_s) else 0.0
        self.lbl_bpm.configure(
            text=f"{res.bpm_mean:.1f} BPM\nRR = {med_rr:.2f} s ({len(res.r_peaks)} đỉnh R)"
        )
        if res.p_wave and res.p_wave.present:
            p_txt = f"PR ≈ {res.p_wave.pr_ms:.0f} ms (r_P={res.p_wave.p_consistency:.2f})"
        elif res.p_wave:
            p_txt = f"Không rõ sóng P (r_P={res.p_wave.p_consistency:.2f})"
        else:
            p_txt = "—"
        self.lbl_hrv.configure(
            text=f"RMSSD: {res.rmssd_ms:.1f} ms · QRS ≈ {res.qrs_width_ms:.0f} ms\n{p_txt}"
        )

        extra = ""
        if res.metrics_vs_ann:
            m = res.metrics_vs_ann
            extra = (
                f"\nĐánh giá đỉnh R so với nhãn chuẩn: "
                f"Sensitivity = {m['Sensitivity_%']:.2f}%, PPV = {m['PPV_%']:.2f}%, F1 = {m['F1_%']:.2f}% "
                f"(TP={m['TP']}, FP={m['FP']}, FN={m['FN']})"
            )
        self.lbl_explain.configure(text=f"Phân tích DSP: {res.explanation}{extra}")

    def _update_plots(self) -> None:
        res = self.current_result
        if res is None:
            return

        t = np.arange(len(res.filtered_signal)) / res.fs
        # Limit default view to first 10 seconds for crisp ECG readability (user can zoom/pan all)
        max_view_s = min(10.0, t[-1]) if len(t) else 10.0

        # --- Subplot 1: Time-domain ECG ---
        self.ax_ecg.clear()
        if self.var_show_raw.get():
            raw_centered = res.raw_signal - np.mean(res.raw_signal)
            self.ax_ecg.plot(t, raw_centered, color="#90a4ae", lw=0.8, alpha=0.55, label="ECG nhiễu gốc")

        self.ax_ecg.plot(t, res.filtered_signal, color="#1565c0", lw=1.25, label="ECG sau lọc (PC)")

        if self.current_stm32 is not None:
            lbl = "ECG sau lọc (STM32 UART)" if self.current_stm32.mode == "STM32_UART" else "ECG sau lọc (STM32 Float32 Sim)"
            self.ax_ecg.plot(t, self.current_stm32.filtered_signal, color="#2e7d32", lw=1.0, ls="--", alpha=0.85, label=lbl)

        if self.var_show_p.get() and res.p_wave is not None and res.p_wave.present and len(res.p_wave.p_peak_indices) > 0:
            p_idx = res.p_wave.p_peak_indices
            self.ax_ecg.scatter(
                t[p_idx],
                res.filtered_signal[p_idx],
                color="#7b1fa2",
                marker="d",
                s=22,
                zorder=5,
                label=f"Sóng P (PR≈{res.p_wave.pr_ms:.0f} ms)",
            )

        if len(res.r_peaks) > 0:
            abn_set = set(res.abnormal_beat_indices)
            normal_pks = [res.r_peaks[i] for i in range(len(res.r_peaks)) if i not in abn_set]
            abn_pks = [res.r_peaks[i] for i in range(len(res.r_peaks)) if i in abn_set]

            if normal_pks:
                self.ax_ecg.scatter(
                    t[normal_pks],
                    res.filtered_signal[normal_pks],
                    color="#d32f2f",
                    s=28,
                    zorder=5,
                    label="Đỉnh R",
                )
            if abn_pks:
                self.ax_ecg.scatter(
                    t[abn_pks],
                    res.filtered_signal[abn_pks],
                    color="#ef6c00",
                    marker="^",
                    s=50,
                    zorder=6,
                    label="Nhịp bất thường",
                )

        self.ax_ecg.set_xlim(0, max_view_s)
        view = t <= max_view_s
        shown = [res.filtered_signal[view]]
        if self.var_show_raw.get():
            shown.append(raw_centered[view])
        lo, hi = min(float(v.min()) for v in shown), max(float(v.max()) for v in shown)
        margin = 0.1 * (hi - lo) or 1.0
        self.ax_ecg.set_ylim(lo - margin, hi + margin)
        self.ax_ecg.set_title(
            f"Tín hiệu ECG miền thời gian — {self.current_data.source_name if self.current_data else ''} ({res.diagnosis_label})",
            fontsize=10,
            fontweight="bold",
        )
        self.ax_ecg.set_xlabel("Thời gian (s)", fontsize=9)
        self.ax_ecg.set_ylabel("Biên độ (mV / ADC)", fontsize=9)
        self.ax_ecg.grid(True, linestyle=":", alpha=0.6)
        self.ax_ecg.legend(loc="upper right", fontsize=8, ncol=2)

        # --- Subplot 2: FFT Spectrum ---
        self.ax_fft.clear()
        f_mask = res.fft_freqs <= min(65.0, res.fs / 2.0)
        self.ax_fft.plot(
            res.fft_freqs[f_mask],
            res.fft_mag_raw[f_mask],
            color="#90a4ae",
            lw=0.9,
            alpha=0.7,
            label="Phổ FFT trước lọc",
        )
        notch_hz = 60.0 if self.var_notch_freq.get().startswith("60") else 50.0
        self.ax_fft.plot(
            res.fft_freqs[f_mask],
            res.fft_mag_filtered[f_mask],
            color="#1565c0",
            lw=1.25,
            label=f"Phổ FFT sau lọc (0.5–40 Hz, Notch {notch_hz:.0f} Hz)",
        )
        self.ax_fft.axvline(notch_hz, color="#c62828", ls="--", lw=0.8, alpha=0.6, label=f"Nhiễu lưới {notch_hz:.0f} Hz")
        self.ax_fft.set_title("Phổ biên độ FFT trước và sau khử nhiễu", fontsize=10, fontweight="bold")
        self.ax_fft.set_xlabel("Tần số (Hz)", fontsize=9)
        self.ax_fft.set_ylabel("Biên độ phổ", fontsize=9)
        self.ax_fft.grid(True, linestyle=":", alpha=0.6)
        self.ax_fft.legend(loc="upper right", fontsize=8)

        self.canvas.draw_idle()

    def _on_export_png(self) -> None:
        if self.current_result is None:
            messagebox.showinfo("Chưa có đồ thị", "Hãy phân tích một file ECG trước khi xuất ảnh.")
            return
        os.makedirs(RESULTS_DIR, exist_ok=True)
        default_name = "ecg_report_plot.png"
        if self.current_data:
            stem = os.path.splitext(self.current_data.source_name)[0]
            default_name = f"{stem}_{self.current_result.diagnosis_code}.png"
        save_path = filedialog.asksaveasfilename(
            title="Lưu biểu đồ PNG chất lượng cao cho báo cáo",
            initialdir=RESULTS_DIR,
            initialfile=default_name,
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png")],
        )
        if save_path:
            self.fig.savefig(save_path, dpi=300, bbox_inches="tight")
            messagebox.showinfo("Đã lưu thành công", f"Đã lưu hình 300 DPI tại:\n{save_path}")


def main() -> None:
    app = ECGAnalyzerApp()
    app.mainloop()


if __name__ == "__main__":
    main()