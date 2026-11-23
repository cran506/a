"""
================================================================================
模块 2.1：多源异构压力信号的数字滤波与预处理 (对应报告第 2.1 节 / 教材第 2 章)
文件名：mod_ch2_filtering.py
功能：
  1. 模拟 1000 Hz 采样下含 9 柱塞泵 225 Hz 流量脉动、高斯白噪声及随机 +5 MPa 尖峰野值
     的液压系统阶跃压力信号（固定防伪随机种子 SEED = 795）；
  2. 封装级联滤波器 CascadeSignalFilter（5 点中值滤波 + 二阶 50 Hz 巴特沃斯低通滤波），
     采用因果滤波器 lfilter 严格模拟实时控制回路中的在线信号处理与相位滞后特征；
  3. 定量评估信噪比提升 (ΔSNR)、野值抑制率及阶跃因果相位延迟 (ms)。
================================================================================
"""

import numpy as np
from scipy import signal
import matplotlib.pyplot as plt
from config_0795 import SEED, FIGURES_DIR, set_global_seed, ensure_directories


class CascadeSignalFilter:
    """
    工业液压多源传感器信号级联清洗器：
      - 第一级：中值滤波 (Median Filter)，非线性消除随机电磁干扰尖峰野值且不模糊阶跃跳变沿；
      - 第二级：二阶巴特沃斯低通滤波 (Butterworth LPF)，线性衰减 225 Hz 柱塞泵脉动与高频白噪声。
    """
    def __init__(self, fs: float = 1000.0, median_kernel: int = 5,
                 cutoff_hz: float = 50.0, butter_order: int = 2):
        self.fs = fs
        self.median_kernel = median_kernel
        self.cutoff_hz = cutoff_hz
        self.butter_order = butter_order
        nyq = 0.5 * fs
        self.b, self.a = signal.butter(butter_order, cutoff_hz / nyq, btype="low")

    def filter_signal(self, raw_data: np.ndarray):
        """执行中值 -> 巴特沃斯因果级联滤波，返回中间结果与最终清洗结果。"""
        med_cleaned = signal.medfilt(raw_data, kernel_size=self.median_kernel)
        final_cleaned = signal.lfilter(self.b, self.a, med_cleaned)
        return med_cleaned, final_cleaned


class PressureSignalPreprocessor:
    """第 2.1 节压力信号仿真、级联滤波与量化评估实验封装类。"""
    def __init__(self, seed: int = SEED):
        self.seed = seed
        self.fs = 1000.0
        self.dt = 1.0 / self.fs
        self.duration = 0.10
        self.filter = CascadeSignalFilter(
            fs=self.fs, median_kernel=5, cutoff_hz=50.0, butter_order=2
        )

    @staticmethod
    def _snr_db(clean: np.ndarray, noisy: np.ndarray) -> float:
        sig_power = float(np.mean(clean ** 2))
        noise_power = float(np.mean((noisy - clean) ** 2))
        return float(10.0 * np.log10(sig_power / max(noise_power, 1e-12)))

    def run(self, save_fig: bool = True):
        set_global_seed(self.seed)
        ensure_directories()

        t = np.arange(0.0, self.duration, self.dt)
        p_true = np.where(t >= 0.02, 10.0, 0.0)

        # 合成工业现场复合干扰：225 Hz 9 柱塞泵脉动 + 高斯白噪声 + 3 个随机 +5 MPa 脉冲野值
        p_ripple = 0.5 * np.sin(2.0 * np.pi * 225.0 * t)
        p_noise = np.random.normal(0.0, 0.2, size=len(t))
        p_raw = p_true + p_ripple + p_noise

        spike_indices = np.sort(np.random.choice(np.arange(5, len(t) - 5), size=3, replace=False))
        p_raw[spike_indices] += 5.0

        # 执行级联滤波
        p_med, p_clean = self.filter.filter_signal(p_raw)

        # 量化指标统计（稳态区间 t >= 0.04 s 消除初始阶跃过渡影响）
        steady = t >= 0.04
        snr_raw_db = self._snr_db(p_true[steady], p_raw[steady])
        snr_clean_db = self._snr_db(p_true[steady], p_clean[steady])
        rmse_raw_mpa = float(np.sqrt(np.mean((p_raw[steady] - p_true[steady]) ** 2)))
        rmse_clean_mpa = float(np.sqrt(np.mean((p_clean[steady] - p_true[steady]) ** 2)))
        max_spike_raw = float(np.max(np.abs(p_raw[spike_indices] - p_true[spike_indices])))
        max_spike_med = float(np.max(np.abs(p_med[spike_indices] - p_true[spike_indices])))

        # 计算阶跃达到 50% 幅值 (5.0 MPa) 处的因果滤波相位滞后
        idx_half = int(np.argmax(p_clean >= 5.0))
        if idx_half > 0 and p_clean[idx_half] > p_clean[idx_half - 1]:
            frac = (5.0 - p_clean[idx_half - 1]) / (p_clean[idx_half] - p_clean[idx_half - 1])
            t_half = t[idx_half - 1] + frac * self.dt
        else:
            t_half = t[idx_half]
        phase_lag_ms = float((t_half - 0.02) * 1000.0)

        # 计算 225 Hz 泵脉动理论衰减量 (dB)
        _, h_resp = signal.freqz(self.filter.b, self.filter.a, worN=[225.0], fs=self.fs)
        ripple_atten_db = float(-20.0 * np.log10(max(abs(h_resp[0]), 1e-12)))

        fig_path = FIGURES_DIR / "fig_ch2_filtering.png"
        if save_fig:
            self._plot(t, p_true, p_raw, p_med, p_clean, spike_indices, phase_lag_ms, fig_path)

        metrics = {
            "seed": self.seed,
            "fs_hz": self.fs,
            "pump_ripple_hz": 225.0,
            "cutoff_hz": self.filter.cutoff_hz,
            "spike_times_s": [round(float(t[i]), 4) for i in spike_indices],
            "snr_raw_db": round(snr_raw_db, 2),
            "snr_clean_db": round(snr_clean_db, 2),
            "snr_gain_db": round(snr_clean_db - snr_raw_db, 2),
            "steady_rmse_raw_mpa": round(rmse_raw_mpa, 4),
            "steady_rmse_clean_mpa": round(rmse_clean_mpa, 4),
            "max_spike_err_raw_mpa": round(max_spike_raw, 3),
            "max_spike_err_after_med_mpa": round(max_spike_med, 3),
            "ripple_attenuation_225hz_db": round(ripple_atten_db, 2),
            "step_50pct_phase_lag_ms": round(phase_lag_ms, 2),
            "figure_path": str(fig_path),
        }
        return metrics

    def _plot(self, t, p_true, p_raw, p_med, p_clean, spike_indices, phase_lag_ms, fig_path):
        fig, axs = plt.subplots(1, 2, figsize=(13.6, 5.2))
        fig.patch.set_facecolor("white")
        fig.suptitle(
            f"第 2.1 节 多源异构液压压力信号级联滤波清洗结果 (SEED={self.seed}, fs=1000 Hz)",
            fontsize=12.5, fontweight="bold", y=0.97, color="#1a1a1a"
        )

        # 子图 (a)：全时段清洗效果对比
        ax = axs[0]
        ax.plot(t, p_raw, color="#94a3b8", lw=1.0, alpha=0.85, label="原始带噪观测信号（泵脉动 + 白噪声 + 尖峰野值）")
        ax.plot(t, p_med, color="#f59e0b", lw=1.2, ls="--", alpha=0.85, label="一级 5 点中值滤波输出（剔除野值）")
        ax.plot(t, p_true, color="#111827", lw=1.6, ls=":", label="真实阶跃压力信号（0 → 10 MPa）")
        ax.plot(t, p_clean, color="#dc2626", lw=2.2, label="二级级联滤波输出（50 Hz 二阶巴特沃斯低通）")
        ax.scatter(t[spike_indices], p_raw[spike_indices], color="#7c3aed", s=45, zorder=5,
                   label="随机电磁尖峰野值 (+5 MPa)")
        ax.set_title("(a) 全时段多源干扰信号级联清洗对比", fontsize=10.5, fontweight="bold", pad=6)
        ax.set_xlabel("采样时间 t (s)", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("腔室压力 P (MPa)", fontsize=9.5, fontweight="bold")
        ax.set_xlim(0.0, 0.10)
        ax.set_ylim(-1.8, 17.5)
        ax.grid(True, ls=":", alpha=0.55)
        ax.legend(loc="lower right", fontsize=8.0, framealpha=0.94)

        # 子图 (b)：阶跃跳变沿局部放大（揭示因果滤波相位滞后）
        ax2 = axs[1]
        mask = (t >= 0.015) & (t <= 0.045)
        ax2.plot(t[mask] * 1000.0, p_raw[mask], color="#94a3b8", lw=1.0, alpha=0.8, label="原始观测信号")
        ax2.plot(t[mask] * 1000.0, p_true[mask], color="#111827", lw=1.8, ls=":", label="真实阶跃基准")
        ax2.plot(t[mask] * 1000.0, p_clean[mask], color="#dc2626", lw=2.3, label="级联因果滤波输出")
        ax2.axhline(5.0, color="#64748b", ls="--", lw=1.0, alpha=0.7)
        ax2.axvline(20.0, color="#111827", ls="--", lw=1.0, alpha=0.5)
        ax2.axvline(20.0 + phase_lag_ms, color="#dc2626", ls="--", lw=1.0, alpha=0.6)
        ax2.annotate(
            f"因果滤波相位滞后\nΔt ≈ {phase_lag_ms:.2f} ms (50% 阶跃处)",
            xy=(20.0 + phase_lag_ms, 5.0), xytext=(27.5, 3.0),
            fontsize=8.6, color="#991b1b",
            bbox=dict(boxstyle="round,pad=0.35", fc="#fef2f2", ec="#ef4444", alpha=0.95),
            arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.2)
        )
        ax2.set_title("(b) 阶跃跳变瞬态局部放大（因果相位延迟分析）", fontsize=10.5, fontweight="bold", pad=6)
        ax2.set_xlabel("采样时间 t (ms)", fontsize=9.5, fontweight="bold")
        ax2.set_ylabel("腔室压力 P (MPa)", fontsize=9.5, fontweight="bold")
        ax2.set_xlim(15.0, 45.0)
        ax2.set_ylim(-1.0, 12.5)
        ax2.grid(True, ls=":", alpha=0.55)
        ax2.legend(loc="lower right", fontsize=8.2, framealpha=0.94)

        plt.subplots_adjust(left=0.065, right=0.975, top=0.87, bottom=0.12, wspace=0.20)
        fig.savefig(fig_path, dpi=220)
        plt.close(fig)


if __name__ == "__main__":
    from config_0795 import configure_matplotlib
    configure_matplotlib(non_interactive=True)
    res = PressureSignalPreprocessor().run()
    from console_cn import print_result
    print_result("ch2_filtering", res)
