"""
================================================================================
模块 3.1：离散数字 PID 闭环控制与非线性局限性 (对应报告第 3.1 节 / 教材第 5 章)
文件名：mod_ch5_digital_pid.py
功能：
  1. 封装基于后向差分的增量式数字 PID 控制器 (DigitalPID)，内置“先滤波、后增量”的
     不完全微分器 (alpha=0.85)、积分分离与输出硬限幅天然抗饱和机制；
  2. 封装七段式解析 S 型轨迹规划器与 12 位 ADC 量化传感器 (QuantizedSensor)；
  3. 基于第 2.2 节四阶机理内核扩展闭环适配对象 ClosedLoopTwin（含一阶阀动态、油箱补油
     单向阀与 180 kN 时窗工艺重载），开展三组对照实验（保守增益、激进增益、无微分滤波），
     揭示重载压差收窄引起的流量增益 Kq 衰减与定增益 PID 动刚度/稳定性两难权衡。
================================================================================
"""

import math
from dataclasses import dataclass, asdict
import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks
import matplotlib.pyplot as plt
from config_0795 import FIGURES_DIR, ensure_directories
from mod_ch3_digital_twin import HydraulicTwin, DEFAULT_TWIN_CONFIG


def generate_scurve(dist: float = 0.1, t_move: float = 1.0, t_total: float = 1.4, dt: float = 0.001):
    """七段式解析 S 型轨迹规划器（时长比例 0.10/0.15/0.10/0.30/0.10/0.15/0.10）。"""
    steps = int(round(t_total / dt))
    t = np.arange(steps + 1, dtype=float) * dt
    durations = np.array([0.1, 0.15, 0.1, 0.3, 0.1, 0.15, 0.1]) * t_move
    tj, tca = durations[0], durations[1]
    ta = 2.0 * tj + tca
    jerk = dist / (tj * (tj + tca) * (t_move - ta))
    signs = (1, 0, -1, 0, -1, 0, 1)
    r, v, a = (np.zeros_like(t) for _ in range(3))
    start = x0 = v0 = a0 = 0.0
    for dur, sign in zip(durations, signs):
        mask = (t >= start - 1e-12) & (t < start + dur - 1e-12)
        h = t[mask] - start
        j = sign * jerk
        r[mask] = x0 + v0 * h + 0.5 * a0 * h ** 2 + j * h ** 3 / 6.0
        v[mask] = v0 + a0 * h + 0.5 * j * h ** 2
        a[mask] = a0 + j * h
        x0 += v0 * dur + 0.5 * a0 * dur ** 2 + j * dur ** 3 / 6.0
        v0 += a0 * dur + 0.5 * j * dur ** 2
        a0 += j * dur
        start += dur
    hold = t >= t_move - 1e-12
    r[hold], v[hold], a[hold] = dist, 0.0, 0.0
    return t, r, v, a


class QuantizedSensor:
    """12 位 ADC 位移传感器（量程 0~300 mm，LSB = 0.07324 mm）。"""
    def __init__(self, bits: int = 12, span: float = 0.3):
        self.bits = bits
        self.span = span
        self.levels = 2 ** bits
        self.lsb = span / self.levels

    def sample(self, position: float) -> float:
        code = int(np.clip(np.rint(position / self.lsb), 0, self.levels - 1))
        return code * self.lsb


class DigitalPID:
    """增量式数字 PID 控制器（输入单位 m，内部误差单位 cm，输出限幅 ±10 V）。"""
    def __init__(self, kp: float, ki: float, kd: float, ts: float,
                 out_min: float = -10.0, out_max: float = 10.0,
                 alpha: float = 0.85, integral_separation: bool = True):
        self.kp, self.ki, self.kd, self.ts = kp, ki, kd, ts
        self.out_min, self.out_max, self.alpha = out_min, out_max, alpha
        self.integral_separation = integral_separation
        self.reset()

    def reset(self):
        self.e_prev = 0.0
        self.d_filt_prev = 0.0
        self.u_prev = 0.0
        self.last_raw = 0.0
        self.last_d = 0.0
        self.last_i = 0.0

    def update(self, target: float, feedback: float) -> float:
        e = (target - feedback) * 100.0  # m -> cm
        factor = 0.05 if self.integral_separation and abs(e) >= 0.15 else 1.0
        di = self.ki * e * self.ts * factor
        d = self.alpha * self.d_filt_prev + (1.0 - self.alpha) * self.kd / self.ts * (e - self.e_prev)
        self.last_raw = self.u_prev + self.kp * (e - self.e_prev) + di + (d - self.d_filt_prev)
        u = float(min(self.out_max, max(self.out_min, self.last_raw)))
        self.e_prev, self.d_filt_prev, self.u_prev = e, d, u
        self.last_d, self.last_i = d, di
        return u


class ClosedLoopTwin(HydraulicTwin):
    """集成一阶阀动态、补油单向阀与时窗工艺重载的闭环数字孪生体。"""
    def __init__(self, config=None, load_force: float = 180000.0,
                 load_window=(0.35, 0.70), valve_tau: float = 0.0053,
                 rtol: float = 1e-5, load_ramp: float = 0.02,
                 makeup_area: float = 0.001, ambient_pressure: float = 1e5):
        cfg = DEFAULT_TWIN_CONFIG.copy() if config is None else config.copy()
        cfg["xv_max"] = 0.0025
        cfg["x_work"] = cfg["L"] + 1.0
        super().__init__(cfg)
        self.load_force = load_force
        self.load_window = load_window
        self.valve_tau = valve_tau
        self.rtol = rtol
        self.load_ramp = load_ramp
        self.makeup_area = makeup_area
        self.ambient_pressure = ambient_pressure
        self.valve_state = 0.0
        self.active_force = 0.0

    def reset(self, x0=None):
        s = super().reset(x0)
        self.valve_state = 0.0
        self.active_force = 0.0
        return s

    def load_at(self, t: float) -> float:
        start, end = self.load_window
        if not (start - 1e-10 <= t < end - 1e-10):
            return 0.0
        if self.load_ramp == 0.0:
            return self.load_force
        frac = float(np.clip(min((t - start) / self.load_ramp, (end - t) / self.load_ramp, 1.0), 0.0, 1.0))
        return float(self.load_force * 0.5 * (1.0 - np.cos(np.pi * frac)))

    def _dynamics(self, t, x, u):
        xp, vel, p1, p2 = x
        p = self.p
        v1 = p["V0_1"] + p["A1"] * xp
        v2 = p["V0_2"] + p["A2"] * (p["L"] - xp)
        ue = np.sign(u) * max(abs(u) - p["deadzone"], 0.0)
        area = p["Cd"] * p["w"] * abs(ue * p["xv_max"])
        d1, d2 = (p["Ps"] - p1, p["Pr"] - p2) if ue >= 0.0 else (p["Pr"] - p1, p["Ps"] - p2)
        q1 = area * np.sign(d1) * np.sqrt(2.0 / p["rho"] * abs(d1))
        q2 = area * np.sign(d2) * np.sqrt(2.0 / p["rho"] * abs(d2))
        q1 += p["Cd"] * self.makeup_area * np.sqrt(2.0 / p["rho"] * max(p["Pr"] - p1, 0.0))
        q2 += p["Cd"] * self.makeup_area * np.sqrt(2.0 / p["rho"] * max(p["Pr"] - p2, 0.0))
        leak = p["C_ip"] * (p1 - p2)
        dp1 = self._get_beta(p1) / v1 * (q1 - p["A1"] * vel - leak - p["C_ep"] * p1)
        dp2 = self._get_beta(p2) / v2 * (q2 + p["A2"] * vel + leak - p["C_ep"] * p2)
        drive = p1 * p["A1"] - p2 * p["A2"] - self.ambient_pressure * (p["A1"] - p["A2"])
        dv = (drive - self._friction(vel) - self._env_force(xp, vel) - self.active_force) / p["mass"]
        return np.array([vel, dv, dp1, dp2])

    def step_voltage(self, voltage: float, dt: float):
        cmd = float(np.clip(voltage, -10.0, 10.0)) / 10.0
        self.active_force = self.load_at(self.t)
        y0 = np.r_[self.state, self.valve_state]
        sol = solve_ivp(
            fun=lambda t, y: np.r_[self._dynamics(t, y[:4], y[4]), (cmd - y[4]) / self.valve_tau],
            t_span=(self.t, self.t + dt),
            y0=y0,
            method="Radau",
            rtol=self.rtol,
            atol=[1e-9, 1e-8, 0.1, 0.1, 1e-9],
        )
        self.state = sol.y[:4, -1]
        self.valve_state = float(sol.y[4, -1])
        self.t += dt
        return self.state.copy()

    def extension_kq(self) -> float:
        dp = self.p["Ps"] - self.state[2]
        return float(self.p["Cd"] * self.p["w"] * np.sqrt(2.0 * dp / self.p["rho"])) if dp > 0 else float("nan")


@dataclass
class PIDExpConfig:
    name: str
    kp: float = 3.8
    ki: float = 9.0
    kd: float = 0.02
    alpha: float = 0.85
    ts: float = 0.001
    duration: float = 1.4
    load_force: float = 180000.0
    valve_tau: float = 0.0053
    load_ramp: float = 0.02


class DigitalPIDExperiment:
    """第 3.1 节增量式数字 PID 三组对照实验封装类。"""

    def _simulate_one(self, cfg: PIDExpConfig):
        sensor = QuantizedSensor(12, 0.3)
        t, r, rv, ra = generate_scurve(dist=0.1, t_move=1.0, t_total=cfg.duration, dt=cfg.ts)
        pid = DigitalPID(cfg.kp, cfg.ki, cfg.kd, cfg.ts, alpha=cfg.alpha, integral_separation=True)
        twin = ClosedLoopTwin(load_force=cfg.load_force, valve_tau=cfg.valve_tau, load_ramp=cfg.load_ramp)
        origin = sensor.sample(0.05)
        p2_init = (twin.p["Pr"] * twin.p["A1"] - twin.ambient_pressure * (twin.p["A1"] - twin.p["A2"])) / twin.p["A2"]
        twin.reset([origin, 0.0, twin.p["Pr"], p2_init])

        n = len(t)
        pos_arr = np.zeros(n)
        meas_arr = np.zeros(n)
        err_arr = np.zeros(n)
        u_arr = np.zeros(n)
        p1_arr = np.zeros(n)
        p2_arr = np.zeros(n)
        kq_arr = np.zeros(n)

        for i, ti in enumerate(t):
            x, vel, p1, p2 = twin.state
            pos = x - origin
            fb = sensor.sample(x) - origin
            u = pid.update(r[i], fb)
            pos_arr[i] = pos
            meas_arr[i] = fb
            err_arr[i] = r[i] - pos
            u_arr[i] = u
            p1_arr[i] = p1
            p2_arr[i] = p2
            kq_arr[i] = twin.extension_kq()
            if i + 1 < n:
                twin.step_voltage(u, cfg.ts)

        e_mm = err_arr * 1000.0
        heavy = (t >= 0.35) & (t < 0.70)
        light_p = (t >= 0.25) & (t < 0.34)
        heavy_p = (t >= 0.50) & (t < 0.65)
        late = t >= 1.3
        kq_light = float(np.nanmedian(kq_arr[light_p]))
        kq_heavy = float(np.nanmedian(kq_arr[heavy_p]))
        m = {
            "kp": cfg.kp,
            "alpha": cfg.alpha,
            "heavy_peak_abs_error_mm": round(float(np.max(np.abs(e_mm[heavy]))), 3),
            "heavy_rms_error_mm": round(float(np.sqrt(np.mean(e_mm[heavy] ** 2))), 3),
            "full_rmse_mm": round(float(np.sqrt(np.mean(e_mm ** 2))), 3),
            "final_error_mm": round(float(e_mm[-1]), 4),
            "last_100ms_p2p_mm": round(float(np.ptp(e_mm[late])), 3),
            "last_100ms_mean_mm": round(float(np.mean(e_mm[late])), 3),
            "kq_decline_percent": round(100.0 * (1.0 - kq_heavy / kq_light), 2),
            "p1_light_mpa": round(float(np.median(p1_arr[light_p]) / 1e6), 2),
            "p1_heavy_mpa": round(float(np.median(p1_arr[heavy_p]) / 1e6), 2),
            "max_pressure_mpa": round(float(max(np.max(p1_arr), np.max(p2_arr)) / 1e6), 2),
            "tv_v": round(float(np.sum(np.abs(np.diff(u_arr)))), 2),
            "sensor_lsb_mm": round(sensor.lsb * 1000.0, 5),
        }
        data = {
            "t": t, "r": r, "pos": pos_arr, "meas": meas_arr, "err": err_arr, "u": u_arr
        }
        return {"data": data, "metrics": m}

    def run(self, save_fig: bool = True):
        ensure_directories()
        print(">> [第 3.1 节] 运行数字 PID 闭环三组对照实验 (保守增益 / 激进增益 / 无微分滤波)...")
        cfgs = [
            PIDExpConfig("conservative", kp=3.8, alpha=0.85),
            PIDExpConfig("aggressive", kp=16.0, alpha=0.85),
            PIDExpConfig("unfiltered", kp=3.8, alpha=0.0),
        ]
        results = {c.name: self._simulate_one(c) for c in cfgs}

        # 同轨迹 12 bit 量化残差微分噪声评估
        d_c = results["conservative"]["data"]
        q_err = d_c["pos"] - d_c["meas"]
        mask = (d_c["t"] >= 0.1) & (d_c["t"] <= 1.0)
        rms_vals = {}
        for alpha, k in [(0.0, "raw"), (0.85, "filt")]:
            p = DigitalPID(0.0, 0.0, 0.02, 0.001, out_min=-1e6, out_max=1e6, alpha=alpha, integral_separation=False)
            out = np.array([p.update(e, 0.0) for e in q_err])
            rms_vals[k] = float(np.sqrt(np.mean(out[mask] ** 2)))
        noise_red_pct = 100.0 * (1.0 - rms_vals["filt"] / rms_vals["raw"])

        fig_path = FIGURES_DIR / "fig_ch5_digital_pid.png"
        if save_fig:
            self._plot(results, noise_red_pct, fig_path)

        return {
            "conservative": results["conservative"]["metrics"],
            "aggressive": results["aggressive"]["metrics"],
            "unfiltered": results["unfiltered"]["metrics"],
            "quantization_probe": {
                "raw_deriv_rms_v": round(rms_vals["raw"], 4),
                "filtered_deriv_rms_v": round(rms_vals["filt"], 4),
                "reduction_percent": round(noise_red_pct, 2),
            },
            "figure_path": str(fig_path),
        }

    def _plot(self, results, noise_red_pct, fig_path):
        da = results["conservative"]["data"]
        db = results["aggressive"]["data"]
        dn = results["unfiltered"]["data"]
        ma = results["conservative"]["metrics"]
        mb = results["aggressive"]["metrics"]
        t = da["t"]

        fig, ax = plt.subplots(3, 1, figsize=(13.8, 8.4), sharex=True)
        fig.patch.set_facecolor("white")
        fig.suptitle(
            "第 3.1 节 增量式数字 PID 闭环控制：S 型轨迹跟踪、量化噪声抑制与变负载性能权衡",
            fontsize=12.8, fontweight="bold", y=0.972, color="#1a1a1a"
        )

        ax[0].plot(t, da["r"] * 1000.0, "k:", lw=2.2, label="S 型解析参考轨迹 $r(t)$（目标 100 mm）")
        ax[0].plot(t, da["pos"] * 1000.0, color="#1d4ed8", lw=2.0,
                   label=f"情形 A：保守增益 $K_p=3.8$（重载滞后 {ma['heavy_peak_abs_error_mm']:.1f} mm，卸载平稳收敛）")
        ax[0].plot(t, db["pos"] * 1000.0, color="#dc2626", ls="--", lw=1.6,
                   label=f"情形 B：激进增益 $K_p=16$（重载滞后 {mb['heavy_peak_abs_error_mm']:.1f} mm，卸载后持续振荡）")
        ax[0].set_ylabel("活塞相对位移 $x_p$ (mm)", fontsize=9.5, fontweight="bold")
        ax[0].set_ylim(-5, 120)
        ax[0].legend(loc="lower right", fontsize=8.4, framealpha=0.95)
        ax[0].text(0.525, 108, f"180 kN 重载冲压区间\n$K_q$ 实测下降 {ma['kq_decline_percent']:.1f}%",
                   ha="center", va="center", fontsize=8.4, color="#334155",
                   bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#94a3b8", alpha=0.95))

        ax[1].plot(t, da["err"] * 1000.0, color="#1d4ed8", lw=2.0, label="情形 A 跟踪误差：保守增益")
        ax[1].plot(t, db["err"] * 1000.0, color="#dc2626", ls="--", lw=1.6, label="情形 B 跟踪误差：激进增益")
        ax[1].axhline(0.0, color="#334155", ls=":", lw=1.0)
        ax[1].set_ylabel("真实跟踪误差 $e$ (mm)", fontsize=9.5, fontweight="bold")
        ax[1].set_ylim(-18, 25)
        ax[1].legend(loc="upper right", fontsize=8.4, framealpha=0.95)
        heavy = (t >= 0.35) & (t < 0.70)
        pk = np.flatnonzero(heavy)[int(np.argmax(da["err"][heavy]))]
        ax[1].annotate(
            f"【重载动刚度不足】\n$P_1$ 升至 {ma['p1_heavy_mpa']:.1f} MPa，$K_q$ 衰减 {ma['kq_decline_percent']:.1f}%\n保守组最大滞后 {ma['heavy_peak_abs_error_mm']:.1f} mm",
            xy=(t[pk], da["err"][pk] * 1000.0), xytext=(0.03, 22.0), va="top",
            fontsize=8.2, color="#1e3a8a",
            bbox=dict(boxstyle="round,pad=0.3", fc="#eff6ff", ec="#3b82f6", alpha=0.95),
            arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.2)
        )
        ax[1].annotate(
            f"【卸载高增益失稳振荡】\n$K_q$ 恢复后环路增益过高\n末 0.1 s 峰峰值达 {mb['last_100ms_p2p_mm']:.2f} mm",
            xy=(1.12, db["err"][1120] * 1000.0), xytext=(0.76, -5.5), va="top",
            fontsize=8.2, color="#991b1b",
            bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#ef4444", alpha=0.95),
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2)
        )

        ax[2].plot(t, dn["u"], color="#16a34a", lw=0.7, alpha=0.82, label="无微分滤波控制电压 ($\\alpha=0$，12 位 ADC 量化毛刺)")
        ax[2].plot(t, da["u"], color="#1d4ed8", lw=1.6, label="保守增益 + 不完全微分 ($\\alpha=0.85$)")
        ax[2].plot(t, db["u"], color="#dc2626", ls="--", lw=1.1, label="激进增益 + 不完全微分 ($\\alpha=0.85$)")
        ax[2].set_ylabel("控制电压 $u$ (V)", fontsize=9.5, fontweight="bold")
        ax[2].set_xlabel("仿真时间 $t$ (s)   [采样周期 $T_s = 1\\,\\mathrm{ms}$，12 bit ADC LSB = 0.0732 mm]", fontsize=9.5, fontweight="bold")
        ax[2].set_ylim(-10.5, 10.5)
        ax[2].set_xlim(-0.04, 1.44)
        ax[2].legend(loc="upper right", fontsize=8.2, framealpha=0.95)
        ax[2].annotate(
            f"【量化毛刺与不完全微分】\n微分通道量化噪声 RMS 降低 {noise_red_pct:.1f}%",
            xy=(0.20, dn["u"][200]), xytext=(0.03, -4.5), va="top",
            fontsize=8.2, color="#14532d",
            bbox=dict(boxstyle="round,pad=0.3", fc="#f0fdf4", ec="#16a34a", alpha=0.95),
            arrowprops=dict(arrowstyle="->", color="#16a34a", lw=1.2)
        )

        inset = ax[2].inset_axes([0.64, 0.08, 0.21, 0.30])
        win = (t >= 0.16) & (t <= 0.22)
        inset.plot(t[win], dn["u"][win], color="#16a34a", lw=0.8)
        inset.plot(t[win], da["u"][win], color="#1d4ed8", lw=1.2)
        inset.set_title("电压毛刺局部放大 (V)", fontsize=7.2, pad=2)
        inset.set_xlim(0.16, 0.22)
        inset.tick_params(labelsize=6.5)
        inset.grid(True, ls=":", alpha=0.45)

        for p in ax:
            p.axvspan(0.35, 0.70, color="#94a3b8", alpha=0.16)
            p.grid(True, ls=":", alpha=0.55)
            p.set_axisbelow(True)

        plt.subplots_adjust(left=0.075, right=0.98, top=0.915, bottom=0.085, hspace=0.14)
        fig.savefig(fig_path, dpi=220)
        plt.close(fig)


if __name__ == "__main__":
    from config_0795 import configure_matplotlib
    configure_matplotlib(non_interactive=True)
    from console_cn import print_result
    print_result("ch5_digital_pid", DigitalPIDExperiment().run())
