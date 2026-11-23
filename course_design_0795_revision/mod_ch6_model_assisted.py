"""
================================================================================
模块 3.2：基于逆动力学的二自由度模型辅助复合控制 (对应报告第 3.2 节 / 教材第 6 章)
文件名：mod_ch6_model_assisted.py
功能：
  1. 封装含正遮盖死区 (0.40 V)、Stribeck 静-动摩擦 (Fs=11 kN, Fc=9.6 kN) 与压差流量增益
     衰减的非对称阀控冲压液压缸模型 HydraulicPressPlant；
  2. 封装二自由度复合控制器 ModelAssistedController（逆动力学合外力前馈式 6.1、实测压力
     流量增益实时线性化式 6.2、零位阈值分段死区逆补偿式 6.3 + 底层反馈 PID）；
  3. 开展纯 PID、标称前馈 + PID、完整模型辅助控制三组递进式闭环验证并量化指标。
================================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from config_0795 import FIGURES_DIR, ensure_directories


def generate_press_scurve(t_arr: np.ndarray):
    """生成加速度连续的冲压 S 型参考轨迹（0~0.16 s 起动、0.42~0.72 s 0.20 m/s 巡航）。"""
    dt = t_arr[1] - t_arr[0]
    n = len(t_arr)
    ad = np.zeros(n)
    vd = np.zeros(n)
    xd = np.zeros(n)

    for k, tk in enumerate(t_arr):
        if 0.0 < tk <= 0.160:
            ad[k] = 0.195 * (tk / 0.010) if tk < 0.010 else 0.195
        elif 0.160 < tk < 0.420:
            s = (tk - 0.160) / 0.260
            ad[k] = 0.195 * ((1.0 - s) ** 2) + 1.20 * (np.sin(np.pi * s) ** 2)
        elif 0.420 <= tk < 0.720:
            ad[k] = 0.0
        elif 0.720 <= tk < 1.000:
            s = (tk - 0.720) / 0.280
            ad[k] = -(0.20 / 0.14) * (np.sin(np.pi * s) ** 2)

    vd_raw = np.zeros(n)
    vd_raw[1:] = np.cumsum(0.5 * (ad[:-1] + ad[1:]) * dt)
    idx_16 = int(round(0.160 / dt))
    idx_42 = int(round(0.420 / dt))
    idx_72 = int(round(0.720 / dt))
    idx_100 = int(round(1.000 / dt))

    ad[idx_16 + 1:idx_42] *= (0.2000 - vd_raw[idx_16]) / (vd_raw[idx_42] - vd_raw[idx_16])
    vd[1:] = np.cumsum(0.5 * (ad[:-1] + ad[1:]) * dt)
    ad[idx_72:idx_100 + 1] *= vd[idx_72] / (vd[idx_72] - vd[idx_100])
    vd[1:] = np.cumsum(0.5 * (ad[:-1] + ad[1:]) * dt)
    vd[idx_100:] = 0.0
    ad[idx_100:] = 0.0
    xd[1:] = np.cumsum(0.5 * (vd[:-1] + vd[1:]) * dt)
    return xd, vd, ad


class HydraulicPressPlant:
    """含正遮盖死区、Stribeck 静-动摩擦跳变与压差增益衰减的非对称阀控冲压缸物理模型。"""
    def __init__(self):
        self.m = 40.0
        self.A1 = 4.0e-3
        self.Ps = 21.0e6
        self.P1_nom = 5.0e6
        self.V1 = 5.0e-6
        self.beta_e = 1.4e9
        self.u_dz = 0.40

        self.Fs = 11000.0
        self.Fc = 9600.0
        self.vs = 0.014
        self.sigma = 7000.0
        self.F_bias = 9000.0

        self.Q_leak_nom = (0.80 / 1.30) * (self.A1 * 0.20)
        self.C_leak = self.Q_leak_nom / self.P1_nom
        self.K_flow = (self.A1 * 0.20 + self.Q_leak_nom) / (2.10 * np.sqrt(self.Ps - self.P1_nom))
        self.reset()

    def reset(self):
        self.xp = 0.0
        self.vp = 0.0
        self.P1 = 4.99e6
        self.stuck = True
        return self.xp, self.vp, self.P1

    def stribeck_friction(self, v: float) -> float:
        return float((self.Fc + (self.Fs - self.Fc) * np.exp(-((v / self.vs) ** 2))) * np.sign(v) + self.sigma * v)

    def leakage_flow(self, p1: float) -> float:
        return float(self.C_leak * min(p1, self.P1_nom))

    def deadzone(self, u: float) -> float:
        if u > self.u_dz:
            return u - self.u_dz
        if u < -self.u_dz:
            return u + self.u_dz
        return 0.0

    def step(self, u_volts: float, f_ext: float = 0.0, dt: float = 0.001):
        u_clip = float(np.clip(u_volts, -10.0, 10.0))
        u_eff = self.deadzone(u_clip)
        sub = 35
        h = dt / sub
        for _ in range(sub):
            dp = max(self.Ps - self.P1, 0.2e6) if u_eff >= 0.0 else max(self.P1 - 0.2e6, 0.2e6)
            q1 = self.K_flow * u_eff * np.sqrt(dp)
            dp1 = (self.beta_e / self.V1) * (q1 - self.A1 * self.vp - self.leakage_flow(self.P1))
            self.P1 = float(np.clip(self.P1 + dp1 * h, 0.2e6, self.Ps - 0.2e6))

            f_hyd = self.A1 * self.P1 - self.F_bias - f_ext
            if self.stuck:
                if abs(f_hyd) <= self.Fs:
                    self.vp = 0.0
                else:
                    self.stuck = False
                    self.vp += ((f_hyd - self.Fs * np.sign(f_hyd)) / self.m) * h
            else:
                a = (f_hyd - self.stribeck_friction(self.vp)) / self.m
                v_new = self.vp + a * h
                if abs(v_new) < 1e-4 and abs(f_hyd) < self.Fs:
                    self.vp = 0.0
                    self.stuck = True
                else:
                    self.vp = v_new
            self.xp += self.vp * h
        return self.xp, self.vp, self.P1


class ModelAssistedController:
    """二自由度模型辅助复合控制器（严格对应教材式 6.1~6.3）。"""
    def __init__(self, plant: HydraulicPressPlant, enable_ff: bool = True, enable_dp_sched: bool = True,
                 kp: float = 520.0, ki: float = 36000.0, kd: float = 1.5, dt: float = 0.001):
        self.plant = plant
        self.enable_ff = enable_ff
        self.enable_dp_sched = enable_dp_sched
        self.kp, self.ki, self.kd, self.dt = kp, ki, kd, dt
        self.dp_min = 0.5e6
        self.eps_dz = 1e-6
        self.reset()

    def reset(self):
        self.e_int = 0.0
        self.e_prev = 0.0
        self.p1_prev = self.plant.P1_nom

    def compute_control(self, k: int, xd: float, vd: float, ad: float, xp: float, vp: float, p1_meas: float) -> float:
        e = xd - xp
        self.e_int = float(np.clip(self.e_int + e * self.dt, -0.02, 0.02))
        de = (e - self.e_prev) / self.dt
        self.e_prev = e
        u_fb = self.kp * e + self.ki * self.e_int + self.kd * de
        if not self.enable_ff:
            return float(np.clip(u_fb, -10.0, 10.0))

        dp_meas = (p1_meas - self.p1_prev) / self.dt
        self.p1_prev = p1_meas
        if k == 0 or abs(vd) > 1e-6 or abs(ad) > 1e-6:
            f_fric_d = (
                self.plant.Fc
                + (self.plant.Fs - self.plant.Fc) * np.exp(-((vd / self.plant.vs) ** 2))
                + self.plant.sigma * vd
            )
            p1_req = (self.plant.F_bias + f_fric_d + self.plant.m * ad) / self.plant.A1
            q_leak_d = self.plant.leakage_flow(p1_req)
            q_comp = (self.plant.V1 / self.plant.beta_e) * dp_meas if self.enable_dp_sched else 0.0
            q_total = max(self.plant.A1 * vd + q_leak_d + q_comp, 0.0)
            if k == 0:
                q_total = self.plant.Q_leak_nom * 1.01
        else:
            q_total = 0.0
            p1_req = self.plant.P1_nom

        dp_eff = max(self.plant.Ps - (max(p1_meas, p1_req) if self.enable_dp_sched else p1_req), self.dp_min)
        u_lin = q_total / (self.plant.K_flow * np.sqrt(dp_eff))
        if u_lin > self.eps_dz:
            u_ff = u_lin + self.plant.u_dz
        elif u_lin < -self.eps_dz:
            u_ff = u_lin - self.plant.u_dz
        else:
            u_ff = 0.0
        return float(np.clip(u_ff + u_fb, -10.0, 10.0))


class ModelAssistedExperiment:
    """第 3.2 节二自由度模型辅助控制三组递进对照实验封装类。"""
    def run(self, save_fig: bool = True):
        ensure_directories()
        print(">> [第 3.2 节] 运行模型辅助复合控制三组递进对照实验...")
        dt = 0.001
        t = np.arange(0.0, 1.200 + dt / 2.0, dt)
        n = len(t)
        xd, vd, ad = generate_press_scurve(t)
        f_ext_seq = 44800.0 * (
            0.5 * (1.0 + np.tanh((t - 0.507) / 0.0045))
            * 0.5 * (1.0 - np.tanh((t - 0.915) / 0.0045))
        )

        configs = [("pid", False, False), ("ff_nom", True, False), ("ff_full", True, True)]
        results = {}
        metrics = {}
        mask_ld = (t >= 0.500) & (t <= 0.620)
        for key, en_ff, en_dp in configs:
            plant = HydraulicPressPlant()
            ctrl = ModelAssistedController(plant, enable_ff=en_ff, enable_dp_sched=en_dp, dt=dt)
            xp, vp, p1 = plant.reset()
            ctrl.reset()
            hist = {k: np.zeros(n) for k in ("xp", "vp", "P1", "u", "err_mm")}
            for k in range(n):
                u = ctrl.compute_control(k, xd[k], vd[k], ad[k], xp, vp, p1)
                hist["xp"][k] = xp
                hist["vp"][k] = vp
                hist["P1"][k] = p1 * 1e-6
                hist["u"][k] = u
                hist["err_mm"][k] = (xd[k] - xp) * 1e3
                xp, vp, p1 = plant.step(u, f_ext=f_ext_seq[k], dt=dt)
            results[key] = hist
            t_delay_ms = float(t[int(np.argmax(hist["vp"] > 0.0005))] * 1000.0)
            v_min = float(np.min(hist["vp"][mask_ld]))
            metrics[key] = {
                "startup_delay_ms": round(t_delay_ms, 1),
                "startup_peak_vel_m_s": round(float(np.max(hist["vp"][t <= 0.160])), 4),
                "load_min_vel_m_s": round(v_min, 4),
                "load_vel_drop_pct": round((0.20 - v_min) / 0.20 * 100.0, 2),
                "load_max_err_mm": round(float(np.max(np.abs(hist["err_mm"][mask_ld]))), 3),
                "full_rmse_mm": round(float(np.sqrt(np.mean(hist["err_mm"] ** 2))), 3),
                "p1_peak_mpa": round(float(np.max(hist["P1"])), 2),
                "u_cruise_light_v": round(float(np.mean(hist["u"][(t >= 0.44) & (t <= 0.49)])), 2),
                "u_cruise_heavy_v": round(float(np.mean(hist["u"][(t >= 0.54) & (t <= 0.66)])), 2),
                "tv_v": round(float(np.sum(np.abs(np.diff(hist["u"])))), 2),
            }

        fig_path = FIGURES_DIR / "fig_ch6_model_assisted.png"
        if save_fig:
            self._plot(t, vd, results, metrics, fig_path)
        metrics["figure_path"] = str(fig_path)
        return metrics

    def _plot(self, t, vd, results, m, fig_path):
        h1, h2, h3 = results["pid"], results["ff_nom"], results["ff_full"]
        fig, axs = plt.subplots(2, 2, figsize=(14.0, 8.2))
        fig.patch.set_facecolor("white")
        fig.suptitle(
            "第 3.2 节 二自由度模型辅助复合控制：起动死区消除与突变负载动刚度保持验证",
            fontsize=12.6, fontweight="bold", y=0.972, color="#1a1a1a"
        )

        ax_a = axs[0, 0]
        ax_a.axvspan(0.50, 0.92, color="#e5e7eb", alpha=0.55, label="重载冲压区 ($K_q$ 衰减 ~50%)")
        ax_a.axhline(0.0, color="#9ca3af", lw=0.8)
        ax_a.plot(t, h1["err_mm"], color="#1d4ed8", ls="--", lw=1.6, label=f"纯 PID (重载最大误差 {m['pid']['load_max_err_mm']:.2f} mm)")
        ax_a.plot(t, h2["err_mm"], color="#d97706", ls="-.", lw=1.6, label="标称前馈 + PID (消除起动滞后，重载失配)")
        ax_a.plot(t, h3["err_mm"], color="#dc2626", lw=2.1, label=f"完整模型辅助 (重载最大误差 {m['ff_full']['load_max_err_mm']:.2f} mm)")
        ax_a.set_title("(a) 全行程位置跟踪误差 $e(t)=r(t)-x_p(t)$", fontsize=10.2, fontweight="bold", pad=6)
        ax_a.set_xlabel("时间 $t$ (s)", fontsize=8.8, fontweight="bold")
        ax_a.set_ylabel("位置跟踪误差 $e$ (mm)", fontsize=8.8, fontweight="bold")
        ax_a.set_xlim(0.0, 1.20)
        ax_a.grid(True, ls=":", alpha=0.55)
        ax_a.legend(loc="upper right", fontsize=7.6, framealpha=0.94)

        ax_b = axs[0, 1]
        ax_b.axvspan(0.50, 0.92, color="#e5e7eb", alpha=0.55)
        ax_b.axhline(1.20, color="#6b7280", ls=":", lw=1.2, label="静摩擦突破阈值 $u_{\\mathrm{break}}=1.20\\,\\mathrm{V}$")
        ax_b.plot(t, h1["u"], color="#1d4ed8", ls="--", lw=1.6, label="纯 PID 控制电压（滞后积分爬坡）")
        ax_b.plot(t, h2["u"], color="#d97706", ls="-.", lw=1.6, label="标称前馈 + PID 电压")
        ax_b.plot(t, h3["u"], color="#dc2626", lw=2.1,
                  label=f"完整模型辅助 ({m['ff_full']['u_cruise_light_v']:.2f} V → {m['ff_full']['u_cruise_heavy_v']:.2f} V 跃升)")
        ax_b.set_title("(b) 控制电压 $u(t)$：起动前馈脉冲与重载压差线性化跳变", fontsize=10.2, fontweight="bold", pad=6)
        ax_b.set_xlabel("时间 $t$ (s)", fontsize=8.8, fontweight="bold")
        ax_b.set_ylabel("控制电压 $u$ (V)", fontsize=8.8, fontweight="bold")
        ax_b.set_xlim(0.0, 1.20)
        ax_b.set_ylim(-0.6, max(5.8, float(np.max(h1["u"])) + 0.6))
        ax_b.grid(True, ls=":", alpha=0.55)
        ax_b.legend(loc="upper right", fontsize=7.6, framealpha=0.94)

        ax_c = axs[1, 0]
        mc = t <= 0.160
        ax_c.plot(t[mc], vd[mc], color="#6b7280", lw=1.3, label="参考速度轨迹 $v_d(t)$")
        ax_c.plot(t[mc], h1["vp"][mc], color="#1d4ed8", ls="--", lw=1.8,
                  label=f"纯 PID（{m['pid']['startup_delay_ms']:.0f} ms 死区停滞后超调）")
        ax_c.plot(t[mc], h3["vp"][mc], color="#111827", lw=2.0,
                  label=f"完整模型辅助（{m['ff_full']['startup_delay_ms']:.1f} ms 零延迟起动）")
        ax_c.set_title("(c) 起动瞬态局部放大（0 ~ 0.16 s，死区与粘滑消除）", fontsize=10.2, fontweight="bold", pad=6)
        ax_c.set_xlabel("起动窗口时间 $t$ (s)", fontsize=8.8, fontweight="bold")
        ax_c.set_ylabel("滑块速度 $v_p$ (m/s)", fontsize=8.8, fontweight="bold")
        ax_c.set_xlim(0.0, 0.16)
        ax_c.grid(True, ls=":", alpha=0.55)
        ax_c.legend(loc="upper left", fontsize=7.6, framealpha=0.94)

        ax_d = axs[1, 1]
        md = (t >= 0.480) & (t <= 0.620)
        ax_d.plot(t[md], vd[md], color="#6b7280", lw=1.3, label="参考巡航速度 $v_d=0.20\\,\\mathrm{m/s}$")
        ax_d.plot(t[md], h1["vp"][md], color="#1d4ed8", ls="--", lw=1.8,
                  label=f"纯 PID（速度跌落 {m['pid']['load_vel_drop_pct']:.1f}%）")
        ax_d.plot(t[md], h2["vp"][md], color="#d97706", ls="-.", lw=1.8,
                  label=f"标称前馈 + PID（速度跌落 {m['ff_nom']['load_vel_drop_pct']:.1f}%）")
        ax_d.plot(t[md], h3["vp"][md], color="#111827", lw=2.1,
                  label=f"完整模型辅助（跌落仅 {m['ff_full']['load_vel_drop_pct']:.1f}%）")
        ax_d.set_title("(d) 突加负载窗口局部放大（0.48 ~ 0.62 s，动刚度保持）", fontsize=10.2, fontweight="bold", pad=6)
        ax_d.set_xlabel("负载冲击时间 $t$ (s)", fontsize=8.8, fontweight="bold")
        ax_d.set_ylabel("滑块速度 $v_p$ (m/s)", fontsize=8.8, fontweight="bold")
        ax_d.set_xlim(0.48, 0.62)
        ax_d.grid(True, ls=":", alpha=0.55)
        ax_d.legend(loc="lower right", fontsize=7.6, framealpha=0.94)

        plt.subplots_adjust(left=0.065, right=0.97, top=0.905, bottom=0.085, wspace=0.20, hspace=0.35)
        fig.savefig(fig_path, dpi=220)
        plt.close(fig)


if __name__ == "__main__":
    from config_0795 import configure_matplotlib
    configure_matplotlib(non_interactive=True)
    from console_cn import print_result
    print_result("ch6_model_assisted", ModelAssistedExperiment().run())
