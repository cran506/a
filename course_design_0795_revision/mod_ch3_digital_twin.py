"""
================================================================================
模块 2.2：阀控非对称液压缸四阶机理动力学建模 (对应报告第 2.2 节 / 教材第 3 章)
文件名：mod_ch3_digital_twin.py
功能：
  1. 封装四阶状态空间数字孪生体 HydraulicTwin (x = [x_p, v_p, P_1, P_2]^T)，
     显式包含伺服阀正遮盖死区、全局 C^0 连续孔口流量方程、平滑 Stribeck 摩擦模型、
     低压气穴体积模量软化模型及 Kelvin-Voigt 刚性工件接触模型；
  2. 采用具备 L-稳定性的隐式 Radau 求解器求解高刚性微分方程组；
  3. 完整复现“起动瞬态 -> 空载匀速稳态面积比匹配 (A1:A2=2:1) -> 刚性接触保压”三阶段验证。
================================================================================
"""

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from config_0795 import FIGURES_DIR, ensure_directories


DEFAULT_TWIN_CONFIG = {
    "A1": 0.01, "A2": 0.005,
    "L": 1.0,
    "V0_1": 0.001, "V0_2": 0.001,
    "mass": 500.0,
    "Ps": 21e6, "Pr": 1e5,
    "beta_e": 1.0e9,
    "rho": 870.0,
    "Cd": 0.62, "w": 0.02,
    "xv_max": 0.005, "deadzone": 0.05,
    "C_ip": 1e-12, "C_ep": 0.0,
    "Fs": 800.0, "Fc": 500.0,
    "vs": 0.05, "sigma": 1000.0, "gamma": 500.0,
    "x_work": 0.4, "K_env": 5e7, "B_env": 1e5,
}


class HydraulicTwin:
    """阀控单出杆非对称液压缸四阶状态空间数字孪生内核。"""

    IDX_POS = 0
    IDX_VEL = 1
    IDX_P1 = 2
    IDX_P2 = 3

    def __init__(self, config=None):
        self.p = (DEFAULT_TWIN_CONFIG if config is None else config).copy()
        self.p.setdefault("C_ep", 0.0)
        self.t = 0.0
        self.reset()

    def reset(self, x0=None):
        self.t = 0.0
        if x0 is not None:
            self.state = np.array(x0, dtype=float)
        else:
            pr_val = float(self.p.get("Pr", 1e5))
            self.state = np.array([0.0, 0.0, pr_val, pr_val], dtype=float)
        return self.state.copy()

    def _friction(self, v: float) -> float:
        """平滑 Stribeck 摩擦模型：采用 tanh(gamma*v) 消除零速雅可比奇异性。"""
        p = self.p
        f_mixed = p["Fc"] + (p["Fs"] - p["Fc"]) * np.exp(-((v / p["vs"]) ** 2))
        return float(f_mixed * np.tanh(p["gamma"] * v) + p["sigma"] * v)

    def _env_force(self, x: float, v: float) -> float:
        """Kelvin-Voigt 工件接触负载与虚拟端盖硬限位力。"""
        p = self.p
        f_env = 0.0
        if x > p.get("x_work", 1.0):
            f_env += p["K_env"] * (x - p["x_work"]) + p["B_env"] * v
        k_wall = p.get("K_wall", 1e10)
        b_wall = p.get("B_wall", 1e6)
        if x >= p["L"]:
            f_env += k_wall * (x - p["L"]) + b_wall * v
        elif x <= 0.0:
            f_env += k_wall * x + b_wall * v
        return float(f_env)

    def _get_beta(self, pressure: float) -> float:
        """低压气穴区有效体积模量平滑衰减模型，防止腔室绝对压力跌破零点。"""
        scale = 0.001 + 0.999 * (0.5 * (np.tanh((pressure - 1e5) / 5e4) + 1.0))
        return float(self.p["beta_e"] * scale)

    def _dynamics(self, t, x_vec, u: float):
        xp, vp, p1, p2 = x_vec
        p = self.p

        # 1. 伺服阀正遮盖死区非线性
        u_eff = float(np.sign(u) * (abs(u) - p["deadzone"])) if abs(u) > p["deadzone"] else 0.0
        xv_real = u_eff * p["xv_max"]

        # 2. 全局 C^0 连续阀口代数流量方程
        a_valve = p["Cd"] * p["w"] * abs(xv_real)
        if u_eff >= 0.0:
            q1 = a_valve * np.sqrt(2.0 / p["rho"] * abs(p["Ps"] - p1)) * np.sign(p["Ps"] - p1)
            q2 = -a_valve * np.sqrt(2.0 / p["rho"] * abs(p2 - p["Pr"])) * np.sign(p2 - p["Pr"])
        else:
            q1 = -a_valve * np.sqrt(2.0 / p["rho"] * abs(p1 - p["Pr"])) * np.sign(p1 - p["Pr"])
            q2 = a_valve * np.sqrt(2.0 / p["rho"] * abs(p["Ps"] - p2)) * np.sign(p["Ps"] - p2)

        # 3. 流体连续性方程（两腔压力微分方程）
        v1 = p["V0_1"] + p["A1"] * xp
        v2 = p["V0_2"] + p["A2"] * (p["L"] - xp)
        beta1 = self._get_beta(p1)
        beta2 = self._get_beta(p2)
        leak_int = p["C_ip"] * (p1 - p2)
        dp1_dt = (beta1 / v1) * (q1 - p["A1"] * vp - leak_int - p["C_ep"] * p1)
        dp2_dt = (beta2 / v2) * (q2 + p["A2"] * vp + leak_int - p["C_ep"] * p2)

        # 4. 牛顿-欧拉动力学方程
        f_drive = p1 * p["A1"] - p2 * p["A2"]
        f_res = self._friction(vp) + self._env_force(xp, vp)
        dv_dt = (f_drive - f_res) / p["mass"]
        return [vp, dv_dt, dp1_dt, dp2_dt]

    def step(self, u: float, dt: float):
        """采用隐式 L-稳定 Radau 算法执行单步零阶保持积分。"""
        sol = solve_ivp(
            fun=lambda t, y: self._dynamics(t, y, u),
            t_span=[self.t, self.t + dt],
            y0=self.state,
            method="Radau",
            rtol=1e-5,
            atol=1e-8,
        )
        self.state = sol.y[:, -1]
        self.t += dt
        return self.state.copy()


class DigitalTwinValidator:
    """第 2.2 节四阶非对称缸三阶段机理仿真验证封装类。"""
    def __init__(self, config=None):
        self.config = (DEFAULT_TWIN_CONFIG if config is None else config).copy()

    def run(self, save_fig: bool = True):
        ensure_directories()
        twin = HydraulicTwin(self.config)
        dt = 0.002
        sim_time = 1.0
        steps = int(round(sim_time / dt))

        t_log = np.linspace(dt, sim_time, steps)
        x_log = np.zeros(steps)
        v_log = np.zeros(steps)
        p1_log = np.zeros(steps)
        p2_log = np.zeros(steps)

        u_real = 0.0
        tau_v = 0.015
        u_cmd = 0.40
        for i in range(steps):
            u_real += (u_cmd - u_real) * (1.0 - np.exp(-dt / tau_v))
            s = twin.step(u_real, dt)
            x_log[i], v_log[i], p1_log[i], p2_log[i] = s

        # 提取三大物理特征指标
        steady_mask = (t_log >= 0.30) & (t_log <= 0.70)
        v_steady = float(np.mean(v_log[steady_mask]))
        p1_steady_mpa = float(np.mean(p1_log[steady_mask]) / 1e6)
        p2_steady_mpa = float(np.mean(p2_log[steady_mask]) / 1e6)
        contact_idx = int(np.argmax(x_log > self.config["x_work"]))
        contact_t = float(t_log[contact_idx]) if x_log[contact_idx] > self.config["x_work"] else float("nan")
        p1_contact_mpa = float(np.max(p1_log) / 1e6)
        p2_min_mpa = float(np.min(p2_log) / 1e6)
        x_final_m = float(x_log[-1])

        fig_path = FIGURES_DIR / "fig_ch3_digital_twin.png"
        if save_fig:
            self._plot(t_log, x_log, v_log, p1_log, p2_log, contact_t, p1_steady_mpa, p2_steady_mpa, fig_path)

        return {
            "u_cmd": u_cmd,
            "tau_v_ms": tau_v * 1000.0,
            "v_steady_m_s": round(v_steady, 4),
            "p1_steady_mpa": round(p1_steady_mpa, 3),
            "p2_steady_mpa": round(p2_steady_mpa, 3),
            "p2_to_p1_ratio": round(p2_steady_mpa / max(p1_steady_mpa, 1e-6), 3),
            "contact_time_s": round(contact_t, 4),
            "p1_contact_peak_mpa": round(p1_contact_mpa, 3),
            "p2_min_mpa": round(p2_min_mpa, 4),
            "x_final_m": round(x_final_m, 4),
            "figure_path": str(fig_path),
        }

    def _plot(self, t, x, v, p1, p2, contact_t, p1_ss, p2_ss, fig_path):
        fig, axs = plt.subplots(3, 1, figsize=(11.8, 8.6), sharex=True)
        fig.patch.set_facecolor("white")
        fig.suptitle(
            "第 2.2 节 阀控非对称液压缸四阶机理模型验证：起动瞬态、空载稳态与刚性接触保压",
            fontsize=12.5, fontweight="bold", y=0.968, color="#1a1a1a"
        )

        axs[0].plot(t, x, color="#1d4ed8", lw=2.2, label="活塞位移 $x_p(t)$")
        axs[0].axhline(self.config["x_work"], color="#dc2626", ls="--", lw=1.6,
                       label=f"工件接触位置 ($x_{{\\mathrm{{work}}}}={self.config['x_work']:.1f}\\,\\mathrm{{m}}$)")
        axs[0].set_ylabel("活塞位移 (m)", fontsize=9.5, fontweight="bold")
        axs[0].legend(loc="lower right", fontsize=8.5, framealpha=0.94)
        axs[0].grid(True, ls=":", alpha=0.55)

        axs[1].plot(t, v, color="#111827", lw=2.0, label="活塞速度 $v_p(t)$")
        axs[1].set_ylabel("活塞速度 (m/s)", fontsize=9.5, fontweight="bold")
        axs[1].legend(loc="upper right", fontsize=8.5, framealpha=0.94)
        axs[1].grid(True, ls=":", alpha=0.55)
        axs[1].annotate(
            "【起动瞬态】\n克服静摩擦 $F_s$ 进入 Stribeck 负阻尼区\n引发短暂起动速度超调",
            xy=(0.045, float(np.max(v[:80]))), xytext=(0.14, 0.14),
            fontsize=8.3, color="#1e293b",
            bbox=dict(boxstyle="round,pad=0.3", fc="#f8fafc", ec="#64748b", alpha=0.95),
            arrowprops=dict(arrowstyle="->", color="#475569", lw=1.2)
        )

        axs[2].plot(t, p1 / 1e6, color="#dc2626", lw=2.1, label=r"无杆腔压力 $P_1$ ($A_1=0.01\,\mathrm{m}^2$)")
        axs[2].plot(t, p2 / 1e6, color="#15803d", lw=2.1, label=r"有杆腔压力 $P_2$ ($A_2=0.005\,\mathrm{m}^2$)")
        axs[2].set_ylabel("腔室绝对压力 (MPa)", fontsize=9.5, fontweight="bold")
        axs[2].set_xlabel("仿真时间 t (s)   [隐式 Radau 求解器, dt = 2 ms]", fontsize=9.5, fontweight="bold")
        axs[2].legend(loc="upper left", fontsize=8.5, framealpha=0.94)
        axs[2].grid(True, ls=":", alpha=0.55)
        axs[2].annotate(
            f"【空载稳态面积匹配】\n$A_1=2A_2$ 决定 $P_1\\approx{p1_ss:.2f}\\,\\mathrm{{MPa}}$\n$P_2\\approx{p2_ss:.2f}\\,\\mathrm{{MPa}}$ ($P_2\\approx 2P_1$)",
            xy=(0.45, p2_ss), xytext=(0.24, 10.5),
            fontsize=8.3, color="#14532d",
            bbox=dict(boxstyle="round,pad=0.3", fc="#f0fdf4", ec="#16a34a", alpha=0.95),
            arrowprops=dict(arrowstyle="->", color="#15803d", lw=1.2)
        )
        if np.isfinite(contact_t):
            axs[2].annotate(
                f"【刚性接触保压 ($t={contact_t:.2f}\\,\\mathrm{{s}}$)】\n撞击高刚度工件 ($K_{{\\mathrm{{env}}}}=5\\times 10^7$ N/m)\n$P_1$ 跃升至 21 MPa，$P_2$ 降至背压",
                xy=(contact_t, 12.0), xytext=(max(0.55, contact_t - 0.34), 14.5),
                fontsize=8.3, color="#991b1b",
                bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#dc2626", alpha=0.95),
                arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2)
            )

        plt.subplots_adjust(left=0.08, right=0.97, top=0.915, bottom=0.08, hspace=0.14)
        fig.savefig(fig_path, dpi=220)
        plt.close(fig)


if __name__ == "__main__":
    from config_0795 import configure_matplotlib
    configure_matplotlib(non_interactive=True)
    res = DigitalTwinValidator().run()
    from console_cn import print_result
    print_result("ch3_digital_twin", res)
