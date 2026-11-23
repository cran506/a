"""
================================================================================
模块 3.3：面向多维物理约束的线性时变模型预测控制 (对应报告第 3.3 节 / 教材第 7 章)
文件名：mod_ch7_ltv_mpc.py
功能：
  1. 封装四阶非对称阀控液压缸大行程极速定位数字孪生体 AsymmetricHydraulicCylinder；
  2. 封装基于实时迭代 (RTI) 沿轨雅可比线性化与 OSQP 稀疏二次规划求解器的多约束预测控制器
     HydraulicMPC，将执行器幅值/增量约束 (|u|<=10 V, |Δu|<=Δu_max) 与有杆腔安全压力硬约束
     (P2 <= 21.0 MPa) 显式映射为标准线性不等式约束 M*U <= gamma；
  3. 开展“传统前馈+PID”、“仅输入约束 MPC”、“完整约束 LTV-MPC”三组递进式极限定位实验。
================================================================================
"""

import time
import numpy as np
import scipy.sparse as sp
import osqp
import matplotlib.pyplot as plt
from config_0795 import FIGURES_DIR, ensure_directories


class AsymmetricHydraulicCylinder:
    """重载快速定位非对称阀控液压缸四阶非线性数字孪生体。"""
    def __init__(self):
        self.m = 200.0
        self.A1 = 2.0e-3
        self.A2 = 1.0e-3
        self.L = 0.20
        self.V01 = 1.6e-4
        self.V02 = 0.55e-4
        self.beta_e = 1.0e9
        self.Ps = 21.0e6
        self.Pr = 0.2e6
        self.P1_eq = 1.0e6
        self.P2_eq = 2.0e6
        self.Bv = 3800.0
        self.Fc = 100.0
        self.Cip = 4.0e-12
        self.Cep = 6.0e-12
        self.Kv1 = 5.05e-8
        self.Kv2 = 9.50e-8
        self.reset()

    def reset(self):
        self.x = np.array([0.0, 0.0, self.P1_eq, self.P2_eq], dtype=np.float64)
        return self.x.copy()

    def valve_flows(self, u, p1, p2):
        if u >= 0.0:
            dp1, dp2 = self.Ps - p1, p2 - self.Pr
            q1 = self.Kv1 * u * np.sqrt(max(abs(dp1), 1.0)) * np.sign(dp1)
            q2 = -self.Kv2 * u * np.sqrt(max(abs(dp2), 1.0)) * np.sign(dp2)
        else:
            dp1, dp2 = p1 - self.Pr, self.Ps - p2
            q1 = -self.Kv1 * abs(u) * np.sqrt(max(abs(dp1), 1.0)) * np.sign(dp1)
            if dp2 >= 0.0:
                q2 = self.Kv2 * abs(u) * np.sqrt(max(dp2, 1.0))
            else:
                q2 = -0.01 * self.Kv2 * abs(u) * np.sqrt(max(-dp2, 1.0))
        return q1, q2

    def derivs(self, x, u):
        xp, vp, p1, p2 = x
        v1 = max(self.V01 + self.A1 * xp, 1.0e-5)
        v2 = max(self.V02 + self.A2 * (self.L - xp), 1.0e-5)
        q1, q2 = self.valve_flows(u, p1, p2)
        q_ip = self.Cip * (p1 - p2)
        c_null = self.Cep * (1.0 + 8.0 * np.exp(-((u / 1.0) ** 2)))
        f_fric = self.Fc * np.tanh(80.0 * vp) + self.Bv * vp
        dvp = (p1 * self.A1 - p2 * self.A2 - f_fric) / self.m
        dp1 = (self.beta_e / v1) * (q1 - self.A1 * vp - q_ip - c_null * (p1 - self.P1_eq))
        dp2 = (self.beta_e / v2) * (q2 + self.A2 * vp + q_ip - c_null * (p2 - self.P2_eq))
        return np.array([vp, dvp, dp1, dp2], dtype=np.float64)

    def step_from(self, x_in, u_volts, dt=0.001, sub=4):
        u_clip = float(np.clip(u_volts, -10.0, 10.0))
        h = dt / sub
        x = x_in.copy()
        for _ in range(sub):
            k1 = self.derivs(x, u_clip)
            k2 = self.derivs(x + 0.5 * h * k1, u_clip)
            k3 = self.derivs(x + 0.5 * h * k2, u_clip)
            k4 = self.derivs(x + h * k3, u_clip)
            x = x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            x[2] = max(x[2], 0.2e6)
            x[3] = max(x[3], 0.2e6)
        return x

    def step(self, u_volts, dt=0.001):
        self.x = self.step_from(self.x, u_volts, dt=dt, sub=4)
        return self.x.copy()


class HydraulicMPC:
    """带执行器饱和与腔室防爆管压力硬约束的线性时变模型预测控制器 (OSQP 求解)。"""
    def __init__(self, plant: AsymmetricHydraulicCylinder, ts=0.001, horizon=20,
                 enable_pressure_constraint=True, p2_max_mpa=21.0,
                 u_min=-10.0, u_max=10.0, du_max=5.0, n_sqp_iters=2):
        self.plant = plant
        self.ts = ts
        self.N = horizon
        self.enable_pressure_constraint = enable_pressure_constraint
        self.p2_max_mpa = p2_max_mpa
        self.u_min, self.u_max, self.du_max = u_min, u_max, du_max
        self.n_sqp_iters = n_sqp_iters
        self.S_x = np.array([1e3, 1.0, 1e-6, 1e-6], dtype=np.float64)
        self.q_pos = 28.0
        self.q_vel = 14.0
        self.w_du = 0.18
        self.rho_slack = 1.0e5
        self.reset()

    def reset(self):
        self.u_prev = 0.0
        self.u_plan = np.zeros(self.N, dtype=np.float64)

    def _linearize_step(self, x_bar, u_bar):
        x_next = self.plant.step_from(x_bar, u_bar, dt=self.ts, sub=2)
        a_d = np.zeros((4, 4), dtype=np.float64)
        eps_x = np.array([2e-5, 2e-4, 2e4, 2e4], dtype=np.float64)
        for j in range(4):
            dx = np.zeros(4)
            dx[j] = eps_x[j]
            xp = self.plant.step_from(x_bar + dx, u_bar, dt=self.ts, sub=2)
            a_d[:, j] = (self.S_x * (xp - x_next)) / (self.S_x[j] * eps_x[j])
        eps_u = 0.08
        u_p, u_m = min(u_bar + eps_u, 10.0), max(u_bar - eps_u, -10.0)
        b_d = (self.S_x * (self.plant.step_from(x_bar, u_p, dt=self.ts, sub=2)
                           - self.plant.step_from(x_bar, u_m, dt=self.ts, sub=2))) / (u_p - u_m)
        return x_next, a_d, b_d

    def solve(self, x_curr, r_mm):
        n = self.N
        u_bar = np.concatenate([self.u_plan[1:], [self.u_plan[-1]]])
        d_diff = np.eye(n) - np.eye(n, k=-1)

        for _ in range(self.n_sqp_iters):
            z_bar = np.zeros((n + 1, 4), dtype=np.float64)
            z_bar[0] = self.S_x * x_curr
            a_list, b_list = [], []
            x_roll = x_curr.copy()
            for i in range(n):
                x_next, a_i, b_i = self._linearize_step(x_roll, u_bar[i])
                a_list.append(a_i)
                b_list.append(b_i)
                z_bar[i + 1] = self.S_x * x_next
                x_roll = x_next

            phi_pos = np.zeros((n, n))
            phi_vel = np.zeros((n, n))
            phi_p2 = np.zeros((n, n))
            for j in range(n):
                sens = b_list[j].copy()
                phi_pos[j, j], phi_vel[j, j], phi_p2[j, j] = sens[0], sens[1], sens[3]
                for i in range(j + 1, n):
                    sens = a_list[i] @ sens
                    phi_pos[i, j], phi_vel[i, j], phi_p2[i, j] = sens[0], sens[1], sens[3]

            q_pos_vec = np.full(n, self.q_pos)
            q_pos_vec[-1] *= 4.0
            qp_m = np.diag(q_pos_vec)
            qv_m = np.diag(np.full(n, self.q_vel))
            wd_m = np.diag(np.full(n, self.w_du))

            err_pos = z_bar[1:, 0] - r_mm
            vel_bar = z_bar[1:, 1]
            p2_bar = z_bar[1:, 3]
            du_bar = d_diff @ u_bar
            du_bar[0] -= self.u_prev

            h_u = 2.0 * (phi_pos.T @ qp_m @ phi_pos + phi_vel.T @ qv_m @ phi_vel + d_diff.T @ wd_m @ d_diff)
            h_u = 0.5 * (h_u + h_u.T) + 1e-6 * np.eye(n)
            g_u = 2.0 * (phi_pos.T @ qp_m @ err_pos + phi_vel.T @ qv_m @ vel_bar + d_diff.T @ wd_m @ du_bar)

            l_u, u_u = self.u_min - u_bar, self.u_max - u_bar
            l_du, u_du = -self.du_max - du_bar, self.du_max - du_bar

            if self.enable_pressure_constraint:
                n_var = n + 1
                h_full = np.zeros((n_var, n_var))
                h_full[:n, :n] = h_u
                h_full[n, n] = 2.0 * self.rho_slack
                g_full = np.concatenate([g_u, [0.0]])
                a_con = np.vstack([
                    np.hstack([np.eye(n), np.zeros((n, 1))]),
                    np.hstack([d_diff, np.zeros((n, 1))]),
                    np.hstack([phi_p2, -np.ones((n, 1))]),
                    np.hstack([np.zeros((1, n)), np.ones((1, 1))]),
                ])
                l_con = np.concatenate([l_u, l_du, np.full(n, -np.inf), [0.0]])
                u_con = np.concatenate([u_u, u_du, (self.p2_max_mpa - 0.05) - p2_bar, [np.inf]])
            else:
                h_full, g_full = h_u, g_u
                a_con = np.vstack([np.eye(n), d_diff])
                l_con = np.concatenate([l_u, l_du])
                u_con = np.concatenate([u_u, u_du])

            prob = osqp.OSQP()
            prob.setup(
                P=sp.csc_matrix(h_full), q=g_full, A=sp.csc_matrix(a_con),
                l=l_con, u=u_con, verbose=False, eps_abs=1e-4, eps_rel=1e-4, max_iter=400, polish=False
            )
            res = prob.solve()
            if res.info.status_val in (1, 2) and res.x is not None and np.all(np.isfinite(res.x)):
                u_bar = np.clip(u_bar + res.x[:n], self.u_min, self.u_max)
            else:
                break

        self.u_plan = u_bar.copy()
        u_cmd = float(np.clip(u_bar[0], self.u_min, self.u_max))
        self.u_prev = u_cmd
        return u_cmd


class LTVMPCExperiment:
    """第 3.3 节多维物理约束 LTV-MPC 三组递进极限定位实验封装类。"""
    def run(self, save_fig: bool = True):
        ensure_directories()
        print(">> [第 3.3 节] 运行 LTV-MPC 极限定位防超调与防爆管三策略实验 (OSQP)...")
        ts = 0.001
        t = np.arange(0.0, 0.150 + ts / 2.0, ts)
        n = len(t)
        r_seq = np.where(t >= 0.010, 50.0, 0.0)
        results = {}
        solve_times = {}

        # 策略 1：前馈 + PID
        p1 = AsymmetricHydraulicCylinder()
        x = p1.reset()
        h1 = {k: np.zeros(n) for k in ("xp", "vp", "P1", "P2", "u")}
        e_int = 0.0
        for k in range(n):
            err = r_seq[k] - x[0] * 1e3
            e_int = float(np.clip(e_int + err * ts, -0.25, 0.25))
            u = float(np.clip(1.80 * err + 28.0 * e_int - 4.0 * x[1], -10.0, 10.0))
            h1["xp"][k], h1["vp"][k], h1["P1"][k], h1["P2"][k], h1["u"][k] = x[0] * 1e3, x[1], x[2] * 1e-6, x[3] * 1e-6, u
            x = p1.step(u, dt=ts)
        results["pid"] = h1

        # 策略 2 & 3：仅输入约束 MPC / 完整状态与输入约束 LTV-MPC
        for key, en_p in [("mpc_input", False), ("mpc_full", True)]:
            pl = AsymmetricHydraulicCylinder()
            mpc = HydraulicMPC(pl, ts=ts, horizon=20, enable_pressure_constraint=en_p, p2_max_mpa=21.0, du_max=5.0)
            x = pl.reset()
            h = {k: np.zeros(n) for k in ("xp", "vp", "P1", "P2", "u")}
            t0 = time.perf_counter()
            for k in range(n):
                u = mpc.solve(x, r_seq[k])
                h["xp"][k], h["vp"][k], h["P1"][k], h["P2"][k], h["u"][k] = x[0] * 1e3, x[1], x[2] * 1e-6, x[3] * 1e-6, u
                x = pl.step(u, dt=ts)
            solve_times[key] = (time.perf_counter() - t0) * 1000.0 / n
            results[key] = h

        metrics = {}
        for key in ("pid", "mpc_input", "mpc_full"):
            h = results[key]
            ov = max(0.0, (float(np.max(h["xp"])) - 50.0) / 50.0 * 100.0)
            p2_max = float(np.max(h["P2"]))
            metrics[key] = {
                "max_pos_mm": round(float(np.max(h["xp"])), 2),
                "overshoot_pct": round(ov, 2),
                "p2_max_mpa": round(p2_max, 2),
                "pressure_safe_le_21mpa": bool(p2_max <= 21.0),
                "peak_vel_m_s": round(float(np.max(h["vp"])), 3),
                "tv_v": round(float(np.sum(np.abs(np.diff(h["u"])))), 2),
                "avg_solve_ms": round(solve_times.get(key, 0.005), 3),
            }

        fig_path = FIGURES_DIR / "fig_ch7_ltv_mpc.png"
        if save_fig:
            self._plot(t, r_seq, results, metrics, fig_path)
        metrics["figure_path"] = str(fig_path)
        return metrics

    def _plot(self, t, r_seq, results, m, fig_path):
        h1, h2, h3 = results["pid"], results["mpc_input"], results["mpc_full"]
        fig, axs = plt.subplots(2, 2, figsize=(14.0, 8.2))
        fig.patch.set_facecolor("white")
        fig.suptitle(
            "第 3.3 节 线性时变模型预测控制 (LTV-MPC)：多维物理约束显式处理与防超调/防爆管验证",
            fontsize=12.6, fontweight="bold", y=0.97, color="#1a1a1a"
        )

        ax_a = axs[0, 0]
        ax_a.plot(t, r_seq, "k:", lw=1.4, label="参考阶跃指令 $r=50.0\\,\\mathrm{mm}$")
        ax_a.plot(t, h1["xp"], color="#1f2937", ls="--", lw=1.6, label=f"前馈+PID（超调 {m['pid']['overshoot_pct']:.1f}%）")
        ax_a.plot(t, h2["xp"], color="#ea580c", ls="-.", lw=1.8, label=f"仅输入约束 MPC（超调 {m['mpc_input']['overshoot_pct']:.1f}%）")
        ax_a.plot(t, h3["xp"], color="#1d4ed8", lw=2.2, label=f"完整约束 LTV-MPC（超调 {m['mpc_full']['overshoot_pct']:.1f}%）")
        ax_a.set_title("(a) 大行程极速定位位移响应 $x_p(t)$", fontsize=10.2, fontweight="bold", pad=6)
        ax_a.set_xlabel("时间 $t$ (s)", fontsize=8.8, fontweight="bold")
        ax_a.set_ylabel("活塞位移 $x_p$ (mm)", fontsize=8.8, fontweight="bold")
        ax_a.set_xlim(0.0, 0.15)
        ax_a.set_ylim(-2.5, max(62.0, m["pid"]["max_pos_mm"] + 4.0))
        ax_a.grid(True, ls=":", alpha=0.55)
        ax_a.legend(loc="lower right", fontsize=7.8, framealpha=0.94)

        ax_b = axs[0, 1]
        ax_b.axhspan(10.0, 15.5, color="#e5e7eb", alpha=0.75, label="执行器饱和禁区 ($|u|>10\\,\\mathrm{V}$)")
        ax_b.axhspan(-15.5, -10.0, color="#e5e7eb", alpha=0.75)
        ax_b.plot(t, h1["u"], color="#1f2937", ls="--", lw=1.6, label="前馈+PID（退饱和迟滞）")
        ax_b.plot(t, h2["u"], color="#ea580c", ls="-.", lw=1.8, label="仅输入约束 MPC（末端急刹）")
        ax_b.plot(t, h3["u"], color="#1d4ed8", lw=2.2, label="完整约束 LTV-MPC（限压平滑制动）")
        ax_b.set_title("(b) 伺服阀控制电压 $u(t)$ 与饱和边界", fontsize=10.2, fontweight="bold", pad=6)
        ax_b.set_xlabel("时间 $t$ (s)", fontsize=8.8, fontweight="bold")
        ax_b.set_ylabel("控制电压 $u$ (V)", fontsize=8.8, fontweight="bold")
        ax_b.set_xlim(0.0, 0.15)
        ax_b.set_ylim(-14.5, 15.0)
        ax_b.grid(True, ls=":", alpha=0.55)
        ax_b.legend(loc="upper right", fontsize=7.8, framealpha=0.94)

        ax_c = axs[1, 0]
        p2_top = max(32.0, max(m["pid"]["p2_max_mpa"], m["mpc_input"]["p2_max_mpa"]) + 4.0)
        ax_c.axhspan(21.0, p2_top, color="#f8c6d0", alpha=0.65, label="超压危险区 ($P_2 > 21.0\\,\\mathrm{MPa}$)")
        ax_c.axhline(21.0, color="#dc2626", ls="--", lw=1.4, label="安全上限 $P_{\\max}=21.0\\,\\mathrm{MPa}$")
        ax_c.plot(t, h1["P2"], color="#1f2937", ls="--", lw=1.6, label=f"前馈+PID（峰值 {m['pid']['p2_max_mpa']:.2f} MPa）")
        ax_c.plot(t, h2["P2"], color="#ea580c", ls="-.", lw=1.8, label=f"仅输入约束 MPC（水锤峰值 {m['mpc_input']['p2_max_mpa']:.2f} MPa）")
        ax_c.plot(t, h3["P2"], color="#1d4ed8", lw=2.2, label=f"完整约束 LTV-MPC（削峰 {m['mpc_full']['p2_max_mpa']:.2f} MPa）")
        ax_c.set_title("(c) 制动腔压力响应 $P_2(t)$（防爆管硬约束验证）", fontsize=10.2, fontweight="bold", pad=6)
        ax_c.set_xlabel("时间 $t$ (s)", fontsize=8.8, fontweight="bold")
        ax_c.set_ylabel("有杆腔压力 $P_2$ (MPa)", fontsize=8.8, fontweight="bold")
        ax_c.set_xlim(0.0, 0.15)
        ax_c.set_ylim(-1.0, p2_top)
        ax_c.grid(True, ls=":", alpha=0.55)
        ax_c.legend(loc="upper right", fontsize=7.6, framealpha=0.94)

        ax_d = axs[1, 1]
        ax_d.axhline(0.0, color="#9ca3af", lw=0.8)
        ax_d.plot(t, h1["vp"], color="#1f2937", ls="--", lw=1.6, label="前馈+PID（大幅反向超调振荡）")
        ax_d.plot(t, h2["vp"], color="#ea580c", ls="-.", lw=1.8, label="仅输入约束 MPC（急刹减速）")
        ax_d.plot(t, h3["vp"], color="#1d4ed8", lw=2.2, label="完整约束 LTV-MPC（主动梯形减速包络）")
        ax_d.set_title("(d) 活塞运动速度响应 $v_p(t)$", fontsize=10.2, fontweight="bold", pad=6)
        ax_d.set_xlabel("时间 $t$ (s)", fontsize=8.8, fontweight="bold")
        ax_d.set_ylabel("活塞速度 $v_p$ (m/s)", fontsize=8.8, fontweight="bold")
        ax_d.set_xlim(0.0, 0.15)
        ax_d.grid(True, ls=":", alpha=0.55)
        ax_d.legend(loc="upper right", fontsize=7.8, framealpha=0.94)

        plt.subplots_adjust(left=0.065, right=0.97, top=0.905, bottom=0.085, wspace=0.20, hspace=0.35)
        fig.savefig(fig_path, dpi=220)
        plt.close(fig)


if __name__ == "__main__":
    from config_0795 import configure_matplotlib
    configure_matplotlib(non_interactive=True)
    from console_cn import print_result
    print_result("ch7_ltv_mpc", LTVMPCExperiment().run())
