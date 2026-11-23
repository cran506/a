"""
================================================================================
模块 2.3：基于差分进化算法 (DE) 的机理模型参数反演 (对应报告第 2.3 节 / 教材第 4 章)
文件名：mod_ch4_identification.py
防伪种子要求：
  - 传感器带噪观测生成与差分进化优化器均严格锁定学号后四位随机种子 SEED = 795；
  - 在无量纲单位超立方体 [0, 1]^4 内反演四维物理未知参数 [beta_e, C_ip, sigma, Fc]
    （泄漏系数 C_ip 采用对数映射消除跨数量级病态）；
  - 通过 45% 恒定阶跃跨工况盲测与 1~80 Hz 波特图频域验证评估校准前后的泛化精度。
================================================================================
"""

import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import differential_evolution
import matplotlib.pyplot as plt
from config_0795 import SEED, FIGURES_DIR, MODELS_DIR, set_global_seed, ensure_directories

# 无量纲归一化标度常量（防止 m 与 Pa 量级淹没）
S_DISP = 0.5
S_VEL = 0.5
S_PRES = 1.0e7

# 四维反演参数物理边界（C_ip 使用 log10 映射）
THETA_NAMES = ["beta_e", "C_ip", "sigma", "Fc"]
PARAM_BOUNDS = [
    (4.0e8, 1.8e9),     # 有效体积模量 beta_e (Pa)
    (-13.5, -10.5),     # log10(C_ip) -> C_ip ∈ [3.16e-14, 3.16e-11]
    (500.0, 5.0e4),     # 粘性阻尼系数 sigma (N·s/m)
    (500.0, 3.0e4),     # 库伦摩擦力 Fc (N)
]
LOG_MASK = [False, True, False, False]


def decode_theta(u_norm):
    """将无量纲单位向量 u ∈ [0, 1]^4 映射回 SI 物理参数空间。"""
    vals = []
    for ui, (lo, hi), is_log in zip(u_norm, PARAM_BOUNDS, LOG_MASK):
        raw = lo + float(ui) * (hi - lo)
        vals.append(10.0 ** raw if is_log else raw)
    return np.asarray(vals, dtype=float)


def theta_to_params(u_norm, base_config):
    cfg = base_config.copy()
    for name, val in zip(THETA_NAMES, decode_theta(u_norm)):
        cfg[name] = float(val)
    return cfg


class FastHydraulicTwin:
    """支持并行 DE 评估的轻量级四阶非对称阀控缸动力学内核。"""
    def __init__(self, params, x0=None):
        self.p = params.copy()
        self.p.setdefault("C_ep", 0.0)
        self.x = np.array([0.0, 0.0, self.p["Pr"], self.p["Pr"]] if x0 is None else x0, dtype=float)

    def _friction(self, v):
        p = self.p
        f_mixed = p["Fc"] + (p["Fs"] - p["Fc"]) * np.exp(-((v / p["vs"]) ** 2))
        return f_mixed * np.tanh(p["gamma"] * v) + p["sigma"] * v

    def _env_force(self, x, v):
        p = self.p
        f = 0.0
        if x > p.get("x_work", 1.5):
            f += p.get("K_env", 0.0) * (x - p["x_work"]) + p.get("B_env", 0.0) * v
        if x >= p["L"]:
            f += 1e10 * (x - p["L"]) + 1e6 * v
        elif x <= 0.0:
            f += 1e10 * x + 1e6 * v
        return f

    def _beta_eff(self, p_val):
        scale = 0.001 + 0.999 * 0.5 * (np.tanh((p_val - 1e5) / 5e4) + 1.0)
        return self.p["beta_e"] * scale

    def f(self, t, x, u):
        xp, vp, p1, p2 = x
        p = self.p
        u_eff = np.sign(u) * (abs(u) - p["deadzone"]) if abs(u) > p["deadzone"] else 0.0
        xv = u_eff * p["xv_max"]
        a_v = p["Cd"] * p["w"] * abs(xv)
        if u_eff >= 0.0:
            q1 = a_v * np.sqrt(2.0 / p["rho"] * abs(p["Ps"] - p1)) * np.sign(p["Ps"] - p1)
            q2 = -a_v * np.sqrt(2.0 / p["rho"] * abs(p2 - p["Pr"])) * np.sign(p2 - p["Pr"])
        else:
            q1 = -a_v * np.sqrt(2.0 / p["rho"] * abs(p1 - p["Pr"])) * np.sign(p1 - p["Pr"])
            q2 = a_v * np.sqrt(2.0 / p["rho"] * abs(p["Ps"] - p2)) * np.sign(p["Ps"] - p2)
        v1 = max(p["V0_1"] + p["A1"] * xp, 1e-6)
        v2 = max(p["V0_2"] + p["A2"] * (p["L"] - xp), 1e-6)
        leak = p["C_ip"] * (p1 - p2)
        dp1 = (self._beta_eff(p1) / v1) * (q1 - p["A1"] * vp - leak - p["C_ep"] * p1)
        dp2 = (self._beta_eff(p2) / v2) * (q2 + p["A2"] * vp + leak - p["C_ep"] * p2)
        dv = (p1 * p["A1"] - p2 * p["A2"] - self._friction(vp) - self._env_force(xp, vp)) / p["mass"]
        return [vp, dv, dp1, dp2]


class ChirpSignal:
    """可序列化对数扫频持续激励信号 (1~10 Hz)。"""
    def __init__(self, t_seq, f0=1.0, f1=10.0, amp=0.15, bias=0.30):
        self.t_end = float(t_seq[-1])
        self.f0 = float(f0)
        self.f1 = float(f1)
        self.amp = float(amp)
        self.bias = float(bias)
        self.k = (self.f1 / self.f0) ** (1.0 / self.t_end)

    def __call__(self, t):
        phase = 2.0 * np.pi * self.f0 * (self.k ** t - 1.0) / np.log(self.k)
        return self.bias + self.amp * np.sin(phase)


class StepSignal:
    """可序列化阶跃盲测激励信号。"""
    def __init__(self, level=0.45):
        self.level = float(level)

    def __call__(self, t):
        return self.level


def simulate_twin(params, u_func, t_eval, x0, rtol=1e-4, atol=1e-7):
    twin = FastHydraulicTwin(params, x0=x0)
    try:
        sol = solve_ivp(
            fun=lambda t, x: twin.f(t, x, u_func(t)),
            t_span=(float(t_eval[0]), float(t_eval[-1])),
            y0=twin.x,
            method="Radau",
            t_eval=t_eval,
            rtol=rtol,
            atol=atol,
        )
        if not sol.success or sol.y.shape[1] != len(t_eval) or not np.all(np.isfinite(sol.y)):
            return None
        return sol.y.T
    except Exception:
        return None


class _DEObjectiveWrapper:
    """支持 Windows 多进程池 pickle 的无量纲多物理量加权 RMSE 目标函数。"""
    def __init__(self, base_config, u_func, t_seq, y_meas, x0, weights=(1.0, 0.2, 1.5, 1.0)):
        self.base_config = base_config
        self.u_func = u_func
        self.t_seq = t_seq
        self.y_meas = y_meas
        self.x0 = x0
        self.weights = weights

    def __call__(self, u_norm):
        params = theta_to_params(u_norm, self.base_config)
        y_sim = simulate_twin(params, self.u_func, self.t_seq, self.x0)
        if y_sim is None:
            return 1e6
        e0 = (y_sim[:, 0] - self.y_meas[:, 0]) / S_DISP
        e1 = (y_sim[:, 1] - self.y_meas[:, 1]) / S_VEL
        e2 = (y_sim[:, 2] - self.y_meas[:, 2]) / S_PRES
        e3 = (y_sim[:, 3] - self.y_meas[:, 3]) / S_PRES
        wx, wv, wp1, wp2 = self.weights
        loss = (
            wx * np.mean(e0 ** 2)
            + wv * np.mean(e1 ** 2)
            + wp1 * np.mean(e2 ** 2)
            + wp2 * np.mean(e3 ** 2)
        )
        return float(np.sqrt(loss)) if np.isfinite(loss) else 1e6


def compute_bode(params, freqs, u_amp=0.03, u_bias=0.30, cycles=10, fit_cycles=4, spp=80):
    """基于正弦扫频谐波提取计算 P1/u 幅频 (dB) 与相频 (deg) 特性。"""
    mag_db, phase_deg = [], []
    for f in freqs:
        w = 2.0 * np.pi * f
        dt = 1.0 / (f * spp)
        t_arr = np.arange(0.0, cycles / f, dt)
        twin = FastHydraulicTwin(params, x0=[0.0, 0.0, params["Pr"], params["Pr"]])
        try:
            sol = solve_ivp(
                fun=lambda t, x, _w=w: twin.f(t, x, u_bias + u_amp * np.sin(_w * t)),
                t_span=(0.0, float(t_arr[-1])),
                y0=twin.x,
                method="Radau",
                rtol=1e-5,
                atol=1e-8,
                max_step=dt,
                t_eval=t_arr,
            )
            if not sol.success or len(sol.t) < 10:
                mag_db.append(np.nan)
                phase_deg.append(np.nan)
                continue
            n = min(len(t_arr), int(fit_cycles * spp))
            tt = sol.t[-n:]
            yy = sol.y[2, -n:]
            uu = u_bias + u_amp * np.sin(w * tt)
            m_mat = np.column_stack([np.ones_like(tt), np.sin(w * tt), np.cos(w * tt)])
            cy, *_ = np.linalg.lstsq(m_mat, yy, rcond=None)
            cu, *_ = np.linalg.lstsq(m_mat, uu, rcond=None)
            yc = cy[1] - 1j * cy[2]
            uc = cu[1] - 1j * cu[2]
            gain = abs(yc) / max(abs(uc), 1e-12)
            mag_db.append(float(20.0 * np.log10(max(gain, 1e-15))))
            phase_deg.append(float(np.angle(yc / uc, deg=True)))
        except Exception:
            mag_db.append(np.nan)
            phase_deg.append(np.nan)
    return np.asarray(mag_db), np.asarray(phase_deg)


class DEParameterIdentifier:
    """第 2.3 节差分进化参数反演、跨工况时域盲测与频域验证封装类。"""
    def __init__(self, seed: int = SEED, maxiter: int = 16, popsize: int = 12):
        self.seed = seed
        self.maxiter = maxiter
        self.popsize = popsize
        self.base_config = {
            "A1": 0.01, "A2": 0.005, "L": 1.0, "V0_1": 0.001, "V0_2": 0.001,
            "mass": 500.0, "Ps": 21e6, "Pr": 1e5, "rho": 870.0,
            "Cd": 0.62, "w": 0.02, "xv_max": 0.005, "deadzone": 0.05,
            "Fs": 20000.0, "vs": 0.05, "gamma": 500.0,
            "x_work": 1.5, "K_env": 0.0, "B_env": 0.0,
        }
        self.true_params = {"beta_e": 8.0e8, "C_ip": 5.0e-12, "sigma": 20000.0, "Fc": 15000.0}
        self.nominal_params = {"beta_e": 1.4e9, "C_ip": 1.0e-13, "sigma": 1000.0, "Fc": 1000.0}
        self.cache_path = MODELS_DIR / f"de_ident_result_{self.seed:04d}.json"

    def run(self, save_fig: bool = True, reuse_cache: bool = False):
        set_global_seed(self.seed)
        ensure_directories()

        true_cfg = {**self.base_config, **self.true_params}
        nom_cfg = {**self.base_config, **self.nominal_params}
        theta_true = np.array([self.true_params[k] for k in THETA_NAMES], dtype=float)
        theta_nom = np.array([self.nominal_params[k] for k in THETA_NAMES], dtype=float)

        # 步骤 1：1~10 Hz 对数扫频激励采集带噪训练数据（严格使用 SEED=795）
        dt_sample = 0.02
        sim_time = 2.5
        t_seq = np.linspace(0.0, sim_time, int(sim_time / dt_sample))
        u_chirp = ChirpSignal(t_seq, f0=1.0, f1=10.0, amp=0.15, bias=0.30)
        x0 = [0.0, 0.0, 1e5, 1e5]

        y_true_train = simulate_twin(true_cfg, u_chirp, t_seq, x0)
        rng = np.random.default_rng(self.seed)
        y_meas = y_true_train.copy()
        y_meas[:, 0] += rng.normal(0.0, 0.05 * S_DISP, size=len(t_seq))
        y_meas[:, 1] += rng.normal(0.0, 0.05 * S_VEL, size=len(t_seq))
        y_meas[:, 2] += rng.normal(0.0, 0.05 * S_PRES, size=len(t_seq))
        y_meas[:, 3] += rng.normal(0.0, 0.05 * S_PRES, size=len(t_seq))

        # 步骤 2：差分进化全局寻优（SEED=795）
        if reuse_cache and self.cache_path.exists():
            cached = json.loads(self.cache_path.read_text(encoding="utf-8"))
            u_opt = np.array(cached["u_opt"], dtype=float)
            obj_val = float(cached["obj_val"])
            nit = int(cached["nit"])
            nfev = int(cached["nfev"])
            print(f">> [第 2.3 节] 载入 SEED={self.seed} DE 缓存结果: obj={obj_val:.6f}")
        else:
            print(f">> [第 2.3 节] 启动差分进化全局参数反演 (SEED={self.seed}, maxiter={self.maxiter}, popsize={self.popsize})...")
            obj = _DEObjectiveWrapper(self.base_config, u_chirp, t_seq, y_meas, x0)
            result = differential_evolution(
                obj,
                bounds=[(0.0, 1.0)] * 4,
                strategy="best1bin",
                maxiter=self.maxiter,
                popsize=self.popsize,
                mutation=(0.5, 1.0),
                recombination=0.7,
                tol=1e-3,
                polish=False,
                workers=-1,
                updating="deferred",
                seed=self.seed,
                disp=False,
            )
            u_opt = result.x
            obj_val = float(result.fun)
            nit = int(result.nit)
            nfev = int(result.nfev)
            self.cache_path.write_text(
                json.dumps({"seed": self.seed, "u_opt": u_opt.tolist(), "obj_val": obj_val, "nit": nit, "nfev": nfev}, indent=2),
                encoding="utf-8",
            )

        theta_est = decode_theta(u_opt)
        est_cfg = theta_to_params(u_opt, self.base_config)

        # 步骤 3：跨工况泛化盲测 (45% 恒定阶跃, 1.8 s)
        dt_test = 0.002
        t_test = np.arange(0.0, 1.8 + dt_test / 2.0, dt_test)
        u_step = StepSignal(level=0.45)
        y_truth = simulate_twin(true_cfg, u_step, t_test, x0)
        y_nom_s = simulate_twin(nom_cfg, u_step, t_test, x0)
        y_est_s = simulate_twin(est_cfg, u_step, t_test, x0)

        rmse_x_nom = float(np.sqrt(np.mean((y_nom_s[:, 0] - y_truth[:, 0]) ** 2)))
        rmse_x_est = float(np.sqrt(np.mean((y_est_s[:, 0] - y_truth[:, 0]) ** 2)))
        rmse_p_nom = float(np.sqrt(np.mean((y_nom_s[:, 2] - y_truth[:, 2]) ** 2)) / 1e6)
        rmse_p_est = float(np.sqrt(np.mean((y_est_s[:, 2] - y_truth[:, 2]) ** 2)) / 1e6)

        # 步骤 4：1~80 Hz 波特图频域验证
        freqs = np.logspace(np.log10(1.0), np.log10(80.0), 22)
        mag_true, ph_true = compute_bode(true_cfg, freqs)
        mag_nom, ph_nom = compute_bode(nom_cfg, freqs)
        mag_est, ph_est = compute_bode(est_cfg, freqs)

        fig_step_path = FIGURES_DIR / "fig_ch4_blind_step.png"
        fig_bode_path = FIGURES_DIR / "fig_ch4_bode.png"
        if save_fig:
            self._plot_blind_step(t_test, y_truth, y_nom_s, y_est_s, rmse_x_nom, rmse_x_est, rmse_p_nom, rmse_p_est, fig_step_path)
            self._plot_bode(freqs, mag_true, ph_true, mag_nom, ph_nom, mag_est, ph_est, fig_bode_path)

        param_table = []
        for i, name in enumerate(THETA_NAMES):
            rel_err_pct = float((theta_est[i] - theta_true[i]) / theta_true[i] * 100.0)
            param_table.append({
                "name": name,
                "true": float(theta_true[i]),
                "nominal": float(theta_nom[i]),
                "identified": float(theta_est[i]),
                "rel_error_pct": round(rel_err_pct, 2),
            })

        return {
            "seed": self.seed,
            "de_objective": round(obj_val, 6),
            "de_iterations": nit,
            "de_evaluations": nfev,
            "parameters": param_table,
            "blind_test": {
                "p1_ss_true_mpa": round(float(np.mean(y_truth[-200:, 2]) / 1e6), 4),
                "p1_ss_nom_mpa": round(float(np.mean(y_nom_s[-200:, 2]) / 1e6), 4),
                "p1_ss_est_mpa": round(float(np.mean(y_est_s[-200:, 2]) / 1e6), 4),
                "rmse_x_nom_mm": round(rmse_x_nom * 1000.0, 2),
                "rmse_x_est_mm": round(rmse_x_est * 1000.0, 2),
                "rmse_p1_nom_mpa": round(rmse_p_nom, 4),
                "rmse_p1_est_mpa": round(rmse_p_est, 4),
                "disp_rmse_reduction_pct": round((1.0 - rmse_x_est / max(rmse_x_nom, 1e-12)) * 100.0, 2),
                "pres_rmse_reduction_pct": round((1.0 - rmse_p_est / max(rmse_p_nom, 1e-12)) * 100.0, 2),
            },
            "figure_step_path": str(fig_step_path),
            "figure_bode_path": str(fig_bode_path),
        }

    def _plot_blind_step(self, t, y_true, y_nom, y_est, rx_n, rx_e, rp_n, rp_e, fig_path):
        fig, axs = plt.subplots(2, 1, figsize=(11.6, 7.6), sharex=True)
        fig.patch.set_facecolor("white")
        fig.suptitle(
            f"第 2.3 节 差分进化参数反演 (SEED={self.seed}) 与 45% 阶跃跨工况时域泛化盲测",
            fontsize=12.5, fontweight="bold", y=0.968, color="#1a1a1a"
        )

        axs[0].plot(t, y_true[:, 0], color="#9ca3af", lw=4.2, alpha=0.65, label="物理真值轨迹 (Ground Truth)")
        axs[0].plot(t, y_nom[:, 0], color="#1f2937", ls="--", lw=1.8,
                    label=f"出厂标称模型（校准前，RMSE={rx_n*1000:.2f} mm）")
        axs[0].plot(t, y_est[:, 0], color="#1d4ed8", lw=2.2,
                    label=f"DE 参数反演模型（校准后，RMSE={rx_e*1000:.2f} mm）")
        axs[0].set_ylabel("活塞位移 $x_p$ (m)", fontsize=9.8, fontweight="bold")
        axs[0].legend(loc="lower right", fontsize=8.8, framealpha=0.95)
        axs[0].grid(True, ls=":", alpha=0.55)

        axs[1].plot(t, y_true[:, 2] / 1e6, color="#9ca3af", lw=4.2, alpha=0.65, label="物理真值轨迹 (Ground Truth)")
        axs[1].plot(t, y_nom[:, 2] / 1e6, color="#1f2937", ls="--", lw=1.8,
                    label=f"出厂标称模型（校准前，RMSE={rp_n:.3f} MPa）")
        axs[1].plot(t, y_est[:, 2] / 1e6, color="#dc2626", lw=2.2,
                    label=f"DE 参数反演模型（校准后，RMSE={rp_e:.3f} MPa）")
        axs[1].set_ylabel("无杆腔绝对压力 $P_1$ (MPa)", fontsize=9.8, fontweight="bold")
        axs[1].set_xlabel("盲测时间 t (s)   [跨工况激励：45% 恒定阶跃开度]", fontsize=9.8, fontweight="bold")
        axs[1].legend(loc="center right", fontsize=8.8, framealpha=0.95)
        axs[1].grid(True, ls=":", alpha=0.55)

        plt.subplots_adjust(left=0.08, right=0.97, top=0.91, bottom=0.09, hspace=0.14)
        fig.savefig(fig_path, dpi=220)
        plt.close(fig)

    def _plot_bode(self, freqs, m_t, p_t, m_n, p_n, m_e, p_e, fig_path):
        fig, axs = plt.subplots(2, 1, figsize=(11.2, 7.0), sharex=True)
        fig.patch.set_facecolor("white")
        fig.suptitle(
            f"第 2.3 节 频域波特图验证：有效体积模量 $\\beta_e$ 校准前后共振频带对比 (SEED={self.seed})",
            fontsize=12.3, fontweight="bold", y=0.968, color="#1a1a1a"
        )
        for ax, vt, vn, ve, ylabel in [
            (axs[0], m_t, m_n, m_e, "压力传递增益 $|P_1/u|$ (dB)"),
            (axs[1], p_t, p_n, p_e, "相位角 (deg)"),
        ]:
            ax.semilogx(freqs, vt, "k-o", ms=4.5, lw=2.0, label="虚拟物理真值 ($\\beta_e=800\\,\\mathrm{MPa}$)")
            ax.semilogx(freqs, vn, "b--s", ms=4.2, lw=1.6, label="出厂标称模型 ($\\beta_e=1400\\,\\mathrm{MPa}$ 偏硬)")
            ax.semilogx(freqs, ve, "r-^", ms=4.5, lw=1.9, label="DE 辨识校准模型 (共振频带吻合)")
            ax.set_ylabel(ylabel, fontsize=9.6, fontweight="bold")
            ax.grid(True, which="both", ls=":", alpha=0.55)
            ax.legend(fontsize=8.6, framealpha=0.94)
        axs[1].set_xlabel("激励频率 f (Hz)", fontsize=9.6, fontweight="bold")
        plt.subplots_adjust(left=0.09, right=0.97, top=0.905, bottom=0.095, hspace=0.14)
        fig.savefig(fig_path, dpi=220)
        plt.close(fig)


if __name__ == "__main__":
    from config_0795 import configure_matplotlib
    configure_matplotlib(non_interactive=True)
    res = DEParameterIdentifier().run()
    from console_cn import print_result
    print_result("ch4_identification", res)
