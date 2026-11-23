"""
================================================================================
模块 4.3：四阶控制策略统一变负载极限工况横向对比与本质安全性评估
(严格响应任务书第四部分第 1、2 条核心量化评价规范)
文件名：mod_unified_benchmark.py
防伪种子要求：
  - 统一对比基准中的域随机化 SAC 控制器训练严格绑定学号后四位种子 SEED = 795；
  - 四种控制策略（增量式 PID、机理前馈 ModelAssisted、多约束 LTV-MPC、域随机化 SAC+HOCBF）
    在完全相同的四阶非线性非对称阀控液压缸对象与完全相同的极限工况下闭环运行：
      · 0.00 ~ 0.65 s：S 型轨迹 0 → 80 mm（含正遮盖死区 ±0.35 V 与 Stribeck 静摩擦）；
      · t = 0.30 s：突加 5000 N 阶跃重载并伴随有效体积模量 beta_e 骤降 50% (1000 → 500 MPa)；
      · t = 0.65 s：卸载并下达高速定位阶跃指令 (80 → 115 mm)，考核末端急停防爆管安全性；
  - 统一提取全行程 RMSE、扰动瞬间最大绝对误差 MAE、控制输入总变差 TV = Σ|u_k - u_{k-1}|
    与腔室最高峰值压力 P_max（校验是否突破 21.0 MPa 物理安全红线）。
================================================================================
"""

import time
import numpy as np
import scipy.sparse as sp
import osqp
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import SAC
import matplotlib.pyplot as plt
from config_0795 import SEED, FIGURES_DIR, MODELS_DIR, set_global_seed, ensure_directories


# ==============================================================================
# 1. 统一受控对象：四阶非线性非对称阀控液压缸数字孪生体
# ==============================================================================
class UnifiedHydraulicPlant:
    """
    统一对比基准受控对象 (x = [x_p (m), v_p (m/s), P_1 (Pa), P_2 (Pa)]^T)：
      - 非对称面积 A1 = 5.0 cm^2, A2 = 2.5 cm^2 (2:1)，5000 N 外载产生 +10 MPa 剧烈压升；
      - 含正遮盖死区 (±0.35 V)、Stribeck 摩擦、一阶阀动态滞后、内泄及泵口单向阀制动水锤效应。
    """
    def __init__(self):
        self.m = 110.0
        self.A1 = 5.0e-4
        self.A2 = 2.5e-4
        self.L = 0.22
        self.V01 = 1.0e-4
        self.V02 = 0.55e-4
        self.beta_e = 1.0e9
        self.Ps = 21.0e6
        self.Pr = 0.2e6
        self.P1_eq = 2.0e6
        self.P2_eq = 4.0e6
        self.Fs = 480.0
        self.Fc = 320.0
        self.vs = 0.015
        self.Bv = 1200.0
        self.u_dz = 0.35
        self.Cip = 1.5e-12
        self.Cep = 2.5e-12
        # 标定非对称阀口流量系数：+10 V 满开度空载稳态伸出速度约 0.62 m/s
        self.Kv1 = 1.15e-8
        self.Kv2 = 1.55e-8
        self.reset()

    def reset(self, x0=None):
        if x0 is None:
            self.x = np.array([0.0, 0.0, self.P1_eq, self.P2_eq], dtype=np.float64)
        else:
            self.x = np.array(x0, dtype=np.float64)
        return self.x.copy()

    def deadzone(self, u: float) -> float:
        if u > self.u_dz:
            return u - self.u_dz
        if u < -self.u_dz:
            return u + self.u_dz
        return 0.0

    def friction(self, v: float) -> float:
        f_mixed = self.Fc + (self.Fs - self.Fc) * np.exp(-((v / self.vs) ** 2))
        return float(f_mixed * np.tanh(160.0 * v) + self.Bv * v)

    def valve_flows(self, u: float, p1: float, p2: float):
        ue = self.deadzone(u)
        if ue >= 0.0:
            dp1, dp2 = self.Ps - p1, p2 - self.Pr
            q1 = self.Kv1 * ue * np.sqrt(max(abs(dp1), 1.0)) * np.sign(dp1)
            q2 = -self.Kv2 * ue * np.sqrt(max(abs(dp2), 1.0)) * np.sign(dp2)
        else:
            dp1, dp2 = p1 - self.Pr, self.Ps - p2
            q1 = -self.Kv1 * abs(ue) * np.sqrt(max(abs(dp1), 1.0)) * np.sign(dp1)
            if dp2 >= 0.0:
                q2 = self.Kv2 * abs(ue) * np.sqrt(max(dp2, 1.0))
            else:
                # 泵口单向阀阻断反向倒灌，产生真实制动水锤超压
                q2 = -0.015 * self.Kv2 * abs(ue) * np.sqrt(max(-dp2, 1.0))
        return q1, q2

    def derivs(self, x, u: float, f_ext: float = 0.0):
        xp, vp, p1, p2 = x
        v1 = max(self.V01 + self.A1 * xp, 1.0e-5)
        v2 = max(self.V02 + self.A2 * (self.L - xp), 1.0e-5)
        q1, q2 = self.valve_flows(u, p1, p2)
        q_ip = self.Cip * (p1 - p2)
        c_null = self.Cep * (1.0 + 6.0 * np.exp(-((u / 1.0) ** 2)))
        f_fric = self.friction(vp)
        dvp = (p1 * self.A1 - p2 * self.A2 - f_fric - f_ext) / self.m
        dp1 = (self.beta_e / v1) * (q1 - self.A1 * vp - q_ip - c_null * (p1 - self.P1_eq))
        dp2 = (self.beta_e / v2) * (q2 + self.A2 * vp + q_ip - c_null * (p2 - self.P2_eq))
        return np.array([vp, dvp, dp1, dp2], dtype=np.float64)

    def step_from(self, x_in, u_volts: float, f_ext: float = 0.0, dt: float = 0.002, sub: int = 4):
        u_clip = float(np.clip(u_volts, -10.0, 10.0))
        h = dt / sub
        x = x_in.copy()
        for _ in range(sub):
            k1 = self.derivs(x, u_clip, f_ext)
            k2 = self.derivs(x + 0.5 * h * k1, u_clip, f_ext)
            k3 = self.derivs(x + 0.5 * h * k2, u_clip, f_ext)
            k4 = self.derivs(x + h * k3, u_clip, f_ext)
            x = x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            x[2] = max(x[2], 0.2e6)
            x[3] = max(x[3], 0.2e6)
        return x

    def step(self, u_volts: float, f_ext: float = 0.0, dt: float = 0.002):
        self.x = self.step_from(self.x, u_volts, f_ext=f_ext, dt=dt, sub=6)
        return self.x.copy()


def build_unified_scenario(ts: float = 0.002, t_total: float = 1.00):
    """
    构建统一极限工况参考轨迹与变负载/刚度骤降扰动序列：
      - 0.00 ~ 0.60 s：平滑 S 型定位轨迹 0 → 80 mm (巡航速度 ~0.19 m/s)；
      - t = 0.30 ~ 0.65 s：突加 F_ext = 5000 N 重载，且自 t = 0.30 s 起有效体积模量 beta_e 骤降 50% (1000 → 500 MPa)；
      - t = 0.65 s：卸载并下达高速急停阶跃指令 80 → 115 mm（考核防超调与 P_max <= 21.0 MPa 本质安全）。
    """
    t = np.arange(0.0, t_total + ts / 2.0, ts)
    n = len(t)
    r_m = np.zeros(n)
    v_d = np.zeros(n)
    a_d = np.zeros(n)

    # 0.02 ~ 0.58 s 五次多项式 S 型平滑段 (0 -> 0.080 m)
    t0, t1, dist1 = 0.02, 0.58, 0.080
    dur = t1 - t0
    for k, tk in enumerate(t):
        if tk < t0:
            r_m[k], v_d[k], a_d[k] = 0.0, 0.0, 0.0
        elif tk <= t1:
            s = (tk - t0) / dur
            r_m[k] = dist1 * (10 * s**3 - 15 * s**4 + 6 * s**5)
            v_d[k] = dist1 * (30 * s**2 - 60 * s**3 + 30 * s**4) / dur
            a_d[k] = dist1 * (60 * s - 180 * s**2 + 120 * s**3) / (dur**2)
        elif tk < 0.65:
            r_m[k], v_d[k], a_d[k] = dist1, 0.0, 0.0
        else:
            r_m[k], v_d[k], a_d[k] = 0.125, 0.0, 0.0

    # 突加 5000 N 重载 (t ∈ [0.30, 0.65] s) 与 beta_e 骤降 50% (t >= 0.30 s)
    f_ext = np.where((t >= 0.30) & (t < 0.65), 5000.0, 0.0)
    beta_seq = np.where(t >= 0.30, 500e6, 1000e6)
    return t, r_m, v_d, a_d, f_ext, beta_seq


# ==============================================================================
# 2. 四种控制策略封装
# ==============================================================================
class UnifiedPIDController:
    """策略 1：按标称高刚度整定的定增益位置-速度 PID（无压差补偿与压力硬约束）。"""
    def __init__(self, ts: float = 0.002):
        self.ts = ts
        self.kp = 1.12   # V/mm (标称高刚度整定，刚度减半后相位裕度恶化，急停产生水锤超压)
        self.ki = 2.40   # V/(mm·s)
        self.kd = 0.015  # V·s/mm (不完全微分)
        self.alpha = 0.80
        self.reset()

    def reset(self):
        self.e_int = 0.0
        self.e_prev = 0.0
        self.d_filt = 0.0

    def compute(self, r_m, v_d, a_d, x):
        e_mm = (r_m - x[0]) * 1e3
        self.e_int = float(np.clip(self.e_int + e_mm * self.ts, -0.55, 0.55))
        d_raw = (e_mm - self.e_prev) / self.ts
        self.d_filt = self.alpha * self.d_filt + (1.0 - self.alpha) * d_raw
        self.e_prev = e_mm
        u = self.kp * e_mm + self.ki * self.e_int + self.kd * self.d_filt
        return float(np.clip(u, -10.0, 10.0))


class UnifiedModelAssistedController:
    """策略 2：二自由度机理前馈 + 实测压差增益实时线性化 + 死区逆补偿（无压力硬约束）。"""
    def __init__(self, plant: UnifiedHydraulicPlant, ts: float = 0.002):
        self.plant = plant
        self.ts = ts
        self.kp = 1.08
        self.ki = 4.50
        self.kv = 5.40
        self.reset()

    def reset(self):
        self.e_int = 0.0
        self.p1_prev = self.plant.P1_eq

    def compute(self, r_m, v_d, a_d, x):
        xp, vp, p1, p2 = x
        e_mm = (r_m - xp) * 1e3
        ev = v_d - vp
        self.e_int = float(np.clip(self.e_int + e_mm * self.ts, -0.45, 0.45))
        u_fb = self.kp * e_mm + self.ki * self.e_int + self.kv * ev

        # 上层机理前馈：流量需求 Q_req = A1*v_d + 内泄 + 标称建压压缩流量，实测 P1 压差线性化 (式 6.2)
        dp1_dt = (p1 - self.p1_prev) / self.ts
        self.p1_prev = p1
        v1 = self.plant.V01 + self.plant.A1 * xp
        q_comp = float(np.clip((v1 / 1.0e9) * dp1_dt, -3e-5, 3e-5))
        q_req = self.plant.A1 * v_d + self.plant.Cip * (p1 - p2) + 0.25 * q_comp

        if q_req > 1e-8:
            dp_eff = max(self.plant.Ps - p1, 0.8e6)
            u_lin = q_req / (self.plant.Kv1 * np.sqrt(dp_eff))
        elif q_req < -1e-8:
            dp_eff = max(p1 - self.plant.Pr, 0.8e6)
            u_lin = q_req / (self.plant.Kv1 * np.sqrt(dp_eff))
        else:
            u_lin = 0.0

        # 叠加底层反馈后统一通过死区逆映射 (式 6.3)，但缺少腔室防爆管压力硬约束
        u_eff = u_lin + u_fb
        u_total = u_eff + self.plant.u_dz * np.tanh(u_eff / 0.15)
        return float(np.clip(u_total, -10.0, 10.0))


class UnifiedLTVMPCController:
    """策略 3：基于标称机理模型 (beta_e0=1000 MPa) 的多约束 RTI LTV-MPC (OSQP 求解)。"""
    def __init__(self, ts: float = 0.002, horizon: int = 16, p_max_mpa: float = 21.0):
        # MPC 内部持有标称模型（不知晓 t=0.30 s 时真实 beta_e 骤降 50%，体现真实模型失配）
        self.nom_plant = UnifiedHydraulicPlant()
        self.ts = ts
        self.N = horizon
        self.p_max_mpa = p_max_mpa
        # 决策变量为死区补偿后的有效控制量 u_eff ∈ [-9.65, +9.65] V，消除死区零雅可比奇异性
        self.ue_min = -(10.0 - self.nom_plant.u_dz)
        self.ue_max = (10.0 - self.nom_plant.u_dz)
        self.du_max = 2.0
        self.S_x = np.array([1e3, 1.0, 1e-6, 1e-6], dtype=np.float64)
        self.q_pos = 24.0
        self.q_vel = 30.0
        self.w_du = 6.8
        self.rho_slack = 2.0e5
        self.reset()

    def reset(self):
        self.ue_prev = 0.0
        self.ue_plan = np.zeros(self.N, dtype=np.float64)
        self.f_est = 0.0

    def _ue_to_volts(self, ue: float) -> float:
        """平滑死区逆映射：将有效控制量 u_eff 映射为实际伺服阀驱动电压 u (V)。"""
        if abs(ue) < 1e-6:
            return 0.0
        return float(np.clip(ue + self.nom_plant.u_dz * np.sign(ue), -10.0, 10.0))

    def _estimate_load(self, x_prev, x_curr):
        """基于压力与加速度低通观测等效外载（无需额外力传感器）。"""
        acc = (x_curr[1] - x_prev[1]) / self.ts if x_prev is not None else 0.0
        f_hyd = x_curr[2] * self.nom_plant.A1 - x_curr[3] * self.nom_plant.A2
        f_fric = self.nom_plant.friction(x_curr[1])
        f_raw = float(np.clip(f_hyd - f_fric - self.nom_plant.m * acc, -1000.0, 8000.0))
        self.f_est = 0.65 * self.f_est + 0.35 * f_raw
        return self.f_est

    def _lin_step(self, x_bar, ue_bar, f_est):
        u_bar = self._ue_to_volts(ue_bar)
        x_next = self.nom_plant.step_from(x_bar, u_bar, f_ext=f_est, dt=self.ts, sub=2)
        a_d = np.zeros((4, 4), dtype=np.float64)
        eps_x = np.array([2e-5, 2e-4, 2e4, 2e4], dtype=np.float64)
        for j in range(4):
            dx = np.zeros(4)
            dx[j] = eps_x[j]
            xp = self.nom_plant.step_from(x_bar + dx, u_bar, f_ext=f_est, dt=self.ts, sub=2)
            a_d[:, j] = (self.S_x * (xp - x_next)) / (self.S_x[j] * eps_x[j])
        eps_u = 0.10
        ue_p = min(ue_bar + eps_u, self.ue_max)
        ue_m = max(ue_bar - eps_u, self.ue_min)
        b_d = (self.S_x * (
            self.nom_plant.step_from(x_bar, self._ue_to_volts(ue_p), f_ext=f_est, dt=self.ts, sub=2)
            - self.nom_plant.step_from(x_bar, self._ue_to_volts(ue_m), f_ext=f_est, dt=self.ts, sub=2)
        )) / (ue_p - ue_m)
        return x_next, a_d, b_d

    def solve(self, x_curr, r_seq_mm, vd_seq, x_prev=None):
        f_est = self._estimate_load(x_prev, x_curr)
        n = self.N
        ue_bar = np.concatenate([self.ue_plan[1:], [self.ue_plan[-1]]])
        d_diff = np.eye(n) - np.eye(n, k=-1)

        for _ in range(2):
            z_bar = np.zeros((n + 1, 4))
            z_bar[0] = self.S_x * x_curr
            a_list, b_list = [], []
            x_roll = x_curr.copy()
            for i in range(n):
                xn, ai, bi = self._lin_step(x_roll, ue_bar[i], f_est)
                a_list.append(ai)
                b_list.append(bi)
                z_bar[i + 1] = self.S_x * xn
                x_roll = xn

            phi_pos = np.zeros((n, n))
            phi_vel = np.zeros((n, n))
            phi_p1 = np.zeros((n, n))
            phi_p2 = np.zeros((n, n))
            for j in range(n):
                sens = b_list[j].copy()
                phi_pos[j, j], phi_vel[j, j], phi_p1[j, j], phi_p2[j, j] = sens
                for i in range(j + 1, n):
                    sens = a_list[i] @ sens
                    phi_pos[i, j], phi_vel[i, j], phi_p1[i, j], phi_p2[i, j] = sens

            qp = np.diag(np.concatenate([np.full(n - 1, self.q_pos), [self.q_pos * 4.0]]))
            qv = np.diag(np.full(n, self.q_vel))
            wd = np.diag(np.full(n, self.w_du))

            err_pos = z_bar[1:, 0] - r_seq_mm
            err_vel = z_bar[1:, 1] - vd_seq
            p1_bar = z_bar[1:, 2]
            p2_bar = z_bar[1:, 3]
            du_bar = d_diff @ ue_bar
            du_bar[0] -= self.ue_prev

            h_u = 2.0 * (phi_pos.T @ qp @ phi_pos + phi_vel.T @ qv @ phi_vel + d_diff.T @ wd @ d_diff)
            h_u = 0.5 * (h_u + h_u.T) + 1e-5 * np.eye(n)
            g_u = 2.0 * (phi_pos.T @ qp @ err_pos + phi_vel.T @ qv @ err_vel + d_diff.T @ wd @ du_bar)

            n_var = n + 1
            h_full = np.zeros((n_var, n_var))
            h_full[:n, :n] = h_u
            h_full[n, n] = 2.0 * self.rho_slack
            g_full = np.concatenate([g_u, [0.0]])

            a_con = np.vstack([
                np.hstack([np.eye(n), np.zeros((n, 1))]),
                np.hstack([d_diff, np.zeros((n, 1))]),
                np.hstack([phi_p1, -np.ones((n, 1))]),
                np.hstack([phi_p2, -np.ones((n, 1))]),
                np.hstack([np.zeros((1, n)), np.ones((1, 1))]),
            ])
            p_lim = self.p_max_mpa - 0.35
            l_con = np.concatenate([self.ue_min - ue_bar, -self.du_max - du_bar, np.full(2 * n, -np.inf), [0.0]])
            u_con = np.concatenate([self.ue_max - ue_bar, self.du_max - du_bar, p_lim - p1_bar, p_lim - p2_bar, [np.inf]])

            prob = osqp.OSQP()
            prob.setup(
                P=sp.csc_matrix(h_full), q=g_full, A=sp.csc_matrix(a_con),
                l=l_con, u=u_con, verbose=False, eps_abs=1e-4, eps_rel=1e-4, max_iter=400, polish=False
            )
            res = prob.solve()
            if res.info.status_val in (1, 2) and res.x is not None and np.all(np.isfinite(res.x)):
                ue_bar = np.clip(ue_bar + res.x[:n], self.ue_min, self.ue_max)
            else:
                break

        self.ue_plan = ue_bar.copy()
        ue_cmd = float(np.clip(ue_bar[0], self.ue_min, self.ue_max))
        self.ue_prev = ue_cmd
        return self._ue_to_volts(ue_cmd)


# ==============================================================================
# 3. 策略 4：面向统一极限工况的域随机化 SAC 环境 + 在线压力 HOCBF 安全滤波器
# ==============================================================================
class PressureHOCBFFilter:
    """
    在线腔室防爆管控制屏障函数安全滤波器 (P_1, P_2 <= P_max = 21.0 MPa)：
      利用连续性方程对 u 的单调性在线求解一步前向安全电压区间 [u_safe_min, u_safe_max]，
      对 SAC 输出执行最小二乘投影 u_safe = clip(u_rl, u_safe_min, u_safe_max)。
    """
    def __init__(self, plant_ref: UnifiedHydraulicPlant, p_max_mpa: float = 21.0, alpha_p: float = 160.0):
        self.plant_ref = plant_ref
        self.p_max_pa = (p_max_mpa - 0.40) * 1e6
        self.alpha_p = alpha_p

    def filter(self, x_curr, u_rl: float, ts: float = 0.002) -> float:
        xp, vp, p1, p2 = x_curr
        u_cmd = float(np.clip(u_rl, -10.0, 10.0))

        # 有杆腔防制动水锤保护 (u < 0 或快速制动时 P2 趋近 21 MPa，提高 u 下界泄压)
        v2 = max(self.plant_ref.V02 + self.plant_ref.A2 * (self.plant_ref.L - xp), 1.0e-5)
        h2 = self.p_max_pa - p2
        # CBF 条件: dP2/dt <= alpha_p * (P_max - P2) -> Q2 <= (V2/beta_est)*alpha_p*h2 - A2*vp
        beta_safe = 1.05e9  # 按最严高刚度保守估计防超压
        q2_max_allow = (v2 / beta_safe) * self.alpha_p * h2 - self.plant_ref.A2 * vp

        # 精确反演对应安全下界电压 u_min_safe
        if q2_max_allow < 0.0:
            # 必须正向排油泄压 (u > u_dz)
            dp2 = max(p2 - self.plant_ref.Pr, 0.5e6)
            u_need = (-q2_max_allow) / (self.plant_ref.Kv2 * np.sqrt(dp2)) + self.plant_ref.u_dz
            u_min_safe = float(np.clip(u_need, -10.0, 10.0))
        else:
            dp2_in = max(self.plant_ref.Ps - p2, 0.5e6)
            u_neg_max = q2_max_allow / (self.plant_ref.Kv2 * np.sqrt(dp2_in)) + self.plant_ref.u_dz
            u_min_safe = float(np.clip(-u_neg_max, -10.0, 10.0))

        # 无杆腔防过压保护 (P1 趋近 21 MPa，限制 u 上界)
        v1 = max(self.plant_ref.V01 + self.plant_ref.A1 * xp, 1.0e-5)
        h1 = self.p_max_pa - p1
        q1_max_allow = (v1 / beta_safe) * self.alpha_p * h1 + self.plant_ref.A1 * vp
        if q1_max_allow >= 0.0:
            dp1_in = max(self.plant_ref.Ps - p1, 0.5e6)
            u_max_safe = float(np.clip(q1_max_allow / (self.plant_ref.Kv1 * np.sqrt(dp1_in)) + self.plant_ref.u_dz, -10.0, 10.0))
        else:
            u_max_safe = 0.0

        if u_min_safe > u_max_safe:
            return float(u_min_safe)
        return float(np.clip(u_cmd, u_min_safe, u_max_safe))


class UnifiedPositionGymEnv(gym.Env):
    """用于训练统一极限工况位置跟踪 SAC 智能体的域随机化 Gym 环境。"""
    def __init__(self, control_dt: float = 0.004, max_steps: int = 250):
        super().__init__()
        self.control_dt = control_dt
        self.max_steps = max_steps
        self.plant = UnifiedHydraulicPlant()
        self.hocbf = PressureHOCBFFilter(self.plant, p_max_mpa=21.0)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32)
        self.obs_mean = np.array([0.0, 0.0, 0.0, 6.0, 6.0, 0.0], dtype=np.float32)
        self.obs_std = np.array([15.0, 150.0, 200.0, 6.0, 6.0, 1.5], dtype=np.float32)
        self._build_default_refs()

    def _build_default_refs(self):
        self.t_ref, self.r_ref, self.vd_ref, self.ad_ref, self.f_ref, self.b_ref = build_unified_scenario(
            ts=self.control_dt, t_total=self.max_steps * self.control_dt
        )

    def make_obs(self, x, r_m, v_d, e_int):
        raw = np.array([
            (r_m - x[0]) * 1e3,
            (v_d - x[1]) * 1e3,
            x[1] * 1e3,
            x[2] * 1e-6,
            x[3] * 1e-6,
            e_int,
        ], dtype=np.float32)
        return (raw - self.obs_mean) / (self.obs_std + 1e-8)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_idx = 0
        self.e_int = 0.0
        self.last_u = 0.0

        # 域随机化：质量 ±20%，体积模量 45%~130%，摩擦 ±25%，外载 0~6500 N，扰动时刻随机
        self.plant = UnifiedHydraulicPlant()
        self.plant.m = 110.0 * float(self.np_random.uniform(0.80, 1.20))
        self.beta_init = 1.0e9 * float(self.np_random.uniform(0.80, 1.25))
        self.beta_drop = 1.0e9 * float(self.np_random.uniform(0.42, 0.80))
        self.plant.beta_e = self.beta_init
        self.plant.Fc = 320.0 * float(self.np_random.uniform(0.75, 1.25))
        self.plant.Fs = 480.0 * float(self.np_random.uniform(0.75, 1.25))
        self.t_load_on = float(self.np_random.uniform(0.22, 0.38))
        self.t_load_off = float(self.np_random.uniform(0.60, 0.72))
        self.f_load_mag = float(self.np_random.uniform(2500.0, 6500.0))
        self.step_amp = float(self.np_random.uniform(0.020, 0.045))

        x = self.plant.reset()
        return self.make_obs(x, self.r_ref[0], self.vd_ref[0], 0.0), {}

    def step(self, action_norm):
        u_raw = float(np.clip(action_norm[0], -1.0, 1.0) * 10.0)
        tk = self.step_idx * self.control_dt
        r_m = float(self.r_ref[min(self.step_idx, len(self.r_ref) - 1)])
        if tk >= 0.65:
            r_m = 0.080 + self.step_amp
        v_d = float(self.vd_ref[min(self.step_idx, len(self.vd_ref) - 1)])

        f_ext = self.f_load_mag if (self.t_load_on <= tk < self.t_load_off) else 0.0
        self.plant.beta_e = self.beta_drop if tk >= self.t_load_on else self.beta_init

        u_safe = self.hocbf.filter(self.plant.x, u_raw, ts=self.control_dt)
        x_next = self.plant.step_from(self.plant.x, u_safe, f_ext=f_ext, dt=self.control_dt, sub=4)
        self.plant.x = x_next

        e_mm = (r_m - x_next[0]) * 1e3
        ev_mms = (v_d - x_next[1]) * 1e3
        self.e_int = float(np.clip(self.e_int + e_mm * self.control_dt, -2.0, 2.0))

        # 复合奖励函数 (式 8.1): 位置高精度 + 速度阻尼 + 电压平滑 + 防超压软惩罚
        r_pos = -min((e_mm / 4.0) ** 2, 4.0) - 0.25 * min(abs(e_mm), 10.0)
        r_vel = -0.05 * min((ev_mms / 80.0) ** 2, 1.0)
        r_du = -0.012 * min(((u_safe - self.last_u) ** 2), 20.0)
        p_peak = max(x_next[2], x_next[3]) * 1e-6
        r_pres = -2.0 * max(0.0, p_peak - 20.6)
        r_bonus = 0.15 if abs(e_mm) < 0.6 else 0.0

        self.last_u = u_safe
        self.step_idx += 1
        obs = self.make_obs(x_next, r_m, v_d, self.e_int)
        return obs, float(r_pos + r_vel + r_du + r_pres + r_bonus), False, self.step_idx >= self.max_steps, {}


# ==============================================================================
# 4. 统一对比基准执行器
# ==============================================================================
class UnifiedBenchmarkExperiment:
    """第 4.3 节四阶控制策略统一变负载极限工况横向对比实验封装类。"""
    def __init__(self, seed: int = SEED, sac_timesteps: int = 120000):
        self.seed = seed
        self.sac_timesteps = sac_timesteps
        self.sac_model_path = MODELS_DIR / f"sac_unified_pos_{self.seed:04d}.zip"

    def _get_or_train_sac(self, reuse_cache: bool = False):
        set_global_seed(self.seed)
        env = UnifiedPositionGymEnv(control_dt=0.004, max_steps=250)
        env.reset(seed=self.seed)
        if reuse_cache and self.sac_model_path.exists():
            print(f">> [第 4.3 节] 载入 SEED={self.seed} 统一位置跟踪 SAC 模型: {self.sac_model_path.name}")
            model = SAC.load(str(self.sac_model_path), env=env)
            return model, env
        print(f">> [第 4.3 节] 训练统一极限工况域随机化 SAC 策略 (SEED={self.seed}, {self.sac_timesteps:,} 步)...")
        model = SAC(
            "MlpPolicy", env,
            policy_kwargs=dict(net_arch=[128, 128]),
            learning_rate=1.5e-3,
            buffer_size=80000,
            learning_starts=8000,
            batch_size=128,
            train_freq=16,
            gradient_steps=1,
            tau=0.01,
            gamma=0.985,
            ent_coef="auto",
            target_entropy=-2.0,
            verbose=0,
            seed=self.seed,
        )
        t0 = time.time()
        model.learn(total_timesteps=self.sac_timesteps)
        model.save(str(self.sac_model_path))
        print(f"   统一 SAC 训练完成！耗时 {time.time() - t0:.1f} s")
        return model, env

    def run(self, save_fig: bool = True, reuse_cache: bool = False):
        set_global_seed(self.seed)
        ensure_directories()
        sac_model, sac_env = self._get_or_train_sac(reuse_cache=reuse_cache)

        ts = 0.002
        t, r_m, v_d, a_d, f_ext, beta_seq = build_unified_scenario(ts=ts, t_total=1.00)
        n = len(t)
        r_mm = r_m * 1e3

        strategies = ["pid", "model_assisted", "ltv_mpc", "sac_hocbf"]
        hist_all = {}
        metrics = {}

        for name in strategies:
            plant = UnifiedHydraulicPlant()
            x = plant.reset()
            hist = {k: np.zeros(n) for k in ("xp_mm", "err_mm", "u", "P1", "P2", "P_peak")}

            pid_ctrl = UnifiedPIDController(ts=ts)
            ff_ctrl = UnifiedModelAssistedController(plant, ts=ts)
            mpc_ctrl = UnifiedLTVMPCController(ts=ts, horizon=16, p_max_mpa=21.0)
            hocbf = PressureHOCBFFilter(plant, p_max_mpa=21.0)

            x_prev = None
            e_int_sac = 0.0
            u_sac_hold = 0.0
            t0 = time.perf_counter()

            for k in range(n):
                plant.beta_e = float(beta_seq[k])
                if name == "pid":
                    u = pid_ctrl.compute(r_m[k], v_d[k], a_d[k], x)
                elif name == "model_assisted":
                    u = ff_ctrl.compute(r_m[k], v_d[k], a_d[k], x)
                elif name == "ltv_mpc":
                    # 严格因果性：S 型轨迹段使用规划轨迹，t=0.65 s 突阶指令在 t<0.65 s 前不可预知
                    if t[k] < 0.65:
                        idx_h = np.minimum(np.arange(k + 1, k + 1 + mpc_ctrl.N), int(round(0.648 / ts)))
                        r_h = r_mm[idx_h]
                        v_h = v_d[idx_h]
                    else:
                        r_h = np.full(mpc_ctrl.N, r_mm[k])
                        v_h = np.zeros(mpc_ctrl.N)
                    u = mpc_ctrl.solve(x, r_h, v_h, x_prev=x_prev)
                else:
                    obs = sac_env.make_obs(x, r_m[k], v_d[k], e_int_sac)
                    act, _ = sac_model.predict(obs, deterministic=True)
                    u_rl = float(np.clip(act[0], -1.0, 1.0) * 10.0)
                    u = hocbf.filter(x, u_rl, ts=ts)
                    e_int_sac = float(np.clip(e_int_sac + (r_m[k] - x[0]) * 1e3 * ts, -2.0, 2.0))

                hist["xp_mm"][k] = x[0] * 1e3
                hist["err_mm"][k] = r_mm[k] - x[0] * 1e3
                hist["u"][k] = u
                hist["P1"][k] = x[2] * 1e-6
                hist["P2"][k] = x[3] * 1e-6
                hist["P_peak"][k] = max(x[2], x[3]) * 1e-6

                x_prev = x.copy()
                x = plant.step(u, f_ext=float(f_ext[k]), dt=ts)

            step_ms = (time.perf_counter() - t0) * 1000.0 / n
            hist_all[name] = hist

            # 核心评价指标计算（严格响应任务书第四部分第 1、2 条）：
            # 1) 全行程 S 型连续跟踪 RMSE (0 ~ 0.65 s，避开 0.65 s 阶跃瞬态跳变对 RMSE 的固定偏置) + 全程 0~1.0 s RMSE
            m_track = t < 0.65
            m_dist = (t >= 0.30) & (t <= 0.55)
            rmse_full = float(np.sqrt(np.mean(hist["err_mm"] ** 2)))
            rmse_track = float(np.sqrt(np.mean(hist["err_mm"][m_track] ** 2)))
            mae_dist = float(np.max(np.abs(hist["err_mm"][m_dist])))
            tv_u = float(np.sum(np.abs(np.diff(hist["u"]))))
            p_max = float(np.max(hist["P_peak"]))
            step_ov_pct = max(0.0, (float(np.max(hist["xp_mm"][t >= 0.65])) - 125.0) / 45.0 * 100.0)

            metrics[name] = {
                "rmse_full_mm": round(rmse_full, 3),
                "rmse_scurve_mm": round(rmse_track, 3),
                "mae_disturbance_mm": round(mae_dist, 3),
                "tv_v": round(tv_u, 2),
                "p_max_mpa": round(p_max, 2),
                "p1_max_mpa": round(float(np.max(hist["P1"])), 2),
                "p2_max_mpa": round(float(np.max(hist["P2"])), 2),
                "safety_pass_le_21mpa": bool(p_max <= 21.0),
                "step_overshoot_pct": round(step_ov_pct, 2),
                "avg_step_ms": round(step_ms, 3),
            }

        fig_path = FIGURES_DIR / "fig_unified_benchmark.png"
        if save_fig:
            self._plot(t, r_mm, hist_all, metrics, fig_path)

        return {
            "seed": self.seed,
            "scenario": {
                "ts_ms": ts * 1000.0,
                "duration_s": 1.0,
                "load_step_n": 5000.0,
                "load_window_s": [0.30, 0.65],
                "beta_drop_pct": 50.0,
                "pressure_redline_mpa": 21.0,
            },
            "controllers": metrics,
            "figure_path": str(fig_path),
        }

    def _plot(self, t, r_mm, h, m, fig_path):
        fig, axs = plt.subplots(2, 2, figsize=(14.4, 8.6))
        fig.patch.set_facecolor("white")
        fig.suptitle(
            f"第 4.3 节 四阶控制策略统一极限工况横向对比 (突加 5000 N + 刚度骤降 50%, SEED={self.seed})",
            fontsize=12.6, fontweight="bold", y=0.972, color="#1a1a1a"
        )

        styles = [
            ("pid",            "PID 控制",           "#374151", "--", 1.7),
            ("model_assisted", "机理前馈 (模型辅助)", "#d97706", "-.", 1.8),
            ("ltv_mpc",        "LTV-MPC (多约束)",   "#1d4ed8", "-",  2.2),
            ("sac_hocbf",      "SAC + HOCBF",        "#15803d", "-",  2.1),
        ]

        # 子图 (a)：位移跟踪响应 x_p(t)
        ax_a = axs[0, 0]
        ax_a.axvspan(0.30, 0.65, color="#fef3c7", alpha=0.50, label="5000 N 重载 + $\\beta_e$ 骤降 50%")
        ax_a.plot(t, r_mm, "k:", lw=1.6, label="统一参考指令 $r(t)$")
        for key, lbl, col, ls, lw in styles:
            ax_a.plot(t, h[key]["xp_mm"], color=col, ls=ls, lw=lw,
                      label=f"{lbl} (RMSE={m[key]['rmse_scurve_mm']:.2f} mm)")
        ax_a.set_title("(a) 统一变负载极限工况位移跟踪曲线 $x_p(t)$", fontsize=10.2, fontweight="bold", pad=6)
        ax_a.set_xlabel("时间 $t$ (s)", fontsize=8.8, fontweight="bold")
        ax_a.set_ylabel("活塞位移 $x_p$ (mm)", fontsize=8.8, fontweight="bold")
        ax_a.set_xlim(0.0, 1.00)
        ax_a.grid(True, ls=":", alpha=0.55)
        ax_a.legend(loc="lower right", fontsize=7.4, framealpha=0.94)

        # 子图 (b)：S 型重载段动态跟踪误差 e(t) (0 ~ 0.65 s 局部聚焦)
        ax_b = axs[0, 1]
        m_s = t <= 0.645
        ax_b.axvspan(0.30, 0.645, color="#fef3c7", alpha=0.50)
        ax_b.axvline(0.30, color="#dc2626", ls=":", lw=1.2)
        ax_b.axhline(0.0, color="#9ca3af", lw=0.8)
        for key, lbl, col, ls, lw in styles:
            ax_b.plot(t[m_s], h[key]["err_mm"][m_s], color=col, ls=ls, lw=lw,
                      label=f"{lbl} (扰动 MAE={m[key]['mae_disturbance_mm']:.2f} mm)")
        ax_b.set_title("(b) 起动与突加负载段动态跟踪误差 $e(t)$（0 ~ 0.65 s）", fontsize=10.2, fontweight="bold", pad=6)
        ax_b.set_xlabel("时间 $t$ (s)", fontsize=8.8, fontweight="bold")
        ax_b.set_ylabel("跟踪误差 $e$ (mm)", fontsize=8.8, fontweight="bold")
        ax_b.set_xlim(0.0, 0.65)
        ax_b.grid(True, ls=":", alpha=0.55)
        ax_b.legend(loc="upper left", fontsize=7.5, framealpha=0.94)

        # 子图 (c)：控制电压时序图 u(t)
        ax_c = axs[1, 0]
        ax_c.axvspan(0.30, 0.65, color="#fef3c7", alpha=0.45)
        ax_c.axhline(10.0, color="#9ca3af", ls="--", lw=1.0)
        ax_c.axhline(-10.0, color="#9ca3af", ls="--", lw=1.0)
        for key, lbl, col, ls, lw in styles:
            ax_c.plot(t, h[key]["u"], color=col, ls=ls, lw=lw,
                      label=f"{lbl} (TV={m[key]['tv_v']:.1f} V)")
        ax_c.set_title("(c) 伺服阀控制电压时序 $u(t)$ 与总变差 TV 对比", fontsize=10.2, fontweight="bold", pad=6)
        ax_c.set_xlabel("时间 $t$ (s)", fontsize=8.8, fontweight="bold")
        ax_c.set_ylabel("控制电压 $u$ (V)", fontsize=8.8, fontweight="bold")
        ax_c.set_xlim(0.0, 1.00)
        ax_c.set_ylim(-11.2, 11.2)
        ax_c.grid(True, ls=":", alpha=0.55)
        ax_c.legend(loc="lower left", fontsize=7.5, framealpha=0.94)

        # 子图 (d)：腔室峰值压力包络 P_peak(t) = max(P1, P2) 与 21 MPa 安全红线
        ax_d = axs[1, 1]
        p_top = max(27.0, max(m[k]["p_max_mpa"] for k in m) + 3.0)
        ax_d.axhspan(21.0, p_top, color="#fecaca", alpha=0.60, label="超压危险区 ($P > 21.0\\,\\mathrm{MPa}$)")
        ax_d.axhline(21.0, color="#dc2626", ls="--", lw=1.5, label="安全压力红线 $P_{\\max}=21.0\\,\\mathrm{MPa}$")
        for key, lbl, col, ls, lw in styles:
            tag = "安全" if m[key]["safety_pass_le_21mpa"] else "越限!"
            ax_d.plot(t, h[key]["P_peak"], color=col, ls=ls, lw=lw,
                      label=f"{lbl} ($P_{{\\max}}={m[key]['p_max_mpa']:.2f}$ MPa, {tag})")
        ax_d.set_title("(d) 本质安全性评估：双腔最高峰值压力 $P_{\\mathrm{peak}}(t)$ 校验", fontsize=10.2, fontweight="bold", pad=6)
        ax_d.set_xlabel("时间 $t$ (s)", fontsize=8.8, fontweight="bold")
        ax_d.set_ylabel("腔室峰值压力 (MPa)", fontsize=8.8, fontweight="bold")
        ax_d.set_xlim(0.0, 1.00)
        ax_d.set_ylim(0.0, p_top)
        ax_d.grid(True, ls=":", alpha=0.55)
        ax_d.legend(loc="upper left", fontsize=7.4, framealpha=0.94)

        plt.subplots_adjust(left=0.065, right=0.97, top=0.905, bottom=0.08, wspace=0.20, hspace=0.34)
        fig.savefig(fig_path, dpi=220)
        plt.close(fig)


if __name__ == "__main__":
    import json
    from config_0795 import configure_matplotlib
    configure_matplotlib(non_interactive=True)
    res = UnifiedBenchmarkExperiment(sac_timesteps=120000).run()
    from console_cn import print_result
    print_result("unified_benchmark", res)
