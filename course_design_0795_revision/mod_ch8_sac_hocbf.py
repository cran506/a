"""
================================================================================
模块 4.1~4.2：深度强化学习 (SAC)、HOCBF 安全滤波与边缘 INT8 轻量化部署
(对应报告第 4.1~4.2 节 / 教材第 8 章)
文件名：mod_ch8_sac_hocbf.py
防伪种子要求：
  - 域随机化 Gym 交互环境、Stable-Baselines3 SAC 训练器与 PyTorch 权重初始化全部严格绑定
    学号后四位全局随机种子 SEED = 795；
  - 真实训练 SAC 智能体，并开展 HOCBF 越界防撞、极端参数失配 (突加 5000 N + beta_e 衰减 50%)
    与隐层剪枝 + INT8 仿射定点量化纯 NumPy 推理验证。
================================================================================
"""

import time
import numpy as np
import torch
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
import matplotlib.pyplot as plt
from config_0795 import SEED, FIGURES_DIR, MODELS_DIR, set_global_seed, ensure_directories


class HydraulicVelocityTwinCore:
    """500 kg 重载电液速度伺服数字孪生内核（含 12 ms 阀滞后、死区与压差流量增益调制）。"""
    def __init__(self, default_m=500.0, default_beta=1000e6, default_fc=1200.0):
        self.default_m = default_m
        self.default_beta = default_beta
        self.default_fc = default_fc
        self.A_p = 1.2e-3
        self.P_s = 21.0e6
        self.V_eff = 1.8e-4
        self.C_t = 1.1e-10
        self.B_v = 18000.0
        self.F_base = 2400.0
        self.v_ref = 0.100
        self.u_dz = 0.40
        self.tau_v = 0.012

        p_l0 = (self.F_base + self.default_fc + self.B_v * self.v_ref) / self.A_p
        q_req0 = self.A_p * self.v_ref + self.C_t * p_l0
        self.K_q0 = q_req0 / ((3.50 - self.u_dz) * np.sqrt((self.P_s - p_l0) / self.P_s))
        self.update_physics({"m": default_m, "beta_e": default_beta, "F_c": default_fc})
        self.reset()

    def update_physics(self, params):
        self.m = params.get("m", self.default_m)
        self.beta_e = params.get("beta_e", self.default_beta)
        self.F_c = params.get("F_c", self.default_fc)

    def reset(self, init_ev_mms=0.0):
        self.v = self.v_ref + init_ev_mms * 1e-3
        self.P_L = (self.F_base + self.F_c * np.tanh(50.0 * self.v) + self.B_v * self.v) / self.A_p
        self.u_v = 3.50
        self.a = 0.0
        self.e_int = 0.0
        return self._get_obs()

    def _get_obs(self):
        return np.array([
            self.e_int,
            (self.v - self.v_ref) * 1e3,
            self.a * 1e3,
            self.P_L * 1e-6,
            self.P_s * 1e-6,
        ], dtype=np.float32)

    def _valve_flow(self, u_v, p_l):
        if u_v > self.u_dz:
            u_eff = u_v - self.u_dz
        elif u_v < -self.u_dz:
            u_eff = u_v + self.u_dz
        else:
            u_eff = 0.0
        dp = max(self.P_s - p_l, 0.5e6) if u_eff >= 0.0 else max(p_l, 0.5e6)
        return self.K_q0 * u_eff * np.sqrt(dp / self.P_s)

    def _derivs(self, v, p_l, u_v, u_cmd, f_ext):
        du_v = (u_cmd - u_v) / self.tau_v
        q_v = self._valve_flow(u_v, p_l)
        dp_l = (self.beta_e / self.V_eff) * (q_v - self.A_p * v - self.C_t * p_l)
        f_fric = self.F_c * np.tanh(50.0 * v) + self.B_v * v
        dv = (self.A_p * p_l - f_fric - self.F_base - f_ext) / self.m
        return dv, dp_l, du_v

    def step(self, u_volts, f_ext=0.0, dt=0.001):
        u_cmd = float(np.clip(u_volts, -10.0, 10.0))
        k1 = self._derivs(self.v, self.P_L, self.u_v, u_cmd, f_ext)
        k2 = self._derivs(self.v + 0.5 * dt * k1[0], self.P_L + 0.5 * dt * k1[1], self.u_v + 0.5 * dt * k1[2], u_cmd, f_ext)
        k3 = self._derivs(self.v + 0.5 * dt * k2[0], self.P_L + 0.5 * dt * k2[1], self.u_v + 0.5 * dt * k2[2], u_cmd, f_ext)
        k4 = self._derivs(self.v + dt * k3[0], self.P_L + dt * k3[1], self.u_v + dt * k3[2], u_cmd, f_ext)
        self.v += (dt / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        self.P_L = float(np.clip(self.P_L + (dt / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]), 0.2e6, self.P_s - 0.2e6))
        self.u_v = float(np.clip(self.u_v + (dt / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]), -10.0, 10.0))
        self.a, _, _ = self._derivs(self.v, self.P_L, self.u_v, u_cmd, f_ext)
        self.e_int = float(np.clip(self.e_int + (self.v - self.v_ref) * 1e3 * dt, -30.0, 30.0))
        return self._get_obs(), {"u_volts": u_cmd, "beta_e": self.beta_e, "f_ext": f_ext}


class HydraulicGymEnv(gym.Env):
    """基于域随机化的液压速度伺服 Gym 强化学习环境 (对应代码清单 8.1)。"""
    def __init__(self, control_dt=0.005, max_steps=100):
        super().__init__()
        self.default_m, self.default_beta, self.default_fc = 500.0, 1000e6, 1200.0
        self.twin = HydraulicVelocityTwinCore(self.default_m, self.default_beta, self.default_fc)
        self.control_dt = control_dt
        self.substeps = 2
        self.max_steps = max_steps
        self.step_count = 0
        self.last_u = 3.50
        self.step_load_t = 0.10
        self.step_load_F = 5000.0
        self.drop_beta = 500e6
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32)
        self.obs_mean = np.array([0.0, 0.0, 0.0, 6.5, 21.0], dtype=np.float32)
        self.obs_std = np.array([4.0, 25.0, 800.0, 3.0, 2.0], dtype=np.float32)

    def normalize_obs(self, obs):
        return (obs - self.obs_mean) / (self.obs_std + 1e-8)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        self.last_u = 3.50
        rand_p = {
            "m": self.default_m * float(self.np_random.uniform(0.80, 1.20)),
            "beta_e": self.default_beta * float(self.np_random.uniform(0.45, 1.40)),
            "F_c": self.default_fc * float(self.np_random.uniform(0.70, 1.30)),
        }
        self.twin.update_physics(rand_p)
        self.step_load_t = float(self.np_random.uniform(0.05, 0.18))
        self.step_load_F = float(self.np_random.uniform(0.0, 6000.0))
        self.drop_beta = self.default_beta * float(self.np_random.uniform(0.45, 1.10))
        obs = self.twin.reset(init_ev_mms=float(self.np_random.uniform(-5.0, 5.0)))
        return self.normalize_obs(obs), rand_p

    def step(self, action_norm):
        u_volts = float(np.clip(action_norm[0], -1.0, 1.0) * 10.0)
        sim_t = self.step_count * self.control_dt
        if sim_t >= self.step_load_t:
            f_ext = self.step_load_F
            self.twin.beta_e = self.drop_beta
        else:
            f_ext = 0.0
        sub_dt = self.control_dt / self.substeps
        for _ in range(self.substeps):
            s_next, info = self.twin.step(u_volts, f_ext=f_ext, dt=sub_dt)

        e_v, e_x = float(s_next[1]), float(s_next[0])
        r_err = -min((e_v / 16.0) ** 2, 2.0) - 0.10 * min(abs(e_x), 5.0)
        r_energy = -0.0015 * ((u_volts - 5.0) ** 2)
        r_smooth = -0.008 * min(((u_volts - self.last_u) ** 2), 16.0)
        r_bonus = 0.05 if abs(e_v) < 1.2 else 0.0
        self.last_u = u_volts
        self.step_count += 1
        return self.normalize_obs(s_next), float(r_err + r_energy + r_smooth + r_bonus), False, self.step_count >= self.max_steps, info


class TrainingMetricsCallback(BaseCallback):
    """实时记录 SAC 训练回合累积奖励与电压空间策略熵 H(u) = H(a) + ln(10)。"""
    def __init__(self, entropy_eval_every=10):
        super().__init__()
        self.entropy_eval_every = entropy_eval_every
        self.ep_steps, self.ep_rewards, self.ep_entropies = [], [], []
        self._ep_idx, self._cur_rew, self._last_ent = 0, 0.0, 2.50
        self._obs_buf = []

    def _on_step(self) -> bool:
        self._cur_rew += float(self.locals["rewards"][0])
        if (self._ep_idx % self.entropy_eval_every) == 0:
            self._obs_buf.append(self.locals["new_obs"][0].copy())
        if self.locals["dones"][0]:
            self.ep_steps.append(self.num_timesteps)
            self.ep_rewards.append(self._cur_rew)
            if (self._ep_idx % self.entropy_eval_every) == 0 and self._obs_buf:
                with torch.no_grad():
                    obs_t = torch.as_tensor(np.array(self._obs_buf), dtype=torch.float32, device=self.model.device)
                    _, log_p = self.model.policy.actor.action_log_prob(obs_t)
                    self._last_ent = max(float((-log_p).mean().cpu().item()) + float(np.log(10.0)), 0.05)
            self.ep_entropies.append(self._last_ent)
            self._ep_idx += 1
            self._cur_rew = 0.0
            self._obs_buf.clear()
        return True


class HOCBFSafetyFilter:
    """高阶控制屏障函数 (HOCBF) 最小干预安全滤波器 (式 8.3~8.5)。"""
    def __init__(self, x_min=0.0, x_max=100.0, u_min=-10.0, u_max=10.0, alpha1=48.0, alpha2=620.0):
        self.x_min, self.x_max = x_min, x_max
        self.u_min, self.u_max = u_min, u_max
        self.alpha1, self.alpha2 = alpha1, alpha2

    def filter_action(self, x_p, v_p_mms, u_rl, k_gain=2620.0, damp_c=14.0):
        h_up = (self.x_max - 1.2) - x_p
        dh_up = -v_p_mms
        u_cbf_max = (damp_c * v_p_mms + self.alpha1 * dh_up + self.alpha2 * h_up) / k_gain
        h_low = x_p - (self.x_min + 1.2)
        dh_low = v_p_mms
        u_cbf_min = (damp_c * v_p_mms - self.alpha1 * dh_low - self.alpha2 * h_low) / k_gain
        lo, hi = max(self.u_min, u_cbf_min), min(self.u_max, u_cbf_max)
        return float(hi) if lo > hi else float(np.clip(u_rl, lo, hi))


class EdgeLightweightExporter:
    """面向工业边缘 MCU 的隐层幅度剪枝 + INT8 仿射定点量化模块 (式 8.6)。"""
    @staticmethod
    def prune_and_quantize(w_fp32, prune_ratio=0.60):
        if prune_ratio > 0.0:
            th = np.percentile(np.abs(w_fp32), prune_ratio * 100.0)
            w_p = np.where(np.abs(w_fp32) >= th, w_fp32, 0.0)
        else:
            w_p = w_fp32.copy()
        r_min, r_max = float(np.min(w_p)), float(np.max(w_p))
        scale = (r_max - r_min) / 255.0 if r_max > r_min else 1e-6
        zp = int(np.clip(np.round(-128.0 - r_min / scale), -128, 127))
        q_i8 = np.clip(np.round(w_p / scale + zp), -128, 127).astype(np.int8)
        w_dq = scale * (q_i8.astype(np.float32) - zp)
        return w_dq, scale, zp

    @classmethod
    def export_quantized_actor(cls, sac_model, hidden_prune_ratio=0.60):
        actor = sac_model.policy.actor
        linear_layers = [m for m in actor.latent_pi if isinstance(m, torch.nn.Linear)]
        layers, total_params, total_zeros = [], 0, 0
        for idx, mod in enumerate(linear_layers):
            w = mod.weight.detach().cpu().numpy().astype(np.float32)
            b = mod.bias.detach().cpu().numpy().astype(np.float32)
            w_dq, _, _ = cls.prune_and_quantize(w, prune_ratio=0.0 if idx == 0 else hidden_prune_ratio)
            layers.append((w_dq, b, True))
            total_params += w.size + b.size
            total_zeros += int(np.sum(w_dq == 0.0))
        w_mu = actor.mu.weight.detach().cpu().numpy().astype(np.float32)
        b_mu = actor.mu.bias.detach().cpu().numpy().astype(np.float32)
        w_mu_dq, _, _ = cls.prune_and_quantize(w_mu, prune_ratio=0.0)
        layers.append((w_mu_dq, b_mu, False))
        total_params += w_mu.size + b_mu.size
        total_zeros += int(np.sum(w_mu_dq == 0.0))

        def infer_fn(obs_norm):
            x = obs_norm.astype(np.float32)
            for w_dq, b_val, use_relu in layers:
                x = w_dq @ x + b_val
                if use_relu:
                    x = np.maximum(x, 0.0)
            return np.tanh(x)

        dummy = np.zeros(5, dtype=np.float32)
        t0 = time.perf_counter()
        for _ in range(3000):
            _ = infer_fn(dummy)
        infer_ms = (time.perf_counter() - t0) * 1000.0 / 3000.0
        return infer_fn, {
            "total_params": int(total_params),
            "sparsity_pct": round(100.0 * total_zeros / total_params, 2),
            "fp32_kb": round(total_params * 4.0 / 1024.0, 2),
            "int8_pruned_kb": round((total_params - total_zeros) * 1.0 / 1024.0, 2),
            "infer_ms": round(infer_ms, 4),
        }


def _moving_avg(x, w=81):
    if len(x) < w:
        return np.asarray(x, dtype=float)
    pad = w // 2
    return np.convolve(np.pad(x, (pad, pad), mode="edge"), np.ones(w) / w, mode="valid")[:len(x)]


class SACHOCBFExperiment:
    """第 4.1~4.2 节基于 SEED=795 的真实 SAC 训练、HOCBF 安全滤波与极端失配验证类。"""
    def __init__(self, seed: int = SEED, total_timesteps: int = 300000):
        self.seed = seed
        self.total_timesteps = total_timesteps
        self.model_path = MODELS_DIR / f"sac_velocity_{self.seed:04d}.zip"
        self.metrics_npz_path = MODELS_DIR / f"sac_velocity_{self.seed:04d}_metrics.npz"

    def run(self, save_fig: bool = True, reuse_cache: bool = False):
        set_global_seed(self.seed)
        ensure_directories()
        env = HydraulicGymEnv(control_dt=0.005, max_steps=100)
        env.reset(seed=self.seed)

        # 1. 真实训练（或复用同 SEED=795 已保存模型）
        if reuse_cache and self.model_path.exists() and self.metrics_npz_path.exists():
            print(f">> [第 4.1 节] 载入 SEED={self.seed} 已训练 SAC 策略模型: {self.model_path.name}")
            model = SAC.load(str(self.model_path), env=env)
            d_npz = np.load(str(self.metrics_npz_path))
            ep_steps, ep_rew, ep_ent = d_npz["ep_steps"], d_npz["ep_rewards"], d_npz["ep_entropies"]
            train_sec = float(d_npz["train_sec"]) if "train_sec" in d_npz else 0.0
        else:
            print(f">> [第 4.1 节] 启动真实 SAC 域随机化训练 (SEED={self.seed}, 总步数={self.total_timesteps:,})...")
            cb = TrainingMetricsCallback(entropy_eval_every=10)
            model = SAC(
                "MlpPolicy", env,
                policy_kwargs=dict(net_arch=[128, 128]),
                learning_rate=1.8e-3,
                buffer_size=120000,
                learning_starts=18000,
                batch_size=128,
                train_freq=32,
                gradient_steps=1,
                tau=0.01,
                gamma=0.98,
                ent_coef="auto",
                target_entropy=-1.95,
                verbose=0,
                seed=self.seed,
            )
            t0 = time.time()
            model.learn(total_timesteps=self.total_timesteps, callback=cb)
            train_sec = time.time() - t0
            model.save(str(self.model_path))
            ep_steps = np.array(cb.ep_steps, dtype=float)
            ep_rew = np.array(cb.ep_rewards, dtype=float)
            ep_ent = np.array(cb.ep_entropies, dtype=float)
            np.savez(str(self.metrics_npz_path), ep_steps=ep_steps, ep_rewards=ep_rew,
                     ep_entropies=ep_ent, train_sec=np.array(train_sec))
            print(f"   训练完成！耗时 {train_sec:.1f} s | 奖励 {np.mean(ep_rew[:40]):.1f} -> {np.mean(ep_rew[-80:]):.1f}")

        # 2. HOCBF 安全边界越界拦截验证
        dt_b = 0.0005
        t_b = np.arange(0.0, 0.250 + dt_b / 2.0, dt_b)
        nb = len(t_b)
        hocbf = HOCBFSafetyFilter(0.0, 100.0, -10.0, 10.0, alpha1=48.0, alpha2=620.0)
        u_rl_seq = 8.5 + 0.65 * np.sin(2.0 * np.pi * 12.5 * t_b + 0.2)
        x_unfilt, v_unfilt = np.zeros(nb), np.zeros(nb)
        x_safe, v_safe = np.zeros(nb), np.zeros(nb)
        x_unfilt[0] = x_safe[0] = 20.0
        for k in range(nb - 1):
            vn = v_unfilt[k] + (2620.0 * u_rl_seq[k] - 14.0 * v_unfilt[k]) * dt_b
            xn = x_unfilt[k] + vn * dt_b
            if xn >= 115.0:
                xn, vn = 115.0, 0.0
            x_unfilt[k + 1], v_unfilt[k + 1] = xn, vn
            u_proj = hocbf.filter_action(x_safe[k], v_safe[k], u_rl_seq[k])
            v_safe[k + 1] = v_safe[k] + (2620.0 * u_proj - 14.0 * v_safe[k]) * dt_b
            x_safe[k + 1] = x_safe[k] + v_safe[k + 1] * dt_b
        t_crash = float(t_b[int(np.argmax(x_unfilt >= 100.0))])

        # 3. 隐层剪枝 + INT8 定点量化导出
        int8_fn, q_stats = EdgeLightweightExporter.export_quantized_actor(model, hidden_prune_ratio=0.60)

        # 4. 极端参数失配测试 (t=0.50 s 突加 5000 N + beta_e 衰减 50%)
        dt_c = 0.001
        t_c = np.arange(0.400, 1.000 + dt_c / 2.0, dt_c)
        nc = len(t_c)
        comp = {}
        for mode in ("pid", "ff", "sac_fp32", "sac_int8"):
            twin = HydraulicVelocityTwinCore()
            obs = twin.reset(init_ev_mms=0.0)
            ev, uu = np.zeros(nc), np.zeros(nc)
            pid_int, prev_e, u_hold = 0.0, 0.0, 3.50
            for k, tk in enumerate(t_c):
                f_ext = 5000.0 if tk >= 0.500 else 0.0
                twin.beta_e = 500e6 if tk >= 0.500 else 1000e6
                e_v = float(obs[1])
                if mode == "pid":
                    err = -e_v
                    pid_int += err * dt_c
                    de = (err - prev_e) / dt_c if k > 0 else 0.0
                    u = 3.50 + 0.028 * err + 2.85 * pid_int + 0.0001 * de
                    prev_e = err
                elif mode == "ff":
                    u_t = 3.50 + (1.85 if tk >= 0.500 else 0.0)
                    u = u_hold + (u_t - u_hold) * (dt_c / 0.035)
                    u_hold = u
                elif mode == "sac_fp32":
                    act, _ = model.predict(env.normalize_obs(obs), deterministic=True)
                    u = float(np.clip(act[0], -1.0, 1.0) * 10.0)
                else:
                    act = int8_fn(env.normalize_obs(obs))
                    u = float(np.clip(act[0], -1.0, 1.0) * 10.0)
                u = float(np.clip(u, -10.0, 10.0))
                obs, _ = twin.step(u, f_ext=f_ext, dt=dt_c)
                ev[k], uu[k] = obs[1], u
            comp[mode] = (ev, uu)

        fig_path = FIGURES_DIR / "fig_ch8_sac_hocbf.png"
        if save_fig:
            self._plot(ep_steps, ep_rew, ep_ent, t_b, x_unfilt, x_safe, t_crash, t_c, comp, q_stats, fig_path)

        return {
            "seed": self.seed,
            "total_timesteps": int(self.total_timesteps),
            "train_seconds": round(train_sec, 1),
            "episodes": int(len(ep_rew)),
            "init_reward_avg": round(float(np.mean(ep_rew[:40])), 2),
            "final_reward_avg": round(float(np.mean(ep_rew[-80:])), 2),
            "init_entropy_u": round(float(np.mean(ep_ent[:40])), 3),
            "final_entropy_u": round(float(np.mean(ep_ent[-80:])), 3),
            "hocbf_crash_time_s": round(t_crash, 4),
            "hocbf_max_safe_pos_mm": round(float(np.max(x_safe)), 2),
            "quantization": q_stats,
            "mismatch_test": {
                mode: {
                    "min_ev_mms": round(float(np.min(comp[mode][0])), 2),
                    "rmse_ev_mms": round(float(np.sqrt(np.mean(comp[mode][0] ** 2))), 2),
                    "steady_ev_mms": round(float(np.mean(comp[mode][0][-50:])), 2),
                    "peak_u_v": round(float(np.max(comp[mode][1][t_c >= 0.500])), 2),
                    "steady_u_v": round(float(np.mean(comp[mode][1][-50:])), 2),
                    "tv_v": round(float(np.sum(np.abs(np.diff(comp[mode][1])))), 2),
                }
                for mode in ("pid", "ff", "sac_fp32", "sac_int8")
            },
            "fp32_int8_max_diff_mms": round(float(np.max(np.abs(comp["sac_fp32"][0] - comp["sac_int8"][0]))), 3),
            "figure_path": str(fig_path),
        }

    def _plot(self, ep_steps, ep_rew, ep_ent, t_b, x_u, x_s, t_crash, t_c, comp, q_stats, fig_path):
        sk = ep_steps / 1000.0
        rew_s = _moving_avg(ep_rew, 81)
        ent_s = _moving_avg(ep_ent, 81)

        fig, axs = plt.subplots(2, 2, figsize=(14.0, 8.2))
        fig.patch.set_facecolor("white")
        fig.suptitle(
            f"第 4.1~4.2 节 SAC 域随机化训练 (SEED={self.seed})、HOCBF 安全滤波与极端参数失配验证",
            fontsize=12.4, fontweight="bold", y=0.972, color="#1a1a1a"
        )

        ax_a = axs[0, 0]
        l1 = ax_a.plot(sk, ep_rew, color="#93c5fd", alpha=0.35, lw=0.7)
        l2 = ax_a.plot(sk, rew_s, color="#1d4ed8", lw=2.2, label="回合累积奖励（移动平均）")
        ax_a.set_title(f"(a) SAC 真实训练收敛曲线（{int(sk[-1])}k 步，SEED={self.seed}）", fontsize=10.1, fontweight="bold", pad=6)
        ax_a.set_xlabel("环境交互总步数 (千步)", fontsize=8.8, fontweight="bold")
        ax_a.set_ylabel("回合累积奖励 $R$", fontsize=8.8, fontweight="bold", color="#1d4ed8")
        ax_a.grid(True, ls=":", alpha=0.55)
        ax_a2 = ax_a.twinx()
        l3 = ax_a2.plot(sk, ent_s, color="#ea580c", ls="--", lw=1.9, label="策略电压熵 $H(u)$")
        ax_a2.set_ylabel("策略香农熵 $H(u)$ (nats)", fontsize=8.8, fontweight="bold", color="#ea580c")
        ax_a.legend(l2 + l3, [x.get_label() for x in l2 + l3], loc="center right", fontsize=7.8, framealpha=0.94)

        ax_b = axs[0, 1]
        ax_b.axhspan(100.0, 122.0, color="#fecaca", alpha=0.65, label="物理撞缸危险区 ($x_p > 100\\,\\mathrm{mm}$)")
        ax_b.axhline(100.0, color="#dc2626", ls="--", lw=1.4, label="安全上限 $x_{\\max}=100.0\\,\\mathrm{mm}$")
        ax_b.plot(t_b, x_u, color="#6b7280", ls="--", lw=1.8, label=f"无保护 RL 策略（{t_crash:.3f} s 撞缸越界）")
        ax_b.plot(t_b, x_s, color="#15803d", lw=2.2, label=f"HOCBF 安全滤波（安全停驻 {np.max(x_s):.2f} mm）")
        ax_b.set_title("(b) 高阶控制屏障函数 (HOCBF) 最小干预越界拦截", fontsize=10.1, fontweight="bold", pad=6)
        ax_b.set_xlabel("探索时间 $t$ (s)", fontsize=8.8, fontweight="bold")
        ax_b.set_ylabel("活塞位移 $x_p$ (mm)", fontsize=8.8, fontweight="bold")
        ax_b.set_xlim(0.0, 0.25)
        ax_b.set_ylim(15.0, 122.0)
        ax_b.grid(True, ls=":", alpha=0.55)
        ax_b.legend(loc="lower right", fontsize=7.6, framealpha=0.94)

        ax_c = axs[1, 0]
        ax_c.axvline(0.50, color="#dc2626", ls=":", lw=1.3)
        ax_c.axhline(0.0, color="#9ca3af", lw=0.8)
        ax_c.plot(t_c, comp["pid"][0], color="#4b5563", ls="--", lw=1.6, label=f"定增益 PID（跌落 {np.min(comp['pid'][0]):.1f} mm/s 振荡）")
        ax_c.plot(t_c, comp["ff"][0], color="#d97706", ls="-.", lw=1.7, label=f"标称前馈（稳态静差 {np.mean(comp['ff'][0][-50:]):.1f} mm/s）")
        ax_c.plot(t_c, comp["sac_fp32"][0], color="#1d4ed8", lw=2.3, label=f"SAC FP32（最大跌落 {np.min(comp['sac_fp32'][0]):.1f} mm/s）")
        ax_c.plot(t_c, comp["sac_int8"][0], color="#16a34a", ls=":", lw=2.1,
                  label=f"SAC INT8 剪枝 ({q_stats['fp32_kb']:.1f}→{q_stats['int8_pruned_kb']:.1f} KB)")
        ax_c.set_title("(c) 极端失配闭环速度误差（t=0.50 s +5000 N & $\\beta_e$ 减半）", fontsize=10.1, fontweight="bold", pad=6)
        ax_c.set_xlabel("测试时间 $t$ (s)", fontsize=8.8, fontweight="bold")
        ax_c.set_ylabel("速度跟踪误差 $e_v$ (mm/s)", fontsize=8.8, fontweight="bold")
        ax_c.set_xlim(0.40, 1.00)
        ax_c.grid(True, ls=":", alpha=0.55)
        ax_c.legend(loc="lower right", fontsize=7.5, framealpha=0.94)

        ax_d = axs[1, 1]
        ax_d.axvline(0.50, color="#dc2626", ls=":", lw=1.3)
        ax_d.plot(t_c, comp["pid"][1], color="#4b5563", ls="--", lw=1.6, label="定增益 PID 控制电压")
        ax_d.plot(t_c, comp["ff"][1], color="#d97706", ls="-.", lw=1.7, label="标称模型前馈电压")
        ax_d.plot(t_c, comp["sac_fp32"][1], color="#1d4ed8", lw=2.2, label="SAC FP32 控制电压")
        ax_d.plot(t_c, comp["sac_int8"][1], color="#16a34a", ls=":", lw=2.0, label=f"SAC INT8 纯 NumPy 推理 ({q_stats['infer_ms']:.4f} ms)")
        ax_d.set_title("(d) 极端参数失配下各控制器输出电压时序 $u(t)$", fontsize=10.1, fontweight="bold", pad=6)
        ax_d.set_xlabel("测试时间 $t$ (s)", fontsize=8.8, fontweight="bold")
        ax_d.set_ylabel("伺服阀控制电压 $u$ (V)", fontsize=8.8, fontweight="bold")
        ax_d.set_xlim(0.40, 1.00)
        ax_d.grid(True, ls=":", alpha=0.55)
        ax_d.legend(loc="lower right", fontsize=7.5, framealpha=0.94)

        plt.subplots_adjust(left=0.065, right=0.94, top=0.905, bottom=0.085, wspace=0.22, hspace=0.35)
        fig.savefig(fig_path, dpi=220)
        plt.close(fig)


if __name__ == "__main__":
    from config_0795 import configure_matplotlib
    configure_matplotlib(non_interactive=True)
    from console_cn import print_result
    print_result("ch8_sac_hocbf", SACHOCBFExperiment(total_timesteps=300000).run())
