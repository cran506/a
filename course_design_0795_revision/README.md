# 《智能流体传动与控制》综合课程设计工程源码

- **课程设计题目**：变负载液压伺服系统的多阶控制算法设计与对比
- **主讲 / 指导教师**：崔岩（华中科技大学 机械科学与工程学院）
- **防伪随机种子**：`SEED = 795`（严格对应学号后四位 `0795`）

## 一、工程目录结构

```text
course_design_0795/
├── config_0795.py                # 全局配置、防伪随机种子 SEED = 795 初始化与绘图规范
├── mod_ch2_filtering.py          # 第 2.1 节：多源异构压力信号级联滤波类 (CascadeSignalFilter)
├── mod_ch3_digital_twin.py       # 第 2.2 节：阀控非对称液压缸四阶数字孪生内核 (HydraulicTwin)
├── mod_ch4_identification.py     # 第 2.3 节：差分进化无量纲参数反演与跨工况盲测 (DEParameterIdentifier)
├── mod_ch5_digital_pid.py        # 第 3.1 节：增量式数字 PID、不完全微分与重载权衡 (DigitalPIDExperiment)
├── mod_ch6_model_assisted.py     # 第 3.2 节：二自由度模型辅助复合控制 (ModelAssistedExperiment)
├── mod_ch7_ltv_mpc.py            # 第 3.3 节：多维物理约束线性时变预测控制 (LTVMPCExperiment, OSQP)
├── mod_ch8_sac_hocbf.py          # 第 4.1~4.2 节：域随机化 SAC、HOCBF 安全滤波与 INT8 量化部署
├── mod_unified_benchmark.py      # 第 4.3 节：四阶控制策略统一变负载极限工况横向对比与安全性评估
├── console_cn.py                 # 结果中文显示层，不改变计算
├── show_report_results.py         # 只读核对报告存档指标
├── run_all_experiments.py        # 一键复现全流程主入口脚本
├── figures/                      # 一键运行自动生成的 220 DPI 高清矢量风格图表
├── models/                       # 基于 SEED = 795 训练并固化的 DE 反演结果与 SAC 策略权重
└── results_summary_0795.json     # 全部实验实测量化指标汇总
```

## 二、环境依赖

推荐 Python 3.10+ 环境，需安装以下科学计算、优化求解与深度强化学习基础库：

```bash
pip install numpy scipy matplotlib osqp gymnasium stable-baselines3 torch
```

## 三、一键复现运行指南

1. **全量从零复现**（重新执行 `SEED = 795` 的差分进化参数反演与 SAC 强化学习训练，并生成全部图表及指标表，约需 6～8 分钟）：

```bash
python run_all_experiments.py
```

2. **快速复现（复用已训练 `SEED = 795` 权重）**（约需 40 秒直接复现全部 9 幅核心图表与终端三线表）：

```bash
python run_all_experiments.py --reuse-cache
```

3. **中文核对报告存档数据**（只读随包 JSON，不运行实验、不重新训练）：

```bash
python show_report_results.py
python show_report_results.py --chapter ch2_filtering
```

每个章节脚本单独运行及一键复现完成后均以中文显示本次计算结果，内部 JSON 字段保持兼容。控制策略、物理模型、随机种子及模型权重均沿用原工程。
`--reuse-cache` 复用已存模型，仍重新执行仿真；训练耗时可能来自模型缓存。不同库版本、设备、求解器与训练执行过程可能带来数值差异，尤其单步耗时不保证与原报告一致；不要把本次新结果强行替换为报告值。核对原报告请使用只读命令，重新运行前建议备份原 JSON 与图表。

提交包仅含实验源码、模型与报告，不含报告生成脚本。报告已单独修订，无需安装文档生成依赖。

## 四、随机种子与学术诚信声明

本工程在 `config_0795.py` 中统一封装 `set_global_seed(795)`，对 Python 内置随机数、NumPy (`np.random.seed(795)` 与 `np.random.default_rng(795)`)、PyTorch (`torch.manual_seed(795)`)、`scipy.optimize.differential_evolution(..., seed=795)` 以及 `stable_baselines3.SAC(..., seed=795)` 均严格锁定为学号后四位 `795`，确保报告中所有曲线、辨识参数与强化学习收敛轨迹均可唯一溯源并完整复现。