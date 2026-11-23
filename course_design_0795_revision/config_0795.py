"""
================================================================================
《智能流体传动与控制》综合课程设计统一工程配置模块
题目：变负载液压伺服系统的多阶控制算法设计与对比
文件名：config_0795.py
防伪随机种子声明：全局随机种子严格设定为本人学号后四位 SEED = 795
================================================================================
"""

import os
import random
from pathlib import Path
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

# ==============================================================================
# 1. 全局防伪随机种子 (学号后四位：0795 -> 795)
# ==============================================================================
STUDENT_ID_SUFFIX = "0795"
SEED = 795

# ==============================================================================
# 2. 工程目录统一路径管理
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent
FIGURES_DIR = PROJECT_ROOT / "figures"
MODELS_DIR = PROJECT_ROOT / "models"
SUMMARY_JSON_PATH = PROJECT_ROOT / f"results_summary_{STUDENT_ID_SUFFIX}.json"


def ensure_directories():
    """确保图表与模型缓存输出目录存在。"""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def set_global_seed(seed: int = SEED):
    """
    统一初始化 Python、NumPy 与 PyTorch 的全局随机种子，
    保障参数辨识 (DE) 与深度强化学习 (SAC) 具有可复现的个体演化轨迹。
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return seed


def configure_matplotlib(non_interactive: bool = True):
    """统一配置中文字体（兼容 Windows 粗体）及高分屏渲染规范。"""
    if non_interactive:
        matplotlib.use("Agg")
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["savefig.dpi"] = 220
