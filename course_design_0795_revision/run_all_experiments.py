"""
================================================================================
《智能流体传动与控制》综合课程设计 —— 一键全流程复现主程序
课程设计题目：变负载液压伺服系统的多阶控制算法设计与对比
文件名：run_all_experiments.py
防伪随机种子：SEED = 795 (学号后四位 0795)

【使用说明】
  1. 全量一键从零复现（包含 DE 参数反演与 SAC 强化学习重新训练，均绑定 SEED = 795）：
       python run_all_experiments.py
  2. 快速复用已训练 SEED = 795 权重复现全部图表与评价表（约 40 秒）：
       python run_all_experiments.py --reuse-cache

运行完成后，所有 220 DPI 高清图表将保存至 figures/ 目录，完整量化指标保存至
results_summary_0795.json，并在终端打印规范三线表摘要。
================================================================================
"""

import argparse
import json
import time
from config_0795 import (
    SEED, STUDENT_ID_SUFFIX, SUMMARY_JSON_PATH,
    set_global_seed, configure_matplotlib, ensure_directories
)
from mod_ch2_filtering import PressureSignalPreprocessor
from mod_ch3_digital_twin import DigitalTwinValidator
from mod_ch4_identification import DEParameterIdentifier
from mod_ch5_digital_pid import DigitalPIDExperiment
from mod_ch6_model_assisted import ModelAssistedExperiment
from mod_ch7_ltv_mpc import LTVMPCExperiment
from mod_ch8_sac_hocbf import SACHOCBFExperiment
from mod_unified_benchmark import UnifiedBenchmarkExperiment


from console_cn import print_result, print_unified_table


def main():
    parser = argparse.ArgumentParser(description="《智能流体传动与控制》课程设计一键复现主程序 (SEED=795)")
    parser.add_argument("--reuse-cache", action="store_true", help="复用同种子 SEED=795 已保存的 DE 与 SAC 权重")
    parser.add_argument("--sac-ch8-steps", type=int, default=300000, help="第 4.1 节速度伺服 SAC 训练总步数")
    parser.add_argument("--sac-bench-steps", type=int, default=120000, help="第 4.3 节统一位置伺服 SAC 训练总步数")
    args = parser.parse_args()

    t_all = time.time()
    set_global_seed(SEED)
    configure_matplotlib(non_interactive=True)
    ensure_directories()

    print("=" * 88)
    print("《智能流体传动与控制》综合课程设计：变负载液压伺服系统的多阶控制算法设计与对比")
    print(f"全局防伪随机种子已严格锁定为本人学号后四位: SEED = {SEED} (学号后四位 {STUDENT_ID_SUFFIX})")
    print("=" * 88)

    summary = {
        "student_id_suffix": STUDENT_ID_SUFFIX,
        "seed": SEED,
    }

    # 第 2 章：机理建模与参数反演
    summary["ch2_filtering"] = PressureSignalPreprocessor(seed=SEED).run(save_fig=True)
    summary["ch3_digital_twin"] = DigitalTwinValidator().run(save_fig=True)
    summary["ch4_identification"] = DEParameterIdentifier(seed=SEED, maxiter=16, popsize=12).run(
        save_fig=True, reuse_cache=args.reuse_cache
    )

    # 第 3 章：基于机理补偿与物理约束的确定性控制策略
    summary["ch5_digital_pid"] = DigitalPIDExperiment().run(save_fig=True)
    summary["ch6_model_assisted"] = ModelAssistedExperiment().run(save_fig=True)
    summary["ch7_ltv_mpc"] = LTVMPCExperiment().run(save_fig=True)

    # 第 4 章：数据驱动深度强化学习与统一极限工况横向对比
    summary["ch8_sac_hocbf"] = SACHOCBFExperiment(
        seed=SEED, total_timesteps=args.sac_ch8_steps
    ).run(save_fig=True, reuse_cache=args.reuse_cache)
    summary["unified_benchmark"] = UnifiedBenchmarkExperiment(
        seed=SEED, sac_timesteps=args.sac_bench_steps
    ).run(save_fig=True, reuse_cache=args.reuse_cache)

    SUMMARY_JSON_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for chapter in ("ch2_filtering", "ch3_digital_twin", "ch4_identification", "ch5_digital_pid",
                    "ch6_model_assisted", "ch7_ltv_mpc", "ch8_sac_hocbf", "unified_benchmark"):
        print_result(chapter, summary[chapter])
    print_unified_table(summary)
    print(f"\n>> 全部 8 个实验模块复现完成！总耗时: {time.time() - t_all:.1f} s")
    print(f">> 量化数据摘要已导出至: {SUMMARY_JSON_PATH}")


if __name__ == "__main__":
    main()
