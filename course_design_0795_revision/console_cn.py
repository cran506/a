"""终端中文显示层：只格式化传入结果，不计算、修正或替换任何实验指标。"""

TITLES = {
    'ch2_filtering': '第 2.1 节：压力信号级联滤波',
    'ch3_digital_twin': '第 2.2 节：四阶数字孪生验证',
    'ch4_identification': '第 2.3 节：差分进化参数辨识与盲测',
    'ch5_digital_pid': '第 3.1 节：数字 PID 控制',
    'ch6_model_assisted': '第 3.2 节：模型辅助控制',
    'ch7_ltv_mpc': '第 3.3 节：线性时变模型预测控制',
    'ch8_sac_hocbf': '第 4.1～4.2 节：安全强化学习与量化部署',
    'unified_benchmark': '第 4.3 节：统一极限工况横向对比',
}

# 内部 JSON 字段保持原样；中文名称与单位只用于展示。
LABELS = dict(line.split('|', 1) for line in '''
student_id_suffix|学号后四位
seed|随机种子
fs_hz|采样频率（Hz）
pump_ripple_hz|泵脉动频率（Hz）
cutoff_hz|滤波截止频率（Hz）
spike_times_s|尖峰时刻（s）
snr_raw_db|原始信噪比（dB）
snr_clean_db|滤波后信噪比（dB）
snr_gain_db|信噪比增益（dB）
steady_rmse_raw_mpa|原始稳态均方根误差（MPa）
steady_rmse_clean_mpa|滤波后稳态均方根误差（MPa）
max_spike_err_raw_mpa|原始尖峰最大误差（MPa）
max_spike_err_after_med_mpa|中值滤波后尖峰最大误差（MPa）
ripple_attenuation_225hz_db|225 Hz 脉动衰减（dB）
step_50pct_phase_lag_ms|阶跃半幅滞后（ms）
figure_path|图表文件
figure_step_path|盲测图表文件
figure_bode_path|频响图表文件
u_cmd|阀输入指令（归一化）
tau_v_ms|阀时间常数（ms）
v_steady_m_s|稳态速度（m/s）
p1_steady_mpa|无杆腔稳态压力（MPa）
p2_steady_mpa|有杆腔稳态压力（MPa）
p2_to_p1_ratio|有杆腔与无杆腔稳态压力比
contact_time_s|接触时刻（s）
p1_contact_peak_mpa|接触时无杆腔峰值压力（MPa）
p2_min_mpa|有杆腔最低压力（MPa）
x_final_m|最终位移（m）
de_objective|差分进化目标函数值
de_iterations|差分进化迭代次数
de_evaluations|差分进化函数评价次数
parameters|参数辨识结果
name|参数名称
true|真实值（国际单位制）
nominal|标称值（国际单位制）
identified|辨识值（国际单位制）
rel_error_pct|相对误差（%）
blind_test|45% 阶跃跨工况盲测
p1_ss_true_mpa|真实无杆腔稳态压力（MPa）
p1_ss_nom_mpa|标称模型无杆腔稳态压力（MPa）
p1_ss_est_mpa|辨识模型无杆腔稳态压力（MPa）
rmse_x_nom_mm|标称模型位移均方根误差（mm）
rmse_x_est_mm|辨识模型位移均方根误差（mm）
rmse_p1_nom_mpa|标称模型压力均方根误差（MPa）
rmse_p1_est_mpa|辨识模型压力均方根误差（MPa）
disp_rmse_reduction_pct|位移均方根误差降低比例（%）
pres_rmse_reduction_pct|压力均方根误差降低比例（%）
conservative|保守增益
aggressive|激进增益
unfiltered|无微分滤波
kp|比例增益
alpha|不完全微分系数
heavy_peak_abs_error_mm|重载最大绝对误差（mm）
heavy_rms_error_mm|重载均方根误差（mm）
full_rmse_mm|全程均方根误差（mm）
final_error_mm|最终误差（mm）
last_100ms_p2p_mm|末 100 ms 位移峰峰值（mm）
last_100ms_mean_mm|末 100 ms 位移误差均值（mm）
kq_decline_percent|流量增益衰减（%）
p1_light_mpa|轻载无杆腔压力（MPa）
p1_heavy_mpa|重载无杆腔压力（MPa）
max_pressure_mpa|峰值压力（MPa）
tv_v|控制电压总变差（V）
sensor_lsb_mm|传感器量化分辨率（mm）
quantization_probe|微分量化噪声验证
raw_deriv_rms_v|未滤波微分噪声均方根（V）
filtered_deriv_rms_v|滤波后微分噪声均方根（V）
reduction_percent|微分噪声降低比例（%）
pid|定增益 PID 控制
ff_nom|标称模型前馈
ff_full|完整模型辅助控制
startup_delay_ms|起动延迟（ms）
startup_peak_vel_m_s|起动峰值速度（m/s）
load_min_vel_m_s|负载突变后最低速度（m/s）
load_vel_drop_pct|负载突变后速度跌落（%）
load_max_err_mm|重载最大误差（mm）
p1_peak_mpa|无杆腔峰值压力（MPa）
u_cruise_light_v|轻载巡航电压（V）
u_cruise_heavy_v|重载巡航电压（V）
mpc_input|仅输入约束的预测控制
mpc_full|完整约束的预测控制
max_pos_mm|最大位置（mm）
overshoot_pct|位置超调（%）
p2_max_mpa|有杆腔峰值压力（MPa）
pressure_safe_le_21mpa|21 MPa 压力安全校验
peak_vel_m_s|峰值速度（m/s）
avg_solve_ms|平均求解耗时（ms，随设备变化）
total_timesteps|训练总步数
train_seconds|训练耗时（s，随设备变化）
episodes|训练回合数
init_reward_avg|初期平均奖励
final_reward_avg|末期平均奖励
init_entropy_u|初期策略熵
final_entropy_u|末期策略熵
hocbf_crash_time_s|无安全滤波时碰撞时刻（s）
hocbf_max_safe_pos_mm|安全滤波后最大位置（mm）
quantization|剪枝与定点量化
total_params|网络参数总数
sparsity_pct|实际参数稀疏率（%）
fp32_kb|原始单精度模型体积（KB）
int8_pruned_kb|剪枝与八位量化模型体积（KB）
infer_ms|量化推理耗时（ms，随设备变化）
mismatch_test|参数失配工况
ff|标称模型前馈控制
sac_fp32|SAC 单精度策略
sac_int8|SAC 八位量化策略
min_ev_mms|最低速度误差（mm/s）
rmse_ev_mms|速度误差均方根（mm/s）
steady_ev_mms|稳态速度误差（mm/s）
peak_u_v|峰值控制电压（V）
steady_u_v|稳态控制电压（V）
fp32_int8_max_diff_mms|单精度与量化策略最大速度差（mm/s）
scenario|统一实验工况
ts_ms|采样周期（ms）
duration_s|实验时长（s）
load_step_n|阶跃负载（N）
load_window_s|负载作用区间（s）
beta_drop_pct|有效体积模量下降（%）
pressure_redline_mpa|压力红线（MPa）
controllers|各控制策略指标
model_assisted|机理前馈（模型辅助）
ltv_mpc|线性时变模型预测控制
sac_hocbf|SAC 与安全滤波
rmse_full_mm|全程均方根误差（mm）
rmse_scurve_mm|S 段均方根误差（mm）
mae_disturbance_mm|扰动段平均绝对误差（mm）
p_max_mpa|两腔峰值压力（MPa）
p1_max_mpa|无杆腔峰值压力（MPa）
safety_pass_le_21mpa|21 MPa 压力红线校验
step_overshoot_pct|阶跃超调（%）
avg_step_ms|平均控制步耗时（ms，随设备变化）
'''.strip().splitlines())

PARAMETERS = {
    'beta_e': '有效体积模量 βₑ', 'C_ip': '内泄漏系数 Cᵢₚ',
    'sigma': '黏性阻尼系数 σ', 'Fc': '库仑摩擦力 F꜀',
}


def _show(data, depth=0):
    """不改数值，逐项显示完整结果（包括较差的辨识误差）。"""
    from pathlib import PureWindowsPath
    for key, value in data.items():
        label = LABELS[key]
        pad = '  ' * depth
        if isinstance(value, dict):
            print(f'{pad}【{label}】')
            _show(value, depth + 1)
        elif key == 'parameters':
            print(f'{pad}【{label}】')
            for parameter in value:
                print(f'{pad}  【{PARAMETERS[parameter["name"]]}】')
                _show({k: v for k, v in parameter.items() if k != 'name'}, depth + 2)
        else:
            if isinstance(value, bool):
                value = '安全（≤21 MPa）' if value else '越限（>21 MPa）'
            elif key.startswith('figure_'):
                value = 'figures/' + PureWindowsPath(value).name
            elif isinstance(value, list):
                value = '、'.join(str(x) for x in value)
            print(f'{pad}{label}：{value}')


def print_result(chapter, result, source='本次运行计算结果'):
    print('\n' + '=' * 72)
    print(f'【{TITLES[chapter]}】——{source}')
    print('=' * 72)
    if chapter == 'ch8_sac_hocbf':
        print('说明：复用模型缓存时，训练统计来自原训练记录；推理耗时以所示测量环境为准。')
    _show(result)


def print_unified_table(summary):
    print('\n【统一工况评价表：与报告统一对比表对应，单位见表头】')
    print('控制策略 | S 段均方根误差(mm) | 全程均方根误差(mm) | 扰动平均绝对误差(mm) | 总变差(V) | 峰值压力(MPa) | 阶跃超调(%) | 安全校验')
    for key, item in summary['unified_benchmark']['controllers'].items():
        print(f"{LABELS[key]} | {item['rmse_scurve_mm']:.3f} | {item['rmse_full_mm']:.3f} | "
              f"{item['mae_disturbance_mm']:.3f} | {item['tv_v']:.2f} | {item['p_max_mpa']:.2f} | "
              f"{item['step_overshoot_pct']:.2f} | {'安全' if item['safety_pass_le_21mpa'] else '越限'}")
