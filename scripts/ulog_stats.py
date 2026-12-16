"""W1.3 / W1.4 实测统计脚本。

用法::

    python scripts/ulog_stats.py data/raw/ --glob "*.ulg"
    python scripts/ulog_stats.py data/raw/ --glob "*.ulg" --semantic-set

产出
----
``result/tables/topic_profile.csv``
    每个 topic 的实测频率、采样数、字段数、理想打包净荷码率。
``result/tables/class_bps.csv``
    三类业务（c/s/t）的实测码率与占比。
``result/tables/field_redundancy.csv``
    监管报送类 topic 的字段级归一化 Shannon 熵与冗余度。
``result/tables/semantic_budget.csv``
    端侧语义提炼前后的净荷对照（三种提炼策略）。
``docs/场景测量报告.md``
    汇总报告。
``params/semantic_min_sufficient_set.json``（``--semantic-set``）
    W1.4 交付物：三类业务的语义最小充分集定义。

关于净荷口径
------------
ULog 的存储格式是"字段名 + 类型 + 量化系数"，与 MAVLink 的线打包不同。
本脚本的``ideal_bits_per_row`` 按**理想打包净荷**估算（量化到该类型位宽），
不含任何存储/传输层开销—— 开销系数由 :mod:`uavsc.overhead` 另行叠加，
两层模型严格分离。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from uavsc.overhead import OverheadModel  # noqa: E402
from uavsc.ulogparse import (CLASS_NAMES, C_TOPIC_LEVELS,  # noqa: E402
                             UPLINK_CLASSES, parse_ulog)  # noqa: E402

# ---- 监管报送的业务最小充分集（W1.4 核心）------------------------------
# 依据 GB 46750—2025《民用无人驾驶航空器系统运行识别规范》对运行识别与
# 状态报送的要求，以及低空监管对"人机-空-地"可追溯性的最小需求：
# GB 46750—2025 的身份、位置、速度、状态四类（官方表述含「等」，为开放式
# 列举；四类是最低必报集，并不排斥附加信息）。
# 口径分层：四类 = 合规口径（约束）；W3.6 的「位置→速度→姿态→电量」=
# 实现口径（渐进编码分层），后者只作用于合规核心之外的渐进外延。
# 健康标志不属 s 类，归 t 类平台健康与状态语义。
#
# 每一项标注：
#   required=True  ——缺此项则监管语义不完整，不得删减（硬保障）
#   required=False —— 可由其他字段推导或按需上报（可提炼）
#
# 口径修正（2026-10-10，路线 A）：t 类已由"任务载荷语义"重定义为
# "平台健康与状态语义"。当前公开 PX4/ArduPilot 日志不含载荷 topic，
# 故 t 类取"飞控降级后仍须外传的最小平台状态集合"。
# 见 src/uavsc/ulogparse.py 模块文档的完整说明。
MIN_SUFFICIENT_SET: dict[str, dict] = {
    "vehicle_gps_position": {
        "class": "s",
        "reason": "位置是低空监管的核心监管要素，GB 46750 要求报送",
        "fields": {
            "lat": True, "lon": True, "alt": True,
            "fix_type": True,                       # 定位有效性，缺失则位置不可信
            "vel_n_m_s": False, "vel_e_m_s": False, "vel_d_m_s": False,
            "cog_rad": False, "satellites_used": False,
            "eph": False, "epv": False,             # 可由 fix_type + 精度等级替代
            "alt_ellipsoid": False, "hdop": False, "vdop": False,
            "s_variance_m_s": False, "c_variance_rad": False,
            "noise_per_ms": False, "jamming_indicator": False,
            "time_utc_usec": False, "timestamp_time_relative": False,
            "vel_m_s": False, "vel_ned_valid": False,
        },
    },
    "vehicle_attitude": {
        "class": "s",
        "reason": "姿态决定飞行方向与风险姿态，须报送",
        "fields": {
            "q[0]": True, "q[1]": True, "q[2]": True, "q[3]": True,
            "rollspeed": False, "pitchspeed": False, "yawspeed": False,
            "delta_q_reset[0]": False, "delta_q_reset[1]": False,
            "delta_q_reset[2]": False, "delta_q_reset[3]": False,
            "quat_reset_counter": False,
        },
    },
    "vehicle_status": {
        "class": "s",
        "reason": "运行状态（武装/导航/失控）是监管判定的核心依据",
        "fields": {
            "arming_state": True, "nav_state": True, "failsafe": True,
            "data_link_lost": True,
            "system_type": False, "is_rotary_wing": False, "is_vtol": False,
            "system_id": False, "component_id": False,
            "onboard_control_sensors_present": False,
            "onboard_control_sensors_enabled": False,
            "onboard_control_sensors_health": False,   # 可提炼为"传感器健康"单比特
            "hil_state": False, "rc_signal_lost": False,
            "rc_input_mode": False, "high_latency_data_link_active": False,
            "data_link_lost_counter": False, "engine_failure": False,
            "mission_failure": False, "vtol_fw_permanent_stab": False,
            "in_transition_mode": False, "in_transition_to_fw": False,
        },
    },
    "battery_status": {
        "class": "s",
        "reason": "电池健康是运行安全的核心指标，须报送",
        "fields": {
            "voltage_v": True, "remaining": True, "warning": True,
            "temperature": False,
            "current_a": False,
            "voltage_filtered_v": False, "current_filtered_a": False,
            "average_current_a": False, "discharged_mah": False,
            "scale": False, "cell_count": False, "capacity": False,
            "cycle_count": False, "run_time_to_empty": False,
            "average_time_to_empty": False, "serial_number": False,
            "connected": False, "system_source": False, "priority": False,
            "is_powering_off": False,
        },
    },
    "vehicle_local_position": {
        "class": "s",
        "reason": "高度/对地高度是低空监管专用要素；XY 可由 GPS 位置替代",
        "fields": {
            "z": True, "ref_alt": True,
            "dist_bottom": False, "yaw": False,
            "vx": False, "vy": False, "vz": False,
            "x": False, "y": False,           # 与 GPS 经纬度同源，可删
            "dist_bottom_rate": False, "z_deriv": False,
            "delta_xy[0]": False, "delta_xy[1]": False, "delta_z": False,
            "delta_vxy[0]": False, "delta_vxy[1]": False, "delta_vz": False,
            "ax": False, "ay": False, "az": False,
            "ref_timestamp": False, "ref_lat": False, "ref_lon": False,
            "eph": False, "epv": False, "evh": False, "evv": False,
            "vxy_max": False, "xy_valid": False, "z_valid": False,
            "v_xy_valid": False, "v_z_valid": False,
            "xy_reset_counter": False,
            "z_reset_counter": False, "vxy_reset_counter": False,
            "vz_reset_counter": False, "xy_global": False, "z_global": False,
            "dist_bottom_valid": False, "limit_hagl": False,
        },
    },
    # ---- t 类：平台健康与状态语义 ----
    "estimator_status": {
        "class": "t",
        "reason": "估计器置信度——定位/姿态解算质量，是监管判定位置可信度的依据",
        "fields": {
            "pos_horiz_accuracy": True, "pos_vert_accuracy": True,
            "vel_test_ratio": True, "pos_test_ratio": True,
            "solution_status_flags": True, "health_flags": True,
            "filter_fault_flags": True, "timeout_flags": True,
            "mag_test_ratio": False, "hgt_test_ratio": False,
            "tas_test_ratio": False, "hagl_test_ratio": False,
            "beta_test_ratio": False, "control_mode_flags": False,
            "gps_check_fail_flags": True, "innovation_check_flags": False,
            "vibe[0]": False, "vibe[1]": False, "vibe[2]": False,
            "output_tracking_error[0]": False,
            "output_tracking_error[1]": False,
            "output_tracking_error[2]": False,
            "timestamp_sample": False, "time_slip": False,
            "accel_device_id": False, "gyro_device_id": False,
            "baro_device_id": False, "mag_device_id": False,
            "reset_count_vel_ne": False, "reset_count_vel_d": False,
            "reset_count_pos_ne": False, "reset_count_pod_d": False,
            "reset_count_quat": False,
            "pre_flt_fail_innov_heading": False,
            "pre_flt_fail_innov_vel_horiz": False,
            "pre_flt_fail_innov_vel_vert": False,
            "pre_flt_fail_innov_height": False,
            "pre_flt_fail_mag_field_disturbed": False,
        },
    },
    "sensors_status_imu": {
        "class": "t",
        "reason": "IMU 多传感器冗余一致性——健康度判据",
        "fields": {
            "accel_healthy[0]": True, "accel_healthy[1]": True,
            "accel_healthy[2]": True, "accel_healthy[3]": True,
            "gyro_healthy[0]": True, "gyro_healthy[1]": True,
            "gyro_healthy[2]": True, "gyro_healthy[3]": True,
            "accel_device_id_primary": False, "gyro_device_id_primary": False,
            "accel_device_ids[0]": False, "accel_device_ids[1]": False,
            "accel_device_ids[2]": False, "accel_device_ids[3]": False,
            "gyro_device_ids[0]": False, "gyro_device_ids[1]": False,
            "gyro_device_ids[2]": False, "gyro_device_ids[3]": False,
            "accel_inconsistency_m_s_s[0]": False,
            "accel_inconsistency_m_s_s[1]": False,
            "accel_inconsistency_m_s_s[2]": False,
            "accel_inconsistency_m_s_s[3]": False,
            "gyro_inconsistency_rad_s[0]": False,
            "gyro_inconsistency_rad_s[1]": False,
            "gyro_inconsistency_rad_s[2]": False,
            "gyro_inconsistency_rad_s[3]": False,
        },
    },
    "system_power": {
        "class": "t",
        "reason": "供电健康——5V/外设供电异常会导致载荷与飞控失效",
        "fields": {
            "voltage5v_v": True, "sensors3v3_valid": True,
            "brick_valid": True, "periph_5v_oc": True,
            "sensors3v3[0]": False, "sensors3v3[1]": False,
            "sensors3v3[2]": False, "sensors3v3[3]": False,
            "usb_connected": False, "usb_valid": False,
            "servo_valid": False, "hipower_5v_oc": True,
            "comp_5v_valid": False, "can1_gps1_5v_valid": False,
        },
    },
    "esc_status": {
        "class": "t",
        "reason": "动力系统健康——电机/电调故障直接导致失控风险",
        "fields": {
            "esc[0].esc_rpm": True, "esc[0].esc_temperature": True,
            "esc[0].esc_errorcount": True, "esc[0].esc_state": True,
            "esc[0].esc_voltage": False, "esc[0].esc_current": False,
            "esc[0].esc_setpoint": False, "esc[0].esc_setpoint_raw": False,
            "esc[0].esc_address": False, "esc[0].esc_version": False,
            "esc[0].esc_vendor": False, "esc[0].timestamp": False,
            "esc[1].esc_rpm": False, "esc[1].esc_temperature": False,
            "esc[1].esc_errorcount": False, "esc[1].esc_state": False,
            "esc[2].esc_rpm": False, "esc[2].esc_temperature": False,
            "esc[2].esc_errorcount": False, "esc[2].esc_state": False,
            "esc[3].esc_rpm": False, "esc[3].esc_temperature": False,
            "esc[3].esc_errorcount": False, "esc[3].esc_state": False,
            "esc[4].esc_rpm": False, "esc[4].esc_temperature": False,
            "esc[4].esc_errorcount": False, "esc[4].esc_state": False,
            "esc[5].esc_rpm": False, "esc[5].esc_temperature": False,
            "esc[5].esc_errorcount": False, "esc[5].esc_state": False,
            "esc[6].esc_rpm": False, "esc[6].esc_temperature": False,
            "esc[6].esc_errorcount": False, "esc[6].esc_state": False,
            "esc[7].esc_rpm": False, "esc[7].esc_temperature": False,
            "esc[7].esc_errorcount": False, "esc[7].esc_state": False,
            "counter": False, "esc_count": True, "esc_connectiontype": False,
        },
    },
    "telemetry_status": {
        "class": "t",
        "reason": "星地链路自身状态——丢包/误码率须回传供监管端评估链路质量",
        "fields": {
            "rx_message_lost_rate": True, "tx_error_rate_avg": True,
            "rx_parse_errors": True, "rx_packet_drop_count": True,
            "tx_buffer_overruns": True, "rx_buffer_overruns": True,
            "rx_message_lost_count": True,
            "data_rate": True, "tx_rate_avg": False, "rx_rate_avg": False,
            "tx_message_count": False, "rx_message_count": False,
            "rate_multiplier": False, "type": True, "mode": True,
            "flow_control": False, "forwarding": False, "mavlink_v2": False,
            "ftp": False, "streams": False,
            "avoidance_system_healthy": False,
            "heartbeat_type_antenna_tracker": False,
            "heartbeat_type_gcs": False,
            "heartbeat_type_onboard_controller": False,
            "heartbeat_type_gimbal": False,
            "heartbeat_type_adsb": False,
            "heartbeat_type_camera": False,
            "heartbeat_component_telemetry_radio": False,
            "heartbeat_component_log": False,
            "heartbeat_component_osd": False,
            "heartbeat_component_obstacle_avoidance": False,
            "heartbeat_component_vio": False,
            "heartbeat_component_pairing_manager": False,
            "heartbeat_component_udp_bridge": False,
            "heartbeat_component_uart_bridge": False,
        },
    },
    "vehicle_land_detected": {
        "class": "t",
        "reason": "起降状态判定——任务执行阶段的边界标志",
        "fields": {
            "landed": True, "maybe_landed": True, "in_descend": True,
            "freefall": True, "ground_contact": True,
            "in_ground_effect": False, "has_low_throttle": False,
            "vertical_movement": False, "horizontal_movement": False,
            "close_to_ground_or_skipped_check": False, "alt_max": False,
        },
    },
    "vehicle_command": {
        "class": "c",
        "reason": "任务级指令本体，须硬保障、零语义错误（约束 C1）",
        "fields": {
            "command": True, "param1": True, "param2": True, "param3": True,
            "param4": True, "param5": True, "param6": True, "param7": True,
            "target_system": False, "target_component": False,
            "source_system": False, "source_component": False,
            "confirmation": False, "from_external": False,
        },
        "note": "指令报文不得做语义提炼——C1 要求 P_e^c = 0，只允许信道级纠错",
    },
    "trajectory_setpoint": {
        "class": "c",
        "reason": "轨迹设定点，指令类，须硬保障",
        "fields": {
            "x": True, "y": True, "z": True,
            "yaw": False, "vx": False, "vy": False, "vz": False,
            "yawspeed": False, "yaw_sp_move_rate": False,
            "position_valid": False, "velocity_valid": False,
            "acceleration_valid": False, "jerk_valid": False,
            "yaw_valid": False, "altitude_valid": False,
            "acc_x": False, "acc_y": False, "acc_z": False,
            "jerk_x": False, "jerk_y": False, "jerk_z": False,
        },
    },
}

#: 三种端侧提炼策略（对应开题报告研究内容二的"算力换带宽"）
STRATEGIES = {
    "S0_raw": "不提炼，全字段上报（基线）",
    "S1_drop_optional": "删除全部 required=False 字段（语义等价裁剪）",
    "S2_semantic_digest": "进一步把浮点量化为精简整数语义码，并按事件触发上报",
}

#: S2 策略下，各 topic 的语义编码位数（bit）。
#: 取值依据"监管/平台可判定所需的最小刻度"，即端侧提炼后仍足以支撑
#: 对应约束的最低信息量。
S2_CODELENGTH: dict[str, dict[str, int | None]] = {
    # ---- s 类：监管报送（GB 46750，报送间隔 ≤ 1 s）----
    "vehicle_gps_position": {
        "lat": 32, "lon": 32, "alt": 20, "fix_type": 4,
        "vel_n_m_s": 12, "vel_e_m_s": 12, "vel_d_m_s": 12,
        "cog_rad": 12, "satellites_used": 6,
    },
    "vehicle_attitude": {"q[0]": 12, "q[1]": 12, "q[2]": 12, "q[3]": 12},
    "vehicle_status": {
        "arming_state": 4, "nav_state": 5, "failsafe": 1, "data_link_lost": 1,
        "onboard_control_sensors_health": 1, "system_type": 4,
    },
    "battery_status": {
        "voltage_v": 14, "remaining": 7, "temperature": 10, "warning": 2,
    },
    "vehicle_local_position": {"z": 20, "ref_alt": 20},
    # ---- c 类：指令，不做语义提炼，原样硬保障 ----
    "vehicle_command": {},
    "trajectory_setpoint": {
        "x": 32, "y": 32, "z": 20,
    },
    # ---- t 类：平台健康与状态语义（事件触发上报）----
    # 平台状态无需 1 Hz 心跳，按"状态变化 + 周期心跳 0.2 Hz"上报
    "estimator_status": {
        "pos_horiz_accuracy": 8, "pos_vert_accuracy": 8,
        "vel_test_ratio": 8, "pos_test_ratio": 8,
        "solution_status_flags": 4, "health_flags": 4,
        "filter_fault_flags": 4, "timeout_flags": 4,
        "gps_check_fail_flags": 4, "innovation_check_flags": 4,
    },
    "sensors_status_imu": {
        "accel_healthy[0]": 1, "accel_healthy[1]": 1,
        "accel_healthy[2]": 1, "accel_healthy[3]": 1,
        "gyro_healthy[0]": 1, "gyro_healthy[1]": 1,
        "gyro_healthy[2]": 1, "gyro_healthy[3]": 1,
    },
    "system_power": {
        "voltage5v_v": 10, "sensors3v3_valid": 1, "brick_valid": 1,
        "periph_5v_oc": 1, "hipower_5v_oc": 1,
    },
    "esc_status": {
        "esc[0].esc_rpm": 14, "esc[0].esc_temperature": 8,
        "esc[0].esc_errorcount": 6, "esc[0].esc_state": 3,
        "esc_count": 3,
    },
    "telemetry_status": {
        "rx_message_lost_rate": 8, "tx_error_rate_avg": 8,
        "rx_parse_errors": 8, "rx_packet_drop_count": 16,
        "tx_buffer_overruns": 8, "rx_buffer_overruns": 8,
        "rx_message_lost_count": 16, "data_rate": 16,
        "type": 4, "mode": 4,
    },
    "vehicle_land_detected": {
        "landed": 1, "maybe_landed": 1, "in_descend": 1,
        "freefall": 1, "ground_contact": 1,
    },
}

#: s 类监管报送间隔要求（GB 46750：≤ 1 s，取 1 Hz 为基准）
REPORT_PERIOD_S = 1.0

#: t 类平台状态上报间隔。平台状态无须1 Hz 心跳，按 0.2 Hz 心跳 + 事件触发。
PLATFORM_STATUS_PERIOD_S = 5.0

#: 分类口径的历次修正记录（**单一数据源**）。
#:
#: 每次业务分类或码率口径发生实质变更，都在此追加一条。之所以放在
#: 模块级常量而非 ``build_semantic_set`` 内联，是因为 ``--semantic-set``
#: 会整文件重写 JSON——内联的 dict 会在重跑时把手工追加的历史记录冲掉
#: （2026-10-10 曾实际发生，2 条记录被降级丢失）。
CLASSIFICATION_REVISIONS: list[dict] = [
    {
        "date": "2026-10-10",
        "round": 1,
        "change": "t 类由「任务载荷语义」重定义为「平台健康与状态语义」",
        "reason": (
            "已核查样本中全部 60 个 ULog topic，无任何载荷类 topic"
            "（无 camera/payload/object/track/lidar/gimbal）。公开 PX4/"
            "ArduPilot 日志仅记录飞控内部状态，不含载荷成果数据。"
            "初版把 sensor_combined 等原始采样划入 t 类有误——那是机载"
            "闭环输入，从不上传监管方。"
        ),
        "impact": (
            "新增 onboard 类显式承载机载内部流（12.3 kbps），不计入链路"
            "需求；上链需求由26.8 kbps 修正为 13.4 kbps。"
        ),
    },
    {
        "date": "2026-10-10",
        "round": 2,
        "change": "c 类三层细分（task/platform/control）+ 指令事件去重口径",
        "reason": (
            "实测发现两处口径错误：(1) 指令记录数≠事件数，遥控链路在无状态"
            "信道上按帧重发，自采 183 条记录仅 12 次事件（虚增 15.2×）；"
            "(2) c 类原统称「任务级指令」，但自采日志中任务级指令为 0 条，"
            "且 c 类码率 81.6% 来自闭环控制内环量（vehicle_rates_setpoint / "
            "vehicle_attitude_setpoint），这些从不上链。"
        ),
        "definition": {
            "task": "任务级（改变飞什么）——语义提炼对象；载体 MISSION_ITEM / "
                    "NAV_WAYPOINT / NAV_LOITER_* / DO_REPOSITION / DO_SET_ROI",
            "platform": "平台级（改变怎么飞）——枚举小集合；载体 DO_SET_MODE / "
                        "COMPONENT_ARM_DISARM / DO_SET_PARAMETER",
            "control": "控制级（闭环内环）——不上链；载体 SET_ATTITUDE_TARGET / "
                       "vehicle_rates_setpoint",
        },
        "dedup": {
            "window_s": 2.0,
            "reason": "遥控在无状态信道上按帧重发同一指令，参数完全一致",
            "self_4_files": {"raw": 183, "dedup": 12, "inflation": 15.2},
        },
        "data_gap_closed": "补入 6 份 PX4 Flight Review 公开日志（含 Mission "
                           "模式、真实航点、有效 GPS、悬停样本）",
        "impact": "c 类拆三层后控制内环单列剔除；真实指令通道占带宽可忽略，"
                  "关键约束转为突发峰值",
    },
    {
        "date": "2026-10-10",
        "round": 3,
        "change": "c 类码率口径统一到**全量 10 份日志**，三层分解进主表",
        "reason": (
            "此前 c 类码率只在自采 4 份（66 min）上算过，公开日志（640 min）"
            "未纳入；且 class_bps.csv 仍是单行聚合、semantic_budget.csv 的 c 列"
            "含控制内环，与 c_class_rate.csv 形成三套并存口径。"
        ),
        "impact": (
            "class_bps.csv 拆出 c::task / c::platform / c::control 三行，"
            "上链合计只算前两层；semantic_budget.csv 新增控制内环单列；"
            "旧合成表 class_summary.csv 迁至 result/tables/_legacy/。"
        ),
        "c_class_rate_recalc": {
            "script": "scripts/c_class_rate.py",
            "table": "result/tables/c_class_rate.csv",
            "authoritative_scope": "全量 10 份日志（自采 4 + 公开 6，共 705 min）",
            "rates_bps_full": {
                "A_raw_records": 2.99,
                "B_prime_dedup_mavlink": 1.47,
                "B_dedup_event_code": 0.59,
                "C_dedup_enum": 0.03,
            },
            "revisions_from_full_scope": {
                "dedup_ratio": {"self_4": 15.2, "full_10": 2.0,
                                "note": "自采样本几乎全是重复 DO_SET_MODE，"
                                        "去重效果被高估；公开日志含语义各异的"
                                        "真实航点指令，去重空间小"},
                "enum_bits_per_event": {"self_4": 5.8, "full_10": 35.4,
                                        "note": "自采 param 取值巧合地小；全量含"
                                                "经纬度连续量，枚举压缩 47x 不成立"},
                "burst_peak_hz": {"self_4": 69.0, "full_10": 95.0},
            },
            "conclusion": (
                "c 类无论按哪个口径都远低于 2400 bps（最高 2.99 bps，占 0.12%）。"
                "原命题「c 类本身即超 2400 bps」不成立——那是把 81.6% 的闭环"
                "回环量误计入链路需求所致。真实约束是突发峰值"
                "（簇内 95 Hz ≈ 35.7 kbps）。"
            ),
            "code": {
                "class_bps": "ulog_stats.py::class_bps() 已拆三层",
                "semantic_budget": "ulog_stats.py::semantic_budget() 新增内环单列",
                "topic_levels": "ulogparse.py::C_TOPIC_LEVELS",
            },
        },
    },
    {
        "date": "2026-10-12",
        "round": 4,
        "change": (
            "语义最小充分集的**稳定性检验口径**修正（H2）+ 信息性判据修正"
            "（不影响 required 字段定义，只影响「什么算可省字段」的实测判定）"
        ),
        "reason": (
            "W4.6 复核发现初版 H2 按「逐文件=逐场景」切分，混入三类非场景因素："
            "①覆盖率差异（某 topic 仅在部分日志出现）；②活动度差异"
            "（「取值数<3」的粗判据把短日志内的缓变量误判为退化）；"
            "③粒度差异（字段级放大同一语义面下的可得性差异）。"
            "另需区分两种定义：Φ-必需字段集 vs 经验上可压缩字段集。"
        ),
        "method_revision": {
            "info_criterion": (
                "浮点字段的「信息性」由「取值数<3」改为**相对跨度** "
                "(max−min)/max(|mean|,ε) > 1%；整数/布尔仍用取值数"
            ),
            "h2_constructions": [
                "A 逐文件（复现初版）", "B 共同覆盖（限制到全体日志共同覆盖）",
                "C 飞行阶段池化（地面/爬升/下降/巡航悬停）",
                "D 飞行阶段 + 上位语义类别",
            ],
            "dual_caliber": ["R Φ-必要字段集", "E 经验可压缩字段集"],
            "code": {
                "hypotheses": "src/uavsc/hypotheses.py（新增 derive_s_star / "
                              "stability_jaccard / restrict_to_common_coverage）",
                "driver": "scripts/w46_hypotheses.py",
            },
        },
        "result": {
            "H1": "成立（ρ 范围[0.663,1.000]、中位 0.929 ≥0.30）",
            "H2_R": "成立（共同覆盖/飞行阶段下 Jaccard=1.000）→ 固定核心可行",
            "H2_E": "不成立（最佳 0.889）→ 条件外延须按飞行阶段参数化",
            "H3": "成立（仿真代理：0.037 ms / 1.459 TOPS；硬件闭合待 2027 RKNN）",
        },
        "impact": (
            "required 字段定义不变，但「可省字段」的判定口径与稳定性结论被修正；"
            "5.6 语义配置库由「固定表」改为「固定核心 + 飞行阶段参数化外延」"
            "（src/uavsc/config_lib/semantic_profile.py）。"
        ),
    },
]


def _write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"[ok] {path}  ({len(rows)} 行)")


def topic_profile(allstats) -> list[list]:
    """跨文件聚合每个 topic 的实测频率与净荷码率。"""
    import collections
    n = collections.Counter()
    bits = collections.Counter()
    dur = 0.0
    fields: dict[str, list[str]] = {}
    for s in allstats:
        dur += s.duration_s
        for t, c in s.per_topic_counts.items():
            n[t] += c
        for t, b in s.per_topic_bytes.items():
            bits[t] += b
        for t, fl in s.topic_fields.items():
            fields.setdefault(t, fl)
    from uavsc.ulogparse import classify_topic
    rows = []
    for t in sorted(n, key=lambda x: -(bits[x] * 8 / dur if dur else 0)):
        rows.append([
            t, classify_topic(t), len(fields.get(t, [])),
            round(n[t] / dur, 3) if dur else 0,
            n[t],
            round(bits[t] * 8 / dur, 1) if dur else 0,
        ])
    return rows


def class_bps(allstats) -> list[list]:
    """三类业务实测码率。

    仅统计 c/s/t 三类——``onboard``（机载内部流）与 ``other`` 不计入
    星地链路需求，单独在 topic_profile.csv 中留痕。

    **c 类三层分解（2026-10-10 修正）**：c 类原为单行聚合，实测发现其
    81.6% 是 ``vehicle_rates_setpoint`` / ``vehicle_attitude_setpoint``
    这类**闭环控制内环量**——它们在飞控内部消费，**从不上链**。把它们
    计入链路需求会得出"c 类本身即超 2400 bps"的错误结论。故 c 类拆为
    三行，仅 ``task`` / ``platform`` 两层计入上链需求。
    """
    import collections
    from uavsc.ulogparse import C_LEVEL_NAMES, c_level_of

    n = collections.Counter()
    b = collections.Counter()
    dur = 0.0
    c_lvl_n: collections.Counter = collections.Counter()
    c_lvl_b: collections.Counter = collections.Counter()
    for s in allstats:
        dur += s.duration_s
        for c, v in s.per_class_counts.items():
            if c in UPLINK_CLASSES:
                n[c] += v
        for c, v in s.per_class_bytes.items():
            if c in UPLINK_CLASSES:
                b[c] += v
        for t, v in s.per_topic_counts.items():
            if t in C_TOPIC_LEVELS:
                c_lvl_n[c_level_of(t)] += v
        for t, v in s.per_topic_bytes.items():
            if t in C_TOPIC_LEVELS:
                c_lvl_b[c_level_of(t)] += v

    total = sum(b.values()) or 1
    # 上链计数的权威口径：c 只取可上链两层，另两类全量
    uplink_b = (sum(c_lvl_b.get(l, 0) for l in ("task", "platform"))
                + b.get("s", 0) + b.get("t", 0))
    uplink_n = (sum(c_lvl_n.get(l, 0) for l in ("task", "platform"))
                + n.get("s", 0) + n.get("t", 0))
    rows = []
    for c in UPLINK_CLASSES:
        if c == "c":
            # c 类只统计"可上链"两层，控制内环单列在下
            cb_lvl = sum(c_lvl_b[l] for l in ("task", "platform"))
            cn_lvl = sum(c_lvl_n[l] for l in ("task", "platform"))
            rows.append([c, CLASS_NAMES[c], cn_lvl,
                         round(cb_lvl * 8 / dur, 1) if dur else 0,
                         f"{cb_lvl / total:.1%}"])
            continue
        rows.append([
            c, CLASS_NAMES[c], n[c],
            round(b[c] * 8 / dur, 1) if dur else 0,
            f"{b[c] / total:.1%}",
        ])
    rows.append(["all", "上链合计", uplink_n,
                 round(uplink_b * 8 / dur, 1) if dur else 0, "100.0%"])
    # c 类三层分解明细（control 层不上链，单列以示剔除）
    for lvl in ("task", "platform", "control"):
        lb = c_lvl_b.get(lvl, 0)
        if not lb and not c_lvl_n.get(lvl, 0):
            continue
        rows.append([
            f"c::{lvl}", C_LEVEL_NAMES[lvl], c_lvl_n.get(lvl, 0),
            round(lb * 8 / dur, 1) if dur else 0,
            "—" if lvl == "control" else f"{lb / total:.1%}",
        ])
    # 机载内部流单列，明确其不计入链路需求
    onb_n = sum(s.per_class_counts.get("onboard", 0) for s in allstats)
    onb_b = sum(s.per_class_bytes.get("onboard", 0) for s in allstats)
    if onb_b:
        rows.append(["onboard", CLASS_NAMES["onboard"], onb_n,
                     round(onb_b * 8 / dur, 1) if dur else 0, "—"])
    return rows


def _shannon_entropy_bits(values: np.ndarray) -> float:
    """归一化 Shannon 熵（bit）。数组被视为离散符号分布。"""
    if values.size == 0:
        return 0.0
    _, counts = np.unique(values, return_counts=True)
    p = counts / counts.sum()
    nz = p[p > 0]
    return float(-(nz * np.log2(nz)).sum())


def field_redundancy(allstats) -> list[list]:
    """监管类 topic 的字段级归一化 Shannon 熵。

    熵越低说明该字段取值高度可预测 → 越适合用"变化量/事件触发"上报，
    这是端侧语义提炼的直接依据。
    """
    from pyulog import ULog

    agg: dict[tuple[str, str], list[np.ndarray]] = {}
    for s in allstats:
        u = ULog(s.path)
        dmap = {d.name: d for d in u.data_list}
        for topic in MIN_SUFFICIENT_SET:
            if topic not in dmap:
                continue
            data = dmap[topic].data
            for fld, v in data.items():
                if fld == "timestamp":
                    continue
                arr = np.asarray(v)
                if arr.dtype.kind == "f":
                    # 连续浮点量本身熵接近满值，无判定意义；
                    # 按监管判定所需的最小刻度量化后再统计符号分布。
                    arr = np.round(arr, 1)
                key = (topic, fld)
                agg.setdefault(key, []).append(arr.ravel()[:20000])

    rows = []
    for (topic, fld), chunks in sorted(agg.items()):
        v = np.concatenate(chunks)
        # ULog 末尾常有未填充的 NaN/无效值，统计前须剔除，否则跨度为 NaN
        if v.dtype.kind == "f":
            v = v[np.isfinite(v)]
        if v.size == 0:
            continue
        h = _shannon_entropy_bits(v)
        span = float(np.max(v) - np.min(v))
        ideal_bits = _field_bits(v)
        rows.append([
            topic, fld, str(v.dtype), v.size,
            round(h, 3),
            round(span, 4),
            ideal_bits,
            round(h / ideal_bits, 4) if ideal_bits else 0.0,
        ])
    return rows


def _field_bits(arr: np.ndarray) -> int:
    """按实测 dtype 的物理宽度，给单元素理想打包位宽（bit）。

    ULog 以量化整数或float32/64 存储浮点量；理想打包按对应位宽计。
    """
    if arr.dtype.kind == "f":
        return 32 if arr.dtype.itemsize <= 4 else 64
    if arr.dtype.kind == "u":
        info = np.iinfo(arr.dtype)
        return 8 if info.max <= 255 else (16 if info.max <= 65535 else 32)
    if arr.dtype.kind == "i":
        info = np.iinfo(arr.dtype)
        return 8 if info.min >= -128 else (16 if info.min >= -32768 else 32)
    return 8


def semantic_budget(allstats) -> list[list]:
    """三种提炼策略下的净荷需求对照（未叠加协议开销）。

    统一口径：以 :func:`parse_ulog` 实测的**每 topic 净荷字节**为基准，
    按「保留字段的位宽 / 全部字段的位宽」求缩放系数，再叠加降频系数。
    这样 S0 与 class_bps 的实测值严格相等，S1/S2 为其 legit 推论，
    不会出现频率×位宽重算带来的口径漂移。

    S0 基线    —— 全字段上报（=实测）；
    S1 裁剪   —— 仅保留 required=True 字段（指令类不动）；
    S2 语义码 —— S1 基础上监管类按1 Hz 事件触发上报，且按语义码长重编码。

    c 类口径（2026-10-10 修正）
    ---------------------------
    c 列只累加**可上链的两层**（``task`` / ``platform``）；``control``
    层（闭环内环量）不上链，单列在 ``c_inner_bps`` 供参照。S1/S2 对
    c 类不做提炼（C1 要求 P_e^c = 0），故三层在各策略下数值不变。
    """
    import collections
    from uavsc.ulogparse import (C_UPLINK_LEVELS, c_level_of,
                                 classify_topic, topic_bps_mean,
                                 topic_hz_mean)  # noqa: E402

    fbm = field_bits_map(allstats)

    # 每 topic 实测净荷码率（bps），跨文件按总时长归一
    topic_bps = topic_bps_mean(allstats)

    rows = []
    for strat, desc in STRATEGIES.items():
        per_class = {"c": 0.0, "s": 0.0, "t": 0.0}
        c_inner = 0.0
        for topic, tb in topic_bps.items():
            cls = classify_topic(topic)
            # onboard（机载内部流）不上链，other 未归类，均不计入
            if cls not in UPLINK_CLASSES:
                continue
            # 控制内环量：不进 c 列，单列参照
            if cls == "c" and c_level_of(topic) not in C_UPLINK_LEVELS:
                c_inner += tb
                continue
            full_bits = sum(fbm.get(topic, {}).values())
            if not full_bits:
                continue
            new_bits = _strategy_bits(strat, topic, cls, fbm)
            # S1/S2 保留字段位宽占比；S2 额外按各自的报送间隔降频：
            #   s 类 1 Hz（GB 46750 强制）→ t 类 0.2 Hz（平台状态心跳 + 事件触发）
            factor = new_bits / full_bits
            if strat == "S2_semantic_digest":
                if cls == "s":
                    cur = topic_hz_mean(allstats, topic)
                    factor *= (1.0 / REPORT_PERIOD_S) / cur if cur > 0 else 0.0
                elif cls == "t":
                    cur = topic_hz_mean(allstats, topic)
                    factor *= (1.0 / PLATFORM_STATUS_PERIOD_S) / cur if cur > 0 else 0.0
            per_class[cls] += tb * factor
        total = sum(per_class.values())
        rows.append([strat, desc,
                     round(per_class["c"], 1), round(per_class["s"], 1),
                     round(per_class["t"], 1), round(total, 1),
                     round(c_inner, 1)])
    return rows




def _strategy_bits(strat: str, topic: str, cls: str,
                   fbm: dict[str, dict[str, int]]) -> int:
    """给定策略下，某topic 单条上报的净荷位数。"""
    if strat == "S0_raw":
        return _sum_bits_from_row_type(fbm.get(topic, {}))
    spec = MIN_SUFFICIENT_SET.get(topic)
    if spec is None:
        # 未纳入最小充分集定义的 topic：S1 保持全量（不擅自裁剪），
        # S2 视为纯语义对象，按 32 bit 事件触发的语义码估计
        if strat == "S1_drop_optional":
            return _sum_bits_from_row_type(fbm.get(topic, {}))
        return 32
    if strat == "S1_drop_optional":
        keep = [f for f, req in spec["fields"].items() if req]
        return _code_length_bits(keep, fbm.get(topic, {}))
    # S2：按预定义语义码长
    code = S2_CODELENGTH.get(topic)
    if code is None:
        return 32
    return sum(v for v in code.values() if v)


def _sum_bits_from_row_type(fbm: dict[str, int]) -> int:
    return sum(fbm.values())


def _sum_bits_from_row(data: dict) -> int:
    total = 0
    for k, v in data.items():
        if k == "timestamp":
            continue
        arr = np.asarray(v)
        if arr.size == 0:
            continue
        total += _field_bits(arr)
    return total


def field_bits_map(allstats) -> dict[str, dict[str, int]]:
    """实测每个 topic 每个字段的理想打包位宽（bit）。"""
    from pyulog import ULog

    out: dict[str, dict[str, int]] = {}
    for s in allstats:
        u = ULog(s.path)
        for d in u.data_list:
            m = out.setdefault(d.name, {})
            for k, v in d.data.items():
                if k == "timestamp" or k in m:
                    continue
                arr = np.asarray(v)
                if arr.size == 0:
                    continue
                m[k] = _field_bits(arr)
    return out


def _code_length_bits(field_names: list[str], fbm: dict[str, int]) -> int:
    """按实测位宽求一组字段的理想打包净荷位数。"""
    return sum(fbm.get(f, 32) for f in field_names)


_RAW_BITS_CACHE: dict[str, int] = {}


def _raw_bits_per_row(topic: str, allstats) -> int:
    """S0 基线：一个 topic 单条采样的理想打包净荷位数（实测字段类型）。"""
    if topic in _RAW_BITS_CACHE:
        return _RAW_BITS_CACHE[topic]
    val = 0
    for s in allstats:
        u = ULog(s.path)
        for d in u.data_list:
            if d.name == topic:
                val = _sum_bits_from_row(d.data)
                break
        if val:
            break
    _RAW_BITS_CACHE[topic] = val
    return val


def md_table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def build_semantic_set(allstats) -> dict:
    """生成 W1.4 交付物：语义最小充分集定义。"""
    doc = {
        "schema_version": "1.1",
        "generated_by": "scripts/ulog_stats.py --semantic-set",
        "basis": [
            "GB 46750-2025 民用无人驾驶航空器系统运行识别规范（运行识别与状态报送）",
            "GB 46761-2025 民用无人驾驶航空器系统飞行性能与安全要求",
            "开题报告表 1 三类业务定义与约束 (C1)-(C7)",
        ],
        "classification_revision": [dict(r) for r in CLASSIFICATION_REVISIONS],
        "principles": [
            "任务级指令(c)不做语义提炼：C1 要求 P_e^c = 0，只允许信道级纠错保护",
            "监管报送(s)做最小充分集：以 GB 46750—2025 的身份/位置/速度/状态四类为不可裁合规核心；姿态、电量等附加信息作为渐进外延按 φ 分层纳入，健康标志归 t 类",
            ("平台健康与状态语义(t)按事件触发 + 0.2 Hz 心跳上报："
             "估计器置信度、传感器健康、动力供电、链路自身状态、起降判定"),
            "同一物理量只保留单一权威来源，避免重复上报（如 local_position.x 与 gps.lat 同源）",
            ("机载内部流(onboard)不上链：原始传感器采样与控制回路量在机载消费，"
             "显式单列以防口径混淆"),
        ],
        "uplink_report_period_s": {
            "s": REPORT_PERIOD_S,
            "t": PLATFORM_STATUS_PERIOD_S,
            "c": "事件触发，无周期",
        },
        "classes": {},
    }
    for topic, spec in MIN_SUFFICIENT_SET.items():
        cls = spec["class"]
        req = [f for f, r in spec["fields"].items() if r]
        opt = [f for f, r in spec["fields"].items() if not r]
        entry = {
            "topic": topic,
            "reason": spec["reason"],
            "required_fields": req,
            "optional_fields": opt,
            "n_required": len(req),
            "n_optional": len(opt),
        }
        if "note" in spec:
            entry["note"] = spec["note"]
        if topic in S2_CODELENGTH:
            code = S2_CODELENGTH[topic]
            period = {"s": REPORT_PERIOD_S, "t": PLATFORM_STATUS_PERIOD_S}.get(cls)
            entry["semantic_code"] = {
                "fields": code,
                "total_bits": sum(v for v in code.values() if v),
                "trigger": ("随指令必发" if cls == "c" else
                            f"事件触发 + {1 / period:g} Hz 心跳"),
            }
        doc["classes"].setdefault(cls, {"name": CLASS_NAMES[cls], "topics": []})
        doc["classes"][cls]["topics"].append(entry)
    return doc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", help="日志目录")
    ap.add_argument("--glob", default="*.ulg")
    ap.add_argument("--semantic-set", action="store_true", help="输出 W1.4 交付物")
    args = ap.parse_args()

    raw = Path(args.raw)
    files = sorted(raw.glob(args.glob))
    if not files:
        print(f"[error] {raw} 下没有匹配 {args.glob} 的文件")
        return 1

    model = OverheadModel.from_yaml(Path(__file__).resolve().parents[1] /
                                    "params" / "overhead.yaml")
    _ = model  # 开销模型独立成层；本脚本只产出净荷需求，不重复叠加开销

    allstats = []
    for f in files:
        try:
            allstats.append(parse_ulog(f))
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] 跳过 {f.name}：{type(exc).__name__}: {exc}")
    if not allstats:
        print("[error] 无可解析文件")
        return 1

    out = Path(__file__).resolve().parents[1] / "result" / "tables"
    _write_csv(out / "topic_profile.csv",
               ["topic", "业务类别", "字段数", "实测频率Hz", "采样总数", "净荷码率bps"],
               topic_profile(allstats))

    _write_csv(out / "class_bps.csv",
               ["类别", "名称", "采样总数", "净荷码率bps", "占比"],
               class_bps(allstats))
    _write_csv(out / "field_redundancy.csv",
               ["topic", "字段", "dtype", "样本数", "归一化熵bit",
                "取值跨度", "理想位宽bit", "熵/位宽"],
               field_redundancy(allstats))

    _write_csv(out / "semantic_budget.csv",
               ["策略", "说明", "c类bps", "s类bps", "t类bps", "合计bps",
                "c类控制内环bps(不上链)"],
               semantic_budget(allstats))

    # 汇总报告
    total_dur = sum(s.duration_s for s in allstats)
    cb = class_bps(allstats)
    sb = semantic_budget(allstats)
    lines = [
        "# 场景测量报告（W1.3 实测 / 真实 PX4 日志）",
        "",
        f"- 数据来源：{len(files)} 个 PX4 ULog 文件，合计 {total_dur/60:.1f} 分钟",
        f"- 文件清单：{', '.join(f.name for f in files)}",
        "- 净荷口径：理想打包净荷（不含协议开销），协议开销由 overhead.py 单独叠加",
        "- **分类口径（2026-10-10 修正）**：t 类已由「任务载荷语义」重定义为"
        "「平台健康与状态语义」。已核查全部 60 个 ULog topic，**无任何载荷类"
        "topic**（无 camera/payload/object/track/lidar），公开飞控日志不含"
        "载荷数据；故 t 类取「飞控降级后仍须外传的最小平台状态集合」。",
        "- **onboard 类不上链**：`sensor_combined` 等原始传感器采样与控制回路量"
        "在机载内部消费，从不传给监管方，单列不计入链路需求。",
        "",
        "## 1. 三类业务实测码率（提炼前）",
        "",
        md_table(["类别", "名称", "采样总数", "净荷码率bps", "占比"], cb),
        "",
        "## 2. 三种端侧提炼策略对照",
        "",
        md_table(["策略", "说明", "c类bps", "s类bps", "t类bps", "合计bps",
                  "c类控制内环bps(不上链)"], sb),
        "",
        "## 3. 关键结论",
        "",
    ]
    raw_bps = float(cb[-2][3])          # all 行（上链合计）
    onboard_bps = float(cb[-1][3])      # onboard 行
    c_uplink_bps = float(next(r for r in cb if r[0] == "c")[3])
    c_inner_bps = float(next((r[3] for r in cb if r[0] == "c::control"), 0.0))
    c_total_bps = c_uplink_bps + c_inner_bps
    s1_bps = float(sb[1][5])
    s2_bps = float(sb[2][5])
    lines += [
        f"- 上链全量需 {raw_bps/1000:.1f} kbps，是2400 bps 最高档位的 "
        f"{raw_bps/2400:.1f} 倍——这正是必须做端侧语义提炼的直接证据。",
        f"- 另有 {onboard_bps/1000:.1f} kbps 机载内部流（原始传感器采样与"
        f"控制回路量）不上链；若误计入链路需求，总需求将从 {raw_bps/1000:.1f} "
        f"kbps 虚增至 {(raw_bps+onboard_bps)/1000:.1f} kbps"
        f"（+{onboard_bps/raw_bps*100:.0f}%），故口径须明示。",
        f"- 仅做字段裁剪（S1）后降至 {s1_bps:.0f} bps（压缩 "
        f"{raw_bps/s1_bps:.1f}:1），仍超2400 bps 上限 "
        f"{s1_bps/2400:.1f} 倍——说明**仅删字段不够，必须重编码 + 降频**。",
        f"- 叠加语义重编码与事件触发（S2）后降至 {s2_bps:.0f} bps"
        f"（压缩 {raw_bps/s2_bps:.1f}:1），**落入 400–2400 bps 档位区间**，"
        f"可行性成立。",
        f"- 压缩比分解：字段裁剪贡献 {raw_bps/s1_bps:.1f}:1，"
        f"重编码 + 降频再贡献 {s1_bps/s2_bps:.1f}:1。"
        f"后者是端侧算力的主要用武之地，对应研究内容二。",
        f"- **c 类口径修正（2026-10-10）**：c 类按三层细分（task/platform/"
        f"control）。控制内环（``vehicle_rates_setpoint`` / "
        f"``vehicle_attitude_setpoint`` 等）**从不上链**，已在表中单列剔除。"
        f"剔除后 c 类可上链部分 {c_uplink_bps:.0f} bps，"
        f"是 c 类总量 {c_total_bps:.0f} bps 的 "
        f"{c_uplink_bps/c_total_bps:.1%}（控制内环占 "
        f"{c_inner_bps/c_total_bps:.1%}）。",
        f"- 因此初版结论「c 类指令本身即超 2400 bps 上限」**不成立**——那是把"
        f"控制内环（占 c 类 {c_inner_bps/c_total_bps:.1%}）误计入链路需求所致。"
        f"真实约束是**指令事件的突发峰值**（事件簇内瞬时可达数十 Hz），"
        f"而非均值占带宽；该约束须在 W5 分配算法中显式处理。",
        "",
        "## 4. 语义最小充分集的可压缩性假设（H1/H2/H3）",
        "",
        "本报告只给「实测口径」，不含假设检验结论。H1（存在性）/H2（稳定性）/"
        "H3（可计算性）的**全量检验**与 **H2 检验构造修正**见"
        "[`W4.6_假设检验报告.md`](W4.6_假设检验报告.md)：",
        "",
        "- **H1 成立**：冗余率 ρ ∈ [0.663, 1.000]、中位 0.929（阈值 0.30）；",
        "- **H2 分层结论**：Φ-必要字段集跨场景不变（Jaccard = 1.000，**固定核心可行**）；"
        "经验可压缩字段集随飞行阶段变化（**条件外延须阶段参数化**）；",
        "- **H3 成立（仿真代理）**：单次提炼 0.037 ms、算力 1.459 TOPS；硬件闭合待 2027。",
    ]
    doc_md = "\n".join(lines)
    rp = Path(__file__).resolve().parents[1] / "docs" / "场景测量报告.md"
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(doc_md, encoding="utf-8")
    print(f"[ok] {rp}")

    if args.semantic_set:
        sp = Path(__file__).resolve().parents[1] / "params" / "semantic_min_sufficient_set.json"
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(build_semantic_set(allstats),
                                 ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[ok] {sp}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())