#!/usr/bin/env python3
"""File-only synthetic envelope for the existing UpperPrecision controller.

Extends validate_upper_precision_plant.py's independent-rotor fixture. All
parameters and delays below are invented sensitivity probes, not identified
G1-D dynamics, hardware gains, deployment approvals, or MuJoCo results.
"""
import argparse
import copy
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from g1_move.joints import UPPER_JOINTS
from g1_move.upper_precision import UpperPrecision
from validate_upper_precision_plant import SELECTED, SIGNS

METHODS = ("pd", "frozen_bias", "bounded_residual")
LABELS = {"pd": "PD", "frozen_bias": "PD + gravity + frozen bias",
          "bounded_residual": "PD + gravity + bounded residual"}
LEFT = SELECTED[0]
KP, KD, DT, INERTIA = 40., 1., .01, .2
TOLERANCE, SETTLE_S, SPEED_TOLERANCE = .001, .5, .03
FF_CAP, RESIDUAL_CAP, MAX_DT = 3., .75, .1


@dataclass(frozen=True)
class Scenario:
    name: str
    actual_base_nm: float = 2.
    model_base_nm: float = 2.
    actual_slope_nm_rad: float = 0.
    model_slope_nm_rad: float = 0.
    damping_nm_s_rad: float = 6.
    coulomb_nm: float = 0.
    control_period_s: float = .01
    delayed_update_at_s: float = 8.
    delayed_interval_s: float = 0.
    rationale: str = "Inherited matched constant-load fixture."


def scenarios():
    return [
        Scenario("matched"),
        Scenario("slope_8_vs_4", model_base_nm=1.5, actual_slope_nm_rad=8., model_slope_nm_rad=4.,
                 rationale="Existing posture-dependent mismatch fixture: 0.5 Nm initial bias and slope mismatch."),
        Scenario("load_slope_capacity", actual_base_nm=2.4, actual_slope_nm_rad=12.,
                 rationale="Combined +20% load and COM/posture-slope proxy needs 1.12 Nm total residual at target, above 0.75 Nm cap; not independent sensitivity attribution."),
        Scenario("ff_capacity", actual_slope_nm_rad=30., model_slope_nm_rad=30.,
                 rationale="Chosen matched steep load reaches 3.5 Nm at target, above unchanged 3 Nm FF cap."),
        Scenario("dry_friction", coulomb_nm=.2,
                 rationale="Chosen 0.2 Nm dry-friction impulse projection; no identified robot friction."),
        Scenario("period_50ms", model_base_nm=1.5, actual_slope_nm_rad=8., model_slope_nm_rad=4.,
                 control_period_s=.05, rationale="Synthetic 50 ms controller interval; not a measured DDS/IPC delay."),
        Scenario("one_120ms_gap", model_base_nm=1.5, actual_slope_nm_rad=8., model_slope_nm_rad=4.,
                 delayed_interval_s=.12, rationale="One synthetic 120 ms hold after 8 s exceeds the existing 100 ms update guard."),
    ]


def compute_metrics(samples, *, target_rad, initial_rad, fault=None):
    """Settling requires the final uninterrupted in-band tail plus reference arrival.

    Report both entry and confirmation time; one crossing or a short terminal
    tail cannot qualify. A fault invalidates settling even if earlier samples
    passed. No absent samples are extrapolated after early termination.
    """
    if not samples:
        raise ValueError("metrics require at least one sample")
    errors = [target_rad - row["position_rad"] for row in samples]
    direction = 1. if target_rad >= initial_rad else -1.
    tail_start = len(samples)
    for index in range(len(samples)-1, -1, -1):
        row = samples[index]
        qualified = (abs(errors[index]) <= TOLERANCE
                     and abs(row["velocity_rad_s"]) <= SPEED_TOLERANCE
                     and abs(row["reference_rad"]-target_rad) < 1e-12)
        if not qualified:
            break
        tail_start = index
    entry = confirmed = None
    if fault is None and tail_start < len(samples):
        start = samples[tail_start]["time_s"]
        if samples[-1]["time_s"]-start + 1e-12 >= SETTLE_S:
            entry = start
            confirmed = next(row["time_s"] for row in samples[tail_start:]
                             if row["time_s"]-start + 1e-12 >= SETTLE_S)
    final = samples[-1]
    return dict(terminal_error_rad=errors[-1], terminal_error_deg=math.degrees(errors[-1]),
                peak_abs_error_rad=max(map(abs, errors)),
                peak_overshoot_rad=max(0., max(direction*(row["position_rad"]-target_rad)
                                               for row in samples)),
                peak_speed_rad_s=max(abs(row["velocity_rad_s"]) for row in samples),
                settling_entry_s=entry, settling_confirmed_s=confirmed,
                terminal_velocity_rad_s=final["velocity_rad_s"],
                terminal_reference_error_rad=target_rad-final["reference_rad"],
                reference_arrived=abs(target_rad-final["reference_rad"]) < 1e-12)


def _limits():
    # Kept identical to validate_upper_precision_plant.py, never production config.
    return {n: dict(q_lower=-2., q_upper=2., ff_cap_nm=FF_CAP, ff_rate_nm_s=.5,
                    q_rate_rad_s=.02, ideal_torque_cap_nm=4., model_lower=-.5,
                    model_upper=.5, residual_cap_nm=RESIDUAL_CAP, hard_speed_rad_s=.25,
                    max_tracking_error_rad=.15, error_tolerance_rad=TOLERANCE,
                    settle_time_s=SETTLE_S, command_torque_rate_nm_s=2.,
                    observed_torque_rate_nm_s=None) for n in UPPER_JOINTS}


def run_case(scenario, method, *, duration_s=24.):
    if method not in METHODS:
        raise ValueError("unknown method")
    if duration_s <= 0 or abs(duration_s / DT-round(duration_s / DT)) > 1e-8:
        raise ValueError("duration must be a positive multiple of the plant step")
    for interval in (scenario.control_period_s, scenario.delayed_interval_s):
        if interval < 0 or abs(interval / DT-round(interval / DT)) > 1e-8:
            raise ValueError("synthetic intervals must be nonnegative multiples of the plant step")
    if scenario.control_period_s == 0:
        raise ValueError("controller period must be positive")
    initial = {n: .1*SIGNS.get(n, 0.) for n in UPPER_JOINTS}
    # The same original PD hold balances each scenario's actual initial load.
    # Changing load without this initialization would manufacture baseline drift.
    targets = {n: initial[n]+SIGNS[n]*scenario.actual_base_nm/KP for n in SELECTED}
    positions, velocities = dict(initial), dict.fromkeys(UPPER_JOINTS, 0.)
    commands = {n: dict(q=targets.get(n, initial[n]), tau=0., kp=KP, kd=KD, dq=0., mode=1)
                for n in UPPER_JOINTS}
    original = copy.deepcopy(commands)
    context = dict(epoch=1, model_revision="invented-independent-rotors-envelope-v1",
                   payload_revision=scenario.name)

    def load(n):
        return (SIGNS[n]*scenario.actual_base_nm + scenario.actual_slope_nm_rad*(positions[n]-initial[n])
                if n in SELECTED else 0.)

    def model_load(n):
        return (SIGNS[n]*scenario.model_base_nm + scenario.model_slope_nm_rad*(positions[n]-initial[n])
                if n in SELECTED else 0.)

    def inputs(t):
        stamp = 100.+t
        state = dict(sample_monotonic=stamp, now_monotonic=stamp+.001,
                     positions=dict(positions), velocities=dict(velocities))
        gravity = dict(context=dict(context), sample_monotonic=stamp, computed_monotonic=stamp+.0005,
                       positions=dict(positions), gravity_nm={n: model_load(n) for n in UPPER_JOINTS},
                       gravity_frame="AGV_link", backend="synthetic linear load law",
                       source="extended existing invented fixture; not calibrated G1-D")
        return state, gravity

    state, packet = inputs(0.)
    initial_net = KP*(commands[LEFT]["q"]-positions[LEFT])-load(LEFT)
    controller = None
    fault = fault_source = None
    phase = "pd_hold"
    residual = 0.
    try:
        if method != "pd":
            controller = UpperPrecision(commands=commands, selected_joints=list(SELECTED),
                limits=_limits(), context=context, state=state, gravity=packet,
                ki_by_joint=dict.fromkeys(SELECTED, 20. if method == "bounded_residual" else 0.))
            out = controller.snapshot()
            phase, residual = out["phase"], out["current_residual_bias_nm"][LEFT]
    except ValueError as exc:
        fault, fault_source, phase = str(exc), "UpperPrecision initialization", "faulted"
    initial_residual = residual
    samples, history = [], []
    tracking_at = reference_at = None
    next_update = round(scenario.control_period_s/DT)
    previous_update = 0
    gap_inserted = False
    counts = dict(feedforward_cap=0, residual_cap=0, ideal_torque_cap=0)
    max_torque = max_transfer_delta = max_command_rate = 0.
    symmetry_error = 0.
    learned_steps = enabled_steps = 0
    phase_events = [dict(time_s=0., phase=phase)]

    def sample(t):
        return dict(time_s=round(t, 8), position_rad=positions[LEFT], velocity_rad_s=velocities[LEFT],
                    reference_rad=commands[LEFT]["q"], feedforward_nm=commands[LEFT]["tau"],
                    residual_nm=residual, actual_load_nm=load(LEFT), predicted_load_nm=model_load(LEFT), phase=phase)

    samples.append(sample(0.))
    history.append(samples[-1])
    total_steps = round(duration_s/DT)
    for step in range(1, total_steps+1):
        if fault:
            break
        t = step*DT
        for n in UPPER_JOINTS:
            c = commands[n]
            torque = KP*(c["q"]-positions[n])-KD*velocities[n]+c["tau"]
            max_torque = max(max_torque, abs(torque))
            acceleration = (torque-load(n)-scenario.damping_nm_s_rad*velocities[n])/INERTIA
            next_velocity = velocities[n]+DT*acceleration
            # Discrete Coulomb impulse projection includes stiction at zero;
            # no contact or load switching is simulated.
            dry_step = DT*scenario.coulomb_nm/INERTIA if n in SELECTED else 0.
            velocities[n] = math.copysign(max(0., abs(next_velocity)-dry_step), next_velocity)
            positions[n] += DT*velocities[n]
            if n not in SELECTED and c != original[n]:
                raise AssertionError("inactive command changed")
        symmetry_error = max(symmetry_error, abs(positions[SELECTED[0]]+positions[SELECTED[1]]))
        if step == next_update:
            interval = (step-previous_update)*DT
            state, packet = inputs(t)
            old_phase = phase
            if method == "pd":
                if interval > MAX_DT+1e-12:
                    fault = "update interval exceeds limit in common synthetic monitoring guard"
                    fault_source, phase = "baseline harness guard (no UpperPrecision in PD)", "faulted"
            else:
                out = controller.step(commands=commands, state=state, context=context, gravity=packet,
                    residual_update_joints=SELECTED if method == "bounded_residual" else ())
                fault = out["fault"]
                if fault:
                    fault_source = "UpperPrecision"
                commands, phase = out["commands"], out["phase"]
                residual = out["current_residual_bias_nm"][LEFT]
                if not fault:
                    induced = max(abs(v) for v in out["command_induced_ideal_delta_nm"].values())
                    max_command_rate = max(max_command_rate, induced/interval)
                    if old_phase == "support_transfer":
                        max_transfer_delta = max(max_transfer_delta, induced)
                    gate = out["residual_update_gate"][LEFT]
                    learned_steps += int(gate["changed"])
                    enabled_steps += int(gate["enabled"])
                    if phase == "ready_to_track" and tracking_at is None:
                        tracking_at = t
                        out = controller.start_tracking()  # Explicit, only inside this offline experiment.
                        phase, fault = out["phase"], out["fault"]
            if phase != old_phase:
                phase_events.append(dict(time_s=round(t, 8), phase=phase))
            previous_update = step
            interval_steps = round(scenario.control_period_s/DT)
            if (scenario.delayed_interval_s and not gap_inserted
                    and t+1e-12 >= scenario.delayed_update_at_s):
                interval_steps = round(scenario.delayed_interval_s/DT)
                gap_inserted = True
            next_update = step+interval_steps
        row = sample(t)
        samples.append(row)
        if step % 10 == 0 or fault or (len(phase_events)>1 and phase_events[-1]["time_s"] == round(t, 8)):
            history.append(row)
        if reference_at is None and abs(commands[LEFT]["q"]-targets[LEFT]) < 1e-12 and (method == "pd" or tracking_at is not None):
            reference_at = t
        torque = KP*(commands[LEFT]["q"]-positions[LEFT])-KD*velocities[LEFT]+commands[LEFT]["tau"]
        max_torque = max(max_torque, abs(torque))
        counts["feedforward_cap"] += int(abs(commands[LEFT]["tau"]) >= FF_CAP-1e-9)
        counts["residual_cap"] += int(method != "pd" and abs(residual) >= RESIDUAL_CAP-1e-9)
        counts["ideal_torque_cap"] += int(abs(torque) >= 4.-1e-9)
    if history[-1] is not samples[-1]:
        history.append(samples[-1])
    metrics = compute_metrics(samples, target_rad=targets[LEFT], initial_rad=initial[LEFT], fault=fault)
    metrics.update(peak_ideal_torque_nm=max_torque, max_command_induced_rate_nm_s=max_command_rate,
                   max_support_transfer_ideal_change_nm=max_transfer_delta,
                   saturation_sample_counts=counts,
                   saturation_duration_s={key: value*DT for key, value in counts.items()})
    status = ("faulted" if fault else "settled" if metrics["settling_confirmed_s"] is not None
              else "reference_pending" if not metrics["reference_arrived"] else "not_settled")
    return dict(scenario=scenario.name, method=method, status=status, fault=fault, fault_source=fault_source,
                final_phase=phase, simulated_until_s=samples[-1]["time_s"],
                completed_horizon=(fault is None and samples[-1]["time_s"] >= duration_s-1e-9),
                initial_position_rad=initial[LEFT], target_rad=targets[LEFT], initial_net_torque_nm=initial_net,
                initial_residual_nm=initial_residual, terminal_residual_nm=residual,
                terminal_feedforward_nm=commands[LEFT]["tau"], tracking_requested_at_s=tracking_at,
                reference_arrived_at_s=0. if method == "pd" else reference_at,
                residual_learning_changed_updates=learned_steps, residual_learning_enabled_updates=enabled_steps,
                inactive_commands_unchanged=True, bilateral_symmetry_error_rad=symmetry_error,
                metrics=metrics, phase_events=phase_events, history=history)


def make_plot(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    colors = ("#6f7785", "#d88c21", "#1976b3")
    names = [s["name"] for s in result["scenarios"]]
    fig, axes = plt.subplots(2, 2, figsize=(18, 11), constrained_layout=True)
    width = .24
    for method_index, method in enumerate(METHODS):
        rows = [r for r in result["runs"] if r["method"] == method]
        x = np.arange(len(names))+(method_index-1)*width
        fields = ((axes[0, 0], [abs(r["metrics"]["terminal_error_deg"]) for r in rows]),
                  (axes[0, 1], [math.degrees(r["metrics"]["peak_overshoot_rad"]) for r in rows]))
        for ax, values in fields:
            bars = ax.bar(x, values, width, color=colors[method_index], label=LABELS[method])
            for bar, row in zip(bars, rows):
                if row["fault"]:
                    bar.set_hatch("///")
                    ax.annotate("F", (bar.get_x()+width/2, bar.get_height()), ha="center", va="bottom", fontsize=8, color="#b71c1c")
        times = [r["metrics"]["settling_confirmed_s"] for r in rows]
        ax = axes[1, 0]
        ax.bar(x, [v if v is not None else 0 for v in times], width, color=colors[method_index])
        for xx, row, value in zip(x, rows, times):
            if value is None:
                marker = "F" if row["fault"] else "P" if row["status"] == "reference_pending" else "N"
                ax.text(xx, result["duration_s"]+.4, marker, ha="center", fontsize=8, color=colors[method_index])
        saturation = [r["metrics"]["saturation_duration_s"] for r in rows]
        axes[1, 1].bar(x, [r["feedforward_cap"] for r in saturation], width, color=colors[method_index])
        axes[1, 1].bar(x, [r["residual_cap"] for r in saturation], width, color=colors[method_index],
                       bottom=[r["feedforward_cap"] for r in saturation], hatch="xx", alpha=.5)
    titles = ("Terminal absolute error (F = partial run at fault)", "Peak target overshoot",
              "Settling confirmed, final uninterrupted 0.5 s window", "Time at FF cap (solid) / residual cap (hatched)")
    ylabels = ("degrees", "degrees", "seconds; N = not settled, P = reference pending, F = fault", "sampled seconds; overlaps can double count")
    for ax, title, ylabel in zip(axes.flat, titles, ylabels):
        ax.set_title(title, fontsize=12)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=9)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    axes[0, 0].axhline(math.degrees(TOLERANCE), color="#b71c1c", linestyle=":", linewidth=1, label="0.001 rad analysis tolerance")
    axes[0, 0].legend(fontsize=8)
    axes[1, 0].set_ylim(0, result["duration_s"]+2.)
    fig.suptitle("Synthetic independent rotors | same initial equilibrium, load and gains within each case\n"
                 "Uncalibrated fixture; 24 s observation includes transfer; no robot precision claim", fontsize=15)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def make_report(result):
    lines = ["# 离线精度机制边界比较", "", "所有数字来自未标定的独立转子合成模型；没有机器人连接，也不证明真实精度改善。", "",
             "比较复用现有 `UpperPrecision`：PD 保持原命令，另两法先做力矩连续的承重迁移，再显式恢复原目标。",
             "每个场景三法的初始状态、实际负载、Kp/Kd、目标和 24 秒观察时限完全一致。初始目标由 `q0 + load(q0)/Kp` 确定，确保 PD 从静力平衡开始。不同负载场景的目标相应变化，不能当成跨负载固定目标比较。", "",
             "该试验比较已有误差的消除能力；PD 的初始平衡本来就有负载/Kp 对应的误差。它没有测试新目标指令的轨迹响应。", "",
             "| 场景 | 方法 | 末误差 ° | 超调 ° | 最终稳定确认 s | 状态 | FF/残差触顶 s |",
             "|---|---|---:|---:|---:|---|---:|"]
    for row in result["runs"]:
        m = row["metrics"]
        settling = "—" if m["settling_confirmed_s"] is None else f'{m["settling_confirmed_s"]:.2f}'
        sat = m["saturation_duration_s"]
        lines.append(f'| {row["scenario"]} | {row["method"]} | {m["terminal_error_deg"]:.5f} | '
                     f'{math.degrees(m["peak_overshoot_rad"]):.5f} | {settling} | {row["status"]} | '
                     f'{sat["feedforward_cap"]:.2f}/{sat["residual_cap"]:.2f} |')
    lines.extend(["", "判据与解释：", "",
        "- `settled` 要求位置误差 ≤0.001 rad、速度 ≤0.03 rad/s、位置参考已到目标，并且最终连续窗口至少 0.5 s；临时越过目标不算。表中时间包含承重迁移。",
        "- `not_settled` 是观察窗口内未满足该判据，`reference_pending` 是参考尚未到目标，`faulted` 是提前终止。故障行的末误差只对应故障时刻，不能与完整 24 s 行视为同一终点。",
        "- FF/残差触顶时间按 10 ms 样本计数；它们可能重叠，并非电机的真实饱和时间。理想总力矩峰值、参考到达时间、残差更新计数和故障文字保存在 JSON。",
        "- 模型的恒定偏差可被初始冻结偏差抵消；姿态相关偏差需要后续补偿。有界残差只能在容量、FF 上限、共享变化率和学习门条件允许时减少误差。",
        "- `load_slope_capacity` 将 +20% 负载与更陡姿态斜率组合，目标需要总残差 1.12 Nm，既有 0.75 Nm 容量不足；此组合不能独立归因质量与 COM。`ff_capacity` 的目标支撑需求 3.5 Nm，既有 FF 上限为 3 Nm。它们用来解释残余误差，不是调大硬件限制的建议。",
        "- 10/50/120 ms 全是人工调度时间。积分步长固定 10 ms；延迟期间继续以最后命令推进植物。120 ms 故障后立即结束，不模拟安全停止，也不自动重试。PD 行的该故障来自统一监测护栏；补偿行由真实 UpperPrecision 拒绝。", "",
        "参数出处与假设：", "",
        "- 复用 `tools/validate_upper_precision_plant.py` 的对称双转子和半隐式 Euler：惯量 0.2 kg·m²，阻尼 6 Nm·s/rad，Kp=40，Kd=1，步长 10 ms；上限和残差 Ki=20 也取自原合成验证。",
        "- 此网格沿用通用候选的更新时间护栏 100 ms、FF 上限 3 Nm；当前现场策略的护栏为 50 ms、FF 上限 4 Nm。50 ms 场景只比较离散更新影响，不证明现场时序保护已通过，也不能与下面历史 4 Nm 单独案例混用。",
        "- 新网格只改变手选的重力尺度、线性姿态斜率、粘性/干摩擦和人工调度间隔；逐场景选择理由保存在 JSON。尺度不是已测质量，斜率不是已标定 COM。",
        "- 干摩擦采用离散冲量投影，零速可静止；没有实测摩擦、耦合惯性、接触、碰撞、间隙、温漂、执行器电气限制、传感噪声或网络协议。",
        "- 所有场景给定相同静止初态和完美初始承重估计；这有利于补偿方法，不代表现场准入历史已经合格。保持/学习许可只由离线脚本显式授予。",
        "- 文件中所有限制、增益和误差门槛都是合成机制检验参数，不能直接当成真机整定建议。", ""])
    audit = result.get("historical_high_pose_audit")
    if audit:
        high = audit["data"]["high_pose_audit"]
        lines.extend(["历史高姿态审计：", "",
            "另见同批 `model_audit/summary.json`。该审计用原完整姿态和项目 Pinocchio 模型复核 2026-10-20 的 4 Nm / 24 s 未完成记录；它与本文件的独立转子网格分开。",
            f'- 合成目标为 {high["synthetic_nominal_deg"]:.6f}°；目标处重力加 0.2 Nm 合成负载需 {high["zero_error_required_ff_nm"]:.9f} Nm。',
            f'- 在目标误差恰为 0.01 rad 的边缘，需求 {high["tolerance_edge_required_total_nm"]:.9f} Nm，大于 4 + 40×0.01 = 4.4 Nm，缺口仅 {high["tolerance_edge_deficit_nm"]:.9f} Nm。',
            f'- 算得受限稳态误差 {high["equilibrium_error_rad"]:.12f} rad；记录末误差 {high["recorded_end_error_rad"]:.12f} rad 已很接近，因此延长同一模型运行不能消除静态缺口。',
            f'- 但稳态仅比门槛大 {high["boundary_margin_rad"]:.9f} rad。这个合成“未达标”非常临界，不可夸大为实机控制失效，也不是建议提高硬件力矩上限。', ""])
    lines.extend(["故障明细：", ""])
    lines.extend(f'- {r["scenario"]}/{r["method"]} @ {r["simulated_until_s"]:.2f} s: {r["fault"]}'
                 for r in result["runs"] if r["fault"])
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-audit", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {name: args.output_dir/name for name in ("summary.json", "summary.md", "comparison.png")}
    if any(p.exists() for p in outputs.values()):
        raise SystemExit("Refusing to overwrite an existing analysis artifact; choose a fresh output directory.")
    grid = scenarios()
    runs = [run_case(case, method) for case in grid for method in METHODS]
    result = dict(schema_version=1, kind="synthetic_precision_envelope", duration_s=24.,
        model_calibrated=False, hardware_precision_verified=False, execution_allowed=False,
        robot_connections_opened=0, controller="src/g1_move/upper_precision.py:UpperPrecision",
        plant_source="tools/validate_upper_precision_plant.py (same equations/parameters; extended scheduling and friction)",
        plant=dict(independent_rotors=True, integrator="semi-implicit Euler", dt_s=DT, inertia_kg_m2=INERTIA,
                   dry_friction="discrete Coulomb impulse projection", coupled_dynamics=False),
        assumptions=dict(kp=KP, kd=KD, residual_ki_nm_rad_s=20., limits=_limits()[LEFT],
                         limits_provenance="Existing invented-rotor fixture, not deployed hardware configuration",
                         max_update_interval_s=MAX_DT,
                         onsite_policy_distinction="This grid: 100 ms / 3 Nm. Existing reviewed field policy: 50 ms / 4 Nm; not validated by this analysis.",
                         timing="Synthetic command-update intervals; no transport, measured timing, or inferred model gain",
                         initial_equilibrium="target = q0 + actual_load(q0)/Kp; same state/load/target/gains across methods",
                         metrics_joint=LEFT, other_selected_joint="symmetric mirrored fixture; symmetry audited",
                         analysis_tolerance_rad=TOLERANCE, settle_window_s=SETTLE_S),
        scenarios=[asdict(case) for case in grid], runs=runs)
    if args.model_audit:
        result["historical_high_pose_audit"] = dict(source_path=str(args.model_audit.resolve()),
                                                   data=json.loads(args.model_audit.read_text()))
    result["counts"] = {method: {status: sum(r["method"] == method and r["status"] == status for r in runs)
                       for status in ("settled", "not_settled", "reference_pending", "faulted")} for method in METHODS}
    outputs["summary.json"].write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    outputs["summary.md"].write_text(make_report(result))
    make_plot(result, outputs["comparison.png"])
    print(json.dumps(dict(counts=result["counts"], outputs={k: str(v) for k, v in outputs.items()}), ensure_ascii=False))


if __name__ == "__main__":
    main()
