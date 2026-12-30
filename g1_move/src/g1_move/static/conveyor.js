"use strict";

let token = "";
let lastState = null;
let busy = false;
let diagnosticSamples = [];
let diagnosticSignature = "";
let algorithmPacket = null;
let algorithmGeneration = null;
let algorithmRevision = 0;
let algorithmError = "";
let sensorView = "algorithm";
let sensorConnected = true;
const cloudView = {yaw: -.8, pitch: .55, zoom: 1, center: [0, 0, 0], radius: 1, needsFit: true, frameKey: null};
const diagnosticRows = new Map();
const $ = (id) => document.getElementById(id);
const observationSides = {left: "机器人左端", right: "机器人右端", robot_left: "机器人左端", robot_right: "机器人右端", scan: "左右搜索"};
const fmt = (value, digits = 2) => typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "—";
const pct = (value) => typeof value === "number" && Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : "—";
const pick = (object, ...keys) => {
  for (const key of keys) if (object && object[key] !== undefined && object[key] !== null) return object[key];
  return null;
};
const completion = (summary, state) => {
  const direct = pick(summary, "completion_fraction", "completed_fraction");
  if (direct !== null) return direct;
  const planned = summary?.planned_duration_s;
  return typeof planned === "number" && planned > 0 && typeof state?.time_s === "number" ? Math.min(1, Math.max(0, state.time_s / planned)) : null;
};

async function get(path) {
  const response = await fetch(path, {cache: "no-store"});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
  return data;
}

async function post(path, payload) {
  const response = await fetch(path, {
    method: "POST", cache: "no-store",
    headers: {"Content-Type": "application/json", "X-Control-Token": token},
    body: JSON.stringify(payload)
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
  return data;
}

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = !message;
}

async function action(name, config) {
  if (busy) return;
  if (name === "approve_tracking" && networkGraspState(lastState).blocked) {
    showError("抓取网络候选尚未就绪，请查看相机卡中的生成与筛选状态。");
    return;
  }
  if (["start", "step"].includes(name) && planningNetworkGrasp(lastState)) {
    showError("正在生成并筛选网络抓取候选，仿真时间暂停；完成后仍需批准第二步。");
    return;
  }
  if (["start", "step"].includes(name) && needsApproval(lastState)) {
    showError("相机已确认目标，请使用“批准抓取”按钮。");
    return;
  }
  busy = true;
  showError("");
  try {
    const state = await post("/api/command", {action: name, ...(config ? {config} : {})});
    update(state);
    if (name === "reset" || name === "configure") syncForm(state.config || {});
  } catch (error) {
    showError(error.message);
  } finally {
    busy = false;
  }
}

function syncForm(config) {
  const form = $("config-form");
  for (const element of form.elements) {
    if (element.name && config[element.name] !== undefined) element.value = String(config[element.name]);
  }
  if (config.belt_speed_m_s !== undefined) {
    form.belt_speed_cm_s.value = Number.isFinite(config.belt_speed_m_s)
      ? String(Number((config.belt_speed_m_s * 100).toFixed(6))) : "";
  }
  form.motion_speed_scale.value = String(config.motion_speed_scale ?? 1);
  form.grasp_backend.value = config.grasp_backend ?? "geometric";
  form.spawn_mode.value = config.spawn_mode ?? "random_left";
  form.sensor_profile.value = config.sensor_profile ?? "stereo_mild";
  updateSpawnBounds();
}

function configFromForm() {
  const form = $("config-form");
  return {
    mode: form.mode.value, profile: form.profile.value, grasp_backend: form.grasp_backend.value,
    cube_color: form.cube_color.value,
    motion_speed_scale: Number(form.motion_speed_scale.value),
    grasp_tcp_height_m: Number(form.grasp_tcp_height_m.value),
    shoulder_gap_m: Number(form.shoulder_gap_m.value),
    column_raise_m: Number(form.column_raise_m.value),
    belt_height_offset_m: Number(form.belt_height_offset_m.value),
    belt_speed_m_s: form.belt_speed_cm_s.valueAsNumber / 100,
    lane_offset_m: Number(form.lane_offset_m.value),
    direction: Number(form.direction.value),
    observation_side: form.observation_side.value,
    automatic_spawn: form.automatic_spawn.value === "true",
    spawn_mode: form.spawn_mode.value,
    sensor_profile: form.sensor_profile.value,
    arrival_delay_s: Number(form.arrival_delay_s.value),
    occlusion_prediction_max_s: Number(form.occlusion_prediction_max_s.value)
  };
}

function updateSpawnBounds() {
  const random = $("spawn_mode").value === "random_left";
  $("lane_offset_m").min = random ? "-0.03" : "-0.075";
  $("lane_offset_m").max = random ? "0.03" : "0.075";
}

function statusLabel(status) {
  return ({ready: "就绪", running: "运行中", awaiting_grasp: "等待网络候选", awaiting_approval: "等待批准第二步", blocked: "已阻断", finished: "已结束"})[status] || status || "模型准备中";
}

function updateClosureGate(state) {
  const sample = state.capture?.closure_gate;
  const value = (v, scale = 1, digits = 1) => Number.isFinite(v) ? fmt(v * scale, digits) : "—";
  $("closure-gate-position").textContent = sample ? `${value(sample.position_error_m, 1000)} / ${value(sample.position_threshold_m, 1000)} mm` : "—";
  $("closure-gate-angle").textContent = sample ? `${value(sample.orientation_error_deg)} / ${value(sample.orientation_threshold_deg)}°` : "—";
  $("closure-gate-speed").textContent = sample ? `${value(sample.control_relative_speed_m_s, 1000)} / ${value(sample.control_relative_speed_threshold_m_s, 1000)} mm/s` : "—";
  $("closure-gate-duration").textContent = sample ? `${value(sample.continuous_alignment_s, 1000, 0)} / ${value(sample.alignment_hold_s, 1000, 0)} ms` : "—";
  const visual = sample?.relative_speed_source === "visual_track_minus_tcp_velocity";
  $("closure-gate-speed-label").textContent = visual ? "控制相对速度（视觉 / TCP）" : "控制相对速度 / 上限";
  if (!sample) {
    $("closure-gate-sample").textContent = "尚无闭手门槛采样；未用当前姿态或接触速度补算。";
    $("closure-gate-reason").textContent = "等待跟踪阶段的实际检查。";
    return;
  }
  const historical = sample.current_sample !== true || state.playback !== "playing"
    || state.status !== "running" || !["tracking", "closing"].includes(state.stage)
    || state.approval?.approved !== true || state.capture?.captured === true;
  const sources = {visual: "视觉跟踪", reacquired_visual: "重获视觉", prediction: "遮挡预测"};
  const source = visual ? sources[sample.control_source] || "视觉轨迹" : "接触物理反馈";
  $("closure-gate-sample").textContent = `${historical ? "历史最后采样" : "本步检查"} · 仿真 t=${value(sample.sample_time_s, 1, 2)} s · 距当前 ${value(sample.age_s, 1, 2)} s · ${source}。${historical ? "仅供诊断，当前不可据此执行闭手。" : "仅记录已执行的门槛检查，不授予运动许可。"}`;
  const reasons = {position_error: "位置误差超限", orientation_error: "姿态误差超限",
    control_relative_speed: "控制相对速度超限", alignment_duration: "连续对准时间不足",
    reopening_before_retry: "等待手指重新张开", invalid_position_error: "位置数据无效",
    invalid_orientation_error: "姿态数据无效", invalid_control_relative_speed: "控制速度数据无效"};
  const unmet = (sample.unmet_reasons || []).map(reason => reasons[reason] || reason);
  $("closure-gate-reason").textContent = sample.requested_close
    ? `${historical ? "该采样时" : "本步"}已请求闭合；继续闭合仍受接触、失准和碰撞约束。`
    : `${historical ? "该采样时未闭手" : "仍未闭手"}：${unmet.length ? unmet.join("；") : "门槛记录未给出闭合请求"}。`;
}

function needsApproval(state) {
  return state?.stage === "awaiting_approval" || state?.status === "awaiting_approval" || state?.approval?.pending === true;
}

function planningNetworkGrasp(state) {
  return state?.stage === "planning_grasp" || state?.status === "awaiting_grasp";
}

function networkGraspState(state) {
  const report = state?.network_grasp;
  const backend = state?.config?.grasp_backend ?? report?.backend ?? "geometric";
  const required = ["anygrasp", "graspnet"].includes(backend) || report?.enabled === true;
  const consistent = report?.backend === backend;
  const ready = report?.enabled === true && consistent && report.status === "ready";
  const labels = {geometric: "几何参考", anygrasp: "AnyGrasp", graspnet: "GraspNet"};
  const status = required && (!report || !consistent || report.enabled !== true && report.status !== "disabled") ? "unavailable" : report?.status ?? "disabled";
  return {report: report || {}, backend, label: labels[backend] || backend, required,
    blocked: required && !ready, ready, status};
}

function updateNetworkGrasp(state) {
  const network = networkGraspState(state), report = network.status === "unavailable" ? {} : network.report;
  const labels = {pending: "等待推理", running: "正在推理与筛选", ready: "候选已就绪",
    rejected: "候选未通过", error: "推理失败", disabled: "未启用网络", unavailable: "等待后端状态"};
  const status = network.required && network.status === "disabled" ? "网络未启用" : labels[network.status] || "状态未确认";
  $("network-grasp").dataset.status = network.status;
  $("network-grasp-status").textContent = status;
  $("network-grasp-backend").textContent = network.label;
  $("network-grasp-message").textContent = network.status === "unavailable" ?
    "尚未收到与已应用来源一致的网络状态，第二步批准保持关闭。" : report.message ||
    (network.required ? network.ready ? "候选已通过当前筛选，仍需视觉确认与人工批准。" : "等待有效网络候选，第二步批准保持关闭。" : "本回合使用几何参考，不运行抓取网络。");
  $("network-grasp-readings").hidden = !network.required;
  $("network-grasp-capture").textContent = Number.isFinite(report.capture_time_s) ? `${fmt(report.capture_time_s, 3)} s` : "—";
  $("network-grasp-inference").textContent = Number.isFinite(report.inference_s) ? `${fmt(report.inference_s, 3)} s` : "—";
  const count = Number.isInteger(report.candidate_count) && report.candidate_count >= 0 ? report.candidate_count : "—";
  const selected = report.selected_candidate_id;
  $("network-grasp-candidates").textContent = `${count} / ${typeof selected === "string" || typeof selected === "number" && Number.isFinite(selected) ? selected : "—"}`;
  $("network-grasp-boundary").textContent = network.required ?
    "仅仿真：实际运行网络，输入来自仿真 RGB-D。候选就绪不代表已抓稳；抓取和抬升仍需通过后续运动、接触与保持检查。" :
    "仅仿真：当前为几何参考流程。抓取和抬升仍需通过后续运动、接触与保持检查。";
}

function usesOcclusionPrediction(state) {
  return state.perception_gate?.source === "prediction" || state.occlusion_prediction?.active === true;
}

function predictionReasonLabel(reason) {
  return ({not_requested: "尚未进入遮挡预测", visual_tracking: "实际视觉观测有效", camera_fault: "相机故障，预测已停止", expected_self_occlusion_prediction: "预期手部遮挡，使用有限时域预测", reacquired_visual_track: "重新检测已与原轨迹匹配",
    prediction_timeout: "预测时长已达到上限", prediction_uncertain: "预测误差估计超过上限", not_final_approach: "尚未进入允许预测的接近末段",
    unexpected_visual_loss: "失视不符合预期手部遮挡", stale_camera_frame: "相机帧已过期", target_out_of_view: "目标已离开相机视野",
    visual_recovery_timeout: "重新观察超时，回合已结束", visual_recovery_mismatch: "重新观察的目标与原轨迹不匹配，继续停止跟随", target_tracking_timeout: "目标跟踪超时，回合已结束",
    contact_lost: "抓持接触丢失，抬升已停止", hand_feedback_fault: "手部反馈故障，动作已停止", contact_hold_incomplete: "未达到稳定抬升条件，回合已结束", lifted_contact: "已完成接触抬升",
    reacquisition_mismatch: "重新检测的目标与原轨迹不一致", occlusion_reference_mismatch: "同帧遮挡证据对应的预测目标与当前轨迹不一致", missing_velocity_history: "缺少有效速度历史", post_contact_prediction_forbidden: "建立接触后禁止继续预测跟随"})[reason] || reason || "未报告";
}

function updateMotionLimits(state) {
  const timing = state.playback_timing || {};
  const firstRate = timing.first_step_rate ?? 5, otherRate = timing.other_stage_rate ?? 1;
  $("playback-speed-note").textContent = `第一步播放 ${firstRate}×；等待来料与第二步播放 ${otherRate}×。播放倍率与控制限速独立，仿真步长保持 ${fmt(timing.simulation_step_s ?? .01, 2)} s；实际播放速度受计算负载影响。`;
  const limits = state.limits || {};
  const scale = state.config?.motion_speed_scale ?? limits.motion_speed_scale ?? 1;
  const waistScale = Number.isFinite(state.config?.waist_speed_scale) ? state.config.waist_speed_scale : 1;
  const arm = Number.isFinite(limits.arm_speed_rad_s) ? limits.arm_speed_rad_s : .15 * scale;
  const waist = Number.isFinite(limits.waist_speed_rad_s) ? limits.waist_speed_rad_s : .075 * scale * waistScale;
  for (const option of $("motion_speed_scale").options) {
    const tier = Number(option.value);
    option.textContent = `档位 ${tier} · 臂 ${fmt(.15 * tier, 3)} / 腰 ${fmt(.075 * tier * waistScale, 3)} rad/s`;
  }
  const preparationArm = Number.isFinite(limits.preparation_arm_speed_rad_s) ? limits.preparation_arm_speed_rad_s : .75;
  const preparation = state.preparation || {};
  const preparationDuration = Number.isFinite(preparation.duration_s) ? preparation.duration_s : 8.69;
  const secondStep = `臂 ${fmt(arm, 3)} / 腰 ${fmt(waist, 3)} rad/s`;
  $("motion-speed-note").textContent = `档位设置转腰观察的腰部限速及第二步跟踪、抬升的关节限速，应用参数并重置后生效，并取消已有批准。第一步示教臂速 ${fmt(preparationArm, 3)} rad/s，轨迹时长约 ${fmt(preparationDuration, 2)} 仿真秒。动画播放独立为第一步 ${firstRate}×、第二步 ${otherRate}×。`;
  $("motion-speed-applied").textContent = `已应用关节限速：档位 ${scale} · ${secondStep} · 腰部单独 ${waistScale}×`;
  $("motion-speed-stage").textContent = ["natural", "preparing"].includes(state.stage) ?
    `当前第一步：臂 ${fmt(preparationArm, 3)} rad/s，腰固定。` : needsApproval(state) ?
    "相机已确认目标，当前暂停等待抓取批准。" : state.stage === "orienting" ?
    `当前转腰观察：腰部限速 ${fmt(limits.observation_waist_speed_rad_s ?? waist, 3)} rad/s。` : `当前第二步关节限速：${secondStep}。`;
}

function collisionExplanation(collision) {
  const world = (collision.motion_world_collisions ?? collision.world_collisions ?? []).map(hit => `${hit.link || "机器人"} ↔ ${hit.obstacle}，包络穿透 ${fmt(hit.penetration_m * 1000, 1)} mm`);
  const self = (collision.new_or_worsened_self_collisions || []).map(hit => `${(hit.links || []).join(" ↔ ")}，新增或加重穿透 ${fmt(hit.penetration_m * 1000, 1)} mm`);
  const object = (collision.held_object_collisions || []).map(hit => `方块 ↔ ${hit.obstacle}，穿透 ${fmt(hit.penetration_m * 1000, 1)} mm`);
  const mesh = (collision.mesh_blocking_collisions || []).map(hit => {
    const pair = `${hit.hand || "手部"} ↔ ${hit.obstacle || "环境"}`;
    return Number.isFinite(hit.minimum_distance_m) && !hit.error ?
      `${pair}，网格间隙 ${fmt(hit.minimum_distance_m * 1000, 1)} mm（最小保留间隙 2 mm）` :
      `${pair}，网格复核失败${hit.error || hit.reason ? `：${hit.error || hit.reason}` : ""}`;
  });
  return [...mesh, ...world, ...self, ...object].slice(0, 3).join("；");
}

function updateRunReason(state) {
  const waiting = needsApproval(state), blocked = state.status === "blocked";
  const network = networkGraspState(state);
  const planning = planningNetworkGrasp(state);
  const phaseOne = ["natural", "preparing", "orienting"].includes(state.stage);
  const side = state.config?.direction === -1 ? "机器人右端" : "机器人左端";
  const direction = state.config?.direction === -1 ? "右 → 左" : "左 → 右";
  const callout = $("run-reason");
  callout.className = `run-reason ${blocked ? "danger" : waiting || planning ? "warning" : "info"}`;
  $("approve-tracking").hidden = !waiting || blocked;
  $("approve-tracking").disabled = !waiting || blocked || network.blocked || (state.vision && state.vision.track_confirmed !== true);
  $("cube-state").textContent = state.cube_visible === false || phaseOne ? "未出场 · 第一步仅执行示教准备" : waiting ? `${side}静止等待 · 批准后${direction}` : `已出场 · 机器人自身${direction}`;
  if (state.environment) $("cube-state").textContent = state.environment.spawned ?
    `环境已投放 · ${observationSides[state.environment.entry_side] || "来料端未知"}` : "环境尚未投放";
  if (blocked) {
    const reason = collisionExplanation(state.collision || {}) || state.block_reason || "本步未通过运动约束检查";
    $("reason-title").textContent = "已停止：下一步动作提案被拒绝";
    $("reason-detail").textContent = `${reason}。机器人保留上一已接受姿态；请查看事件详情，调整参数后重置。`;
  } else if (planning) {
    $("reason-title").textContent = "生成并筛选网络抓取候选";
    $("reason-detail").textContent = `相机已确认目标，${network.label} 正在准备候选。仿真时间暂停，后台继续推理与筛选；完成后仍需你批准第二步，不会自动开始抓取。`;
  } else if (waiting && network.blocked) {
    $("reason-title").textContent = `${network.label} 候选尚未就绪，第二步批准关闭`;
    $("reason-detail").textContent = "视觉确认与网络候选是两个独立条件。请查看相机卡内的推理和筛选状态；网络失败不会自动切换为几何抓取。";
  } else if (waiting) {
    $("reason-title").textContent = state.vision ? "相机已确认目标，等待你批准抓取" : "第一步已完成，等待你批准第二步";
    $("reason-detail").textContent = state.vision ? "机器人相机已检测并确认物体轨迹，画面与环境现已暂停。核对相机窗口后批准一次，第二步会连续跟踪、抓取并抬升 5 cm，无需再次批准。" : `前任示教末点已到位。方块在${side}静止等待；批准一次后连续跟踪、抓取并抬升 5 cm，无需再次批准。左右以机器人自身为准。`;
  } else if (phaseOne) {
    $("reason-title").textContent = state.stage === "orienting" ? "第一步进行中：转腰观察来料端" : "第一步：前任示教预抓取";
    $("reason-detail").textContent = state.vision ? "执行事先设定的准备动作与观察策略。此时环境可独立出现物体；准备到位后继续观察，相机确认目标才开放抓取批准。" : "此阶段方块尚不出场。左臂到达示教末点后，系统会停下并等待你批准第二步。";
  } else if (state.status === "finished") {
    $("reason-title").textContent = `本回合已结束：${taskOutcome(state.task_outcome || state.terminal_reason)}`;
    $("reason-detail").textContent = "可查看本回合的误差、限幅与碰撞记录。重新开始需重置，并再次批准第二步。";
  } else {
    const awaitingVision = state.perception_gate?.motion_allowed === false;
    const predicting = usesOcclusionPrediction(state), reobserving = state.occlusion_prediction?.reobserving === true;
    const contactFeedback = state.perception_gate?.source === "contact_feedback";
    $("reason-title").textContent = state.playback !== "playing" ? predicting ? "当前已暂停：预测跟随暂停" : "当前已暂停" : awaitingVision ? reobserving ? "预测跟随已停止：等待重新观察" : state.stage === "vision_lost" ? "视觉已丢失：暂停目标跟踪" : "正在观察：等待视觉确认目标" : contactFeedback ? "第二步：接触反馈保持与抬升" : predicting ? "预期手部遮挡：有限预测跟随" : state.perception_gate?.source === "reacquired_visual" ? "已重新检测：恢复视觉跟踪" : "视觉已确认：跟踪与抓取尝试";
    $("reason-detail").textContent = awaitingVision ? `${reobserving ? `${predictionReasonLabel(state.occlusion_prediction?.reason)}。` : ""}当前没有可供规划使用的有效视觉轨迹。相机继续观测，目标跟踪和抓取保持关闭；${state.approval?.approved ? "这仍是已批准的第二步，重新确认同一目标后自动继续，无需再次批准。" : "观察搜索动作按预设策略进行。"}` : contactFeedback ?
      "已建立抓持，按手部接触反馈保持并抬升 5 cm；持续检查接触和滑移。这是同一次批准的第二步，当前相机可以未检测到目标。" : predicting ?
      "当前目标位置来自最后确认实测轨迹的短时预测，不代表相机仍检测到目标。仅在接近末段且符合预期手部遮挡时有限跟随；超过时长或误差上限即停止并重新观察。" : state.hand_physics?.enabled === true ?
      "腰臂在运动与碰撞约束内协同；手部按六通道命令闭合，检查接触与相对运动，再尝试抬升。" :
      "腰臂在运动与碰撞约束内协同，尽量减小朝向和末端误差；满足几何捕获判据后才进入模拟抬升。";
  }
}

function updatePerception(state) {
  const vision = state.vision || {}, gate = state.perception_gate || {};
  const prediction = state.occlusion_prediction, predicting = usesOcclusionPrediction(state);
  const predictionStopped = prediction && !prediction.active && (prediction.reobserving === true || ["prediction_timeout", "prediction_uncertain", "unexpected_visual_loss", "stale_camera_frame", "target_out_of_view", "reacquisition_mismatch", "occlusion_reference_mismatch", "post_contact_prediction_forbidden"].includes(prediction.reason));
  const observation = state.observation || {}, environment = state.environment || {};
  const labels = {not_sampled: "等待首帧", not_detected: "尚未检测", searching: "搜索中", waiting: "等待采样", unseen: "尚未检测", detected: "已检测", tentative: "等待轨迹确认", confirming: "连续观测确认中", confirmed: "轨迹已确认", tracking: "视觉跟踪中", lost: "目标丢失", stale: "观测已过期", disabled: "未启用", camera_fault: "相机故障"};
  labels.camera_fault = "相机采集失败";
  $("vision-status").textContent = predicting ? "预测跟随 · 非当前实测" : labels[vision.status] || vision.status || "等待相机";
  $("vision-status").classList.toggle("predicting", predicting);
  $("observation-state").textContent = `${observationSides[observation.side ?? state.config?.observation_side] || "—"}${Number.isFinite(observation.waist_target_rad) ? ` · 目标腰角 ${fmt(observation.waist_target_rad * 180 / Math.PI, 1)}°` : ""}${observation.collision_limited ? " · 已按碰撞约束限角" : ""}`;
  $("vision-detection").textContent = `${vision.detected ? "已检测" : "未检测"} / ${vision.track_confirmed ? "已确认" : "未确认"}`;
  $("vision-age").textContent = Number.isFinite(vision.observation_age_s) ? `${fmt(vision.observation_age_s, 3)} s` : "—";
  const vector = value => Array.isArray(value) ? value.map(v => fmt(v, 3)).join(" / ") : "—";
  $("vision-position").textContent = vector(vision.position_m);
  $("vision-velocity").textContent = vector(vision.velocity_m_s);
  const reasons = {preparation_not_complete: "预动作与转腰观察尚未完成", no_confirmed_visual_observation: "等待相机检测并连续确认目标", camera_confirmed_awaiting_approval: "相机已确认目标，等待批准抓取", confirmed_visual_track: "视觉轨迹有效且已批准抓取", visual_observation_missing_or_stale: "视觉观测丢失或已过期", camera_fault: "相机故障，停止目标跟踪", awaiting_visual_detection: "等待相机检测目标", awaiting_track_confirmation: "等待连续观测确认轨迹", vision_stale: "视觉观测已过期", vision_lost: "目标离开相机观测", awaiting_approval: "等待用户批准", preparation: "正在执行预动作", preparing: "正在执行预动作", observation_not_ready: "正在转腰观察", tracking: "有效视觉轨迹", confirmed: "有效视觉轨迹"};
  reasons.expected_self_occlusion_prediction = "预期手部遮挡，当前按预测跟随";
  reasons.reacquired_visual_track = "重新检测的视觉轨迹有效";
  reasons.contact_feedback_grasp = "已建立抓持，按手部反馈保持并抬升";
  reasons.awaiting_network_grasp = reasons.network_grasp_pending = reasons.planning_grasp = reasons.network_candidate_preparation = "正在生成并筛选网络抓取候选，仿真时间暂停";
  $("perception-gate").textContent = `${gate.motion_allowed ? gate.source === "contact_feedback" ? "接触反馈控制已开启" : predicting ? "预测跟随已开启" : "目标跟踪已开启" : "目标跟踪关闭"}：${reasons[gate.reason] || predictionReasonLabel(gate.reason)}`;
  $("perception-gate").classList.toggle("allowed", gate.motion_allowed === true && !predicting);
  $("perception-gate").classList.toggle("predicting", gate.motion_allowed === true && predicting);
  $("occlusion-prediction").hidden = !prediction && !predicting;
  $("occlusion-prediction").classList.toggle("active", prediction?.active === true && gate.motion_allowed === true);
  $("prediction-status").textContent = predicting ? gate.motion_allowed ? "有限预测跟随（非当前实测）" : "预测跟随已停止" : gate.source === "reacquired_visual" ? "已重新观察 · 恢复实测视觉" : predictionStopped ? `预测跟随已停止${prediction.reobserving ? " · 等待重新观察" : ""}` : "预测未启用";
  $("prediction-time").textContent = `${fmt(prediction?.elapsed_s, 3)} / ${fmt(prediction?.max_horizon_s, 3)} s`;
  $("prediction-uncertainty").textContent = `${fmt(Number.isFinite(prediction?.uncertainty_m) ? prediction.uncertainty_m * 1000 : null, 1)} / ${fmt(Number.isFinite(prediction?.max_uncertainty_m) ? prediction.max_uncertainty_m * 1000 : null, 1)} mm`;
  $("prediction-position").textContent = vector(prediction?.position_m);
  $("prediction-reason").textContent = `${predictionStopped ? "停止原因" : "状态原因"}：${predictionReasonLabel(prediction?.reason)}`;
  $("environment-state").textContent = `环境时钟 ${fmt(environment.clock_s, 2)} s · ${environment.spawned ? "已投放" : "未投放"} · 来料端 ${observationSides[environment.entry_side] || "—"} · 出现时刻 ${fmt(environment.spawn_time_s, 2)} s。此信息仅用于核对实验，规划目标来自上方视觉观测。`;
  $("spawn-object").disabled = environment.spawned === true || ["blocked", "finished"].includes(state.status);
}

function taskOutcome(value) {
  return ({lifted_proxy: "已模拟抬升", grasped_proxy: "已几何捕获", lifted_contact: "已完成接触抬升", grasped_contact: "已建立抓持接触", contact_lost: "抓持接触丢失", slip_detected: "检测到滑移", target_lost: "目标已离开", missed: "未捕获",
    awaiting_approval: "待批准", blocked: "动作阻断", hand_feedback_fault: "手部反馈故障", contact_hold_incomplete: "未达到稳定抬升条件", time_limit: "达到时限", time_cap: "达到时限", visual_recovery_timeout: "重新观察超时", visual_recovery_mismatch: "重新观察目标不匹配", target_tracking_timeout: "目标跟踪超时", finished: "回合结束"})[value] || value || "未完成";
}

function makeCell(row, text, className = "") {
  const cell = document.createElement("td");
  cell.textContent = text;
  if (className) cell.className = className;
  row.appendChild(cell);
}

function updateComparison(comparison) {
  const box = $("comparison");
  const status = comparison?.status || "idle";
  $("compare-state").textContent = ({idle: "未运行", running: `计算中 ${pct(comparison.progress)}`, awaiting_approval: "等待批准对照第二步", saving: "保存报告中", complete: "计算完成", error: "计算失败"})[status] || status;
  const waiting = status === "awaiting_approval";
  $("compare").disabled = ["running", "saving", "awaiting_approval"].includes(status);
  $("comparison-approval").hidden = !waiting;
  $("approve-comparison").hidden = !waiting;
  $("approve-comparison").disabled = !waiting;
  const results = comparison?.results || [];
  if (status === "error") {
    box.className = "comparison-empty";
    box.textContent = `对照失败：${comparison.error || "未知错误"}`;
    return;
  }
  if (!results.length) {
    box.className = "comparison-empty";
    box.textContent = waiting ? "对照已到达视觉确认与批准关口；第二步尚未开始。" : status === "running" ? "正在计算已授权的对照阶段；当前场景保留独立状态。" : "点击“准备对照”，先计算两种跟踪策略的准备与视觉搜索。";
    return;
  }
  box.className = "comparison-results";
  const table = document.createElement("table");
  table.className = "compare-table";
  const head = document.createElement("thead");
  const header = document.createElement("tr");
  ["模式", "结果", "示教到位", "捕获状态", "物体抬升", "跟踪时间", "跟踪 RMS", "饱和", "新增阻断"].forEach((label) => {
    const th = document.createElement("th"); th.textContent = label; header.appendChild(th);
  });
  head.appendChild(header); table.appendChild(head);
  const body = document.createElement("tbody");
  for (const result of results) {
    const final = result.final_state || {};
    const summary = result.summary || final.summary || {};
    const row = document.createElement("tr");
    makeCell(row, result.mode === "fixed" ? "固定腰部" : "腰臂协同");
    makeCell(row, taskOutcome(result.outcome), final.status === "blocked" ? "blocked" : "");
    makeCell(row, final.preparation?.target_reached ? "是" : "否");
    makeCell(row, final.capture?.captured ? final.hand_physics?.enabled === true || final.contact_dynamics_enabled === true ? "是（接触仿真）" : "是（代理）" : "否");
    makeCell(row, `${fmt((final.capture?.lift_height_m ?? 0) * 1000, 1)} mm`);
    makeCell(row, `${fmt(final.tracking_time_s, 2)} s`);
    makeCell(row, `${fmt(typeof summary.rms_position_error_m === "number" ? summary.rms_position_error_m * 1000 : null, 1)} mm`);
    makeCell(row, pct(summary.saturation_fraction));
    makeCell(row, (final.collision?.motion_blocked ?? final.collision?.passed === false) ? "有" : "无");
    body.appendChild(row);
  }
  table.appendChild(body);
  box.replaceChildren(table);
}

function drawDiagnosticChart(canvas, samples, series, positiveOnly) {
  const width = Math.max(250, Math.floor(canvas.getBoundingClientRect().width));
  const height = 180, ratio = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const context = canvas.getContext("2d");
  if (!context) return;
  context.scale(ratio, ratio);
  context.clearRect(0, 0, width, height);
  context.font = "12px system-ui";
  const points = samples.filter(row => Number.isFinite(row.time_s));
  if (!points.length) {
    context.fillStyle = "#a3b4b2";
    context.fillText("等待仿真采样", 16, 83);
    return;
  }
  const values = points.flatMap(row => series.map(line => Number.isFinite(row[line.key]) ? row[line.key] * line.scale : NaN)).filter(Number.isFinite);
  if (!values.length) return;
  let low = positiveOnly ? 0 : Math.min(0, ...values);
  let high = Math.max(positiveOnly ? 10 : 1, ...values);
  const span = Math.max(1, high - low);
  high += span * .1;
  if (!positiveOnly) low -= span * .1;
  const first = points[0].time_s, last = Math.max(first + .1, points[points.length - 1].time_s);
  const left = 43, right = width - 12, top = 12, bottom = height - 28;
  const x = time => left + (time - first) / (last - first) * (right - left);
  const y = value => bottom - (value - low) / (high - low) * (bottom - top);
  context.lineWidth = 1;
  for (let tick = 0; tick <= 3; tick++) {
    const value = low + (high - low) * tick / 3;
    context.strokeStyle = "#334448";
    context.beginPath(); context.moveTo(left, y(value)); context.lineTo(right, y(value)); context.stroke();
    context.fillStyle = "#a3b4b2";
    context.fillText(value.toFixed(high - low > 20 ? 0 : 1), 3, y(value) + 3);
  }
  context.fillText(`${first.toFixed(1)} s`, left, height - 7);
  context.textAlign = "right";
  context.fillText(`${last.toFixed(1)} s`, right, height - 7);
  context.textAlign = "left";
  for (const line of series) {
    context.strokeStyle = line.color;
    context.lineWidth = 2;
    context.setLineDash(line.dashed ? [5, 4] : []);
    context.beginPath();
    let started = false;
    for (const row of points) {
      if (!Number.isFinite(row[line.key])) { started = false; continue; }
      const xx = x(row.time_s), yy = y(row[line.key] * line.scale);
      if (started) context.lineTo(xx, yy); else context.moveTo(xx, yy);
      started = true;
    }
    context.stroke();
  }
  context.setLineDash([]);
}

function drawDiagnostics() {
  drawDiagnosticChart($("position-chart"), diagnosticSamples, [{key: "position_error_m", scale: 1000, color: "#b9ec86"}], true);
  drawDiagnosticChart($("waist-chart"), diagnosticSamples, [
    {key: "waist_angle_rad", scale: 180 / Math.PI, color: "#81c9c2"},
    {key: "waist_desired_angle_rad", scale: 180 / Math.PI, color: "#f0bd82", dashed: true}
  ], false);
}

function updateDiagnostics(diagnostics) {
  const samples = (Array.isArray(diagnostics.telemetry) ? diagnostics.telemetry : []).slice(-600);
  const signature = JSON.stringify(samples);
  if (signature !== diagnosticSignature) {
    diagnosticSignature = signature;
    diagnosticSamples = samples;
    $("telemetry-count").textContent = `${samples.length} 个采样点`;
    drawDiagnostics();
  }
  const events = (Array.isArray(diagnostics.events) ? diagnostics.events : []).slice(-120);
  const list = $("diagnostic-events");
  const followLatest = list.scrollHeight - list.scrollTop - list.clientHeight < 36;
  $("event-count").textContent = `最近 ${events.length} 条事件`;
  $("diagnostic-empty").hidden = events.length > 0;
  const keep = new Set();
  for (const event of events) {
    const key = String(event.id ?? `${event.time_s}-${event.code}`);
    keep.add(key);
    const signature = JSON.stringify(event);
    const existing = diagnosticRows.get(key);
    if (existing?.signature === signature) continue;
    const row = existing?.element || document.createElement("li");
    const expanded = row.querySelector("details")?.open || false;
    const level = ["warning", "warn"].includes(event.level) ? "warning" : ["error", "critical"].includes(event.level) ? "error" : "info";
    row.className = `diagnostic-event ${level}`;
    const heading = document.createElement("div"); heading.className = "event-heading";
    const badge = document.createElement("span"); badge.className = "event-level"; badge.textContent = {info: "信息", warning: "注意", error: "阻断"}[level];
    const time = document.createElement("span"); time.className = "event-time"; time.textContent = `总 ${fmt(event.time_s)} s · 跟踪 ${fmt(event.tracking_time_s)} s`;
    heading.append(badge, time);
    const message = document.createElement("p"); message.textContent = event.message || event.code || "事件";
    const details = document.createElement("details"); details.open = expanded;
    const summary = document.createElement("summary"); summary.textContent = `原始详情 · ${event.code || "event"}`;
    const data = document.createElement("pre"); data.textContent = JSON.stringify(event.details ?? {}, null, 2);
    details.append(summary, data); row.replaceChildren(heading, message, details);
    if (!existing) $("diagnostic-events").appendChild(row);
    diagnosticRows.set(key, {element: row, signature});
  }
  for (const [key, value] of diagnosticRows) {
    if (!keep.has(key)) { value.element.remove(); diagnosticRows.delete(key); }
  }
  if (followLatest) list.scrollTop = list.scrollHeight;
}

function handCameraTarget(state) {
  const target = state?.tcp_position_m;
  return Array.isArray(target) && target.length === 3 && target.every(value => Number.isFinite(value) && Math.abs(value) <= 3) ? target : null;
}

function updateHandInterface(state) {
  const iface = state.hand_interface || {}, physics = state.hand_physics || {};
  const physical = physics.enabled === true;
  const hasInterface = Boolean(state.hand_interface);
  const channelNames = {pinky: "小指", ring: "无名指", middle: "中指", index: "食指", thumb_flexion: "拇指屈曲", thumb_abduction: "拇指侧摆"};
  const defaultOrder = Object.keys(channelNames);
  const order = Array.isArray(iface.channel_order) && iface.channel_order.length === 6 ? iface.channel_order : defaultOrder;
  const statusNames = {0: "张开中", 1: "抓握中", 2: "位置到位", 3: "力控到位", 5: "电流保护", 6: "堵转停止", 7: "故障停止"};
  const raw = value => Number.isFinite(value) ? String(value) : "—";
  const withUnit = (value, scale, digits, unit) => Number.isFinite(value) ? `${fmt(value * scale, digits)} ${unit}` : "—";
  const inactive = hasInterface && iface.active === false;
  $("hand-interface").classList.toggle("stale", hasInterface && !inactive && iface.feedback_fresh !== true);
  $("hand-feedback-state").textContent = !hasInterface ? "等待接口数据" : inactive ? "待第二步激活" : iface.feedback_fresh === true ? "仿真反馈新鲜" : iface.feedback_fresh === false ? "反馈陈旧 · 请检查日志" : "反馈新鲜度未知";
  const transport = iface.transport === "in_process_sim" ? "进程内仿真" : iface.transport || "未知传输";
  $("hand-interface-meta").textContent = hasInterface ? `${iface.model || "RH56H1"} · ${iface.profile || "未知协议配置"} · ${transport}` : "接口配置：等待数据";
  const control = iface.grasp_control;
  const actionNames = {open:"预张开", fast_approach:"快速预形", slow_search:"慢速搜触", contact_seating:"接触后低速座稳", holding:"稳定保持", bounded_recovery:"范围内调整滑移"};
  $("hand-grasp-action").textContent = !control ? "抓取动作：等待控制反馈" : inactive ? "抓取动作：待你批准第二步" :
    `抓取动作：${actionNames[control.phase] || control.phase}${control.pause_lift_requested ? " · 滑移，暂缓抬升" : ""}`;
  $("hand-finger-actions").textContent = Object.entries(control?.channels || {}).map(([name, channel]) => `${channelNames[name] || name}：${actionNames[channel.phase] || channel.phase || "保持原位"}`).join(" · ");
  const angleUnit = iface.angle_unit === "0.1_degree" ? "角度为原始 0.1°（1307 = 130.7°）" : `角度单位：${iface.angle_unit || "未知"}`;
  $("hand-interface-note").textContent = `只读仿真反馈；${angleUnit}，-1 表示该通道保持。速度为设备设定值，非关节角速度。力阈值采用 g；反馈为仿真接触力折算的等效 gf，H1 FORCE_ACT 标定待核实。未知或未定义值以 — 显示。`;
  $("hand-feedback-age").textContent = withUnit(iface.feedback_age_s, 1000, 1, "ms");
  $("hand-hardware-state").textContent = `硬件连接：${iface.hardware_connected === false ? "未连接" : iface.hardware_connected === true ? "已连接" : "未知"}`;
  const rows = [];
  const fields = ["target_angles", "actual_angles", "speeds", "force_limits_g", "forces_g", "status_codes", "error_codes"];
  order.forEach((channel, index) => {
    const row = document.createElement("tr");
    row.dataset.channel = channel;
    const error = iface.error_codes?.[index], status = iface.status_codes?.[index];
    row.classList.toggle("fault", Number.isFinite(error) && error !== 0 || [5, 6, 7].includes(status));
    makeCell(row, `${index} · ${channelNames[channel] || channel}`);
    for (const field of fields) {
      const value = iface[field]?.[index];
      const label = field === "target_angles" && value === -1 ? "−1（保持）" :
        field === "status_codes" && Number.isFinite(value) ? `${value} · ${statusNames[value] || "未定义状态"}` : raw(value);
      makeCell(row, label, Number.isFinite(value) ? "" : "unknown");
      row.lastElementChild.dataset.field = field;
    }
    rows.push(row);
  });
  $("hand-channel-rows").replaceChildren(...rows);
  $("hand-physics").hidden = !physical;
  $("hand-physics-model").textContent = `当前模型 ${raw(physics.model_joint_count)} 关节 / ${raw(physics.actuator_count)} 驱动`;
  $("hand-contact-state").textContent = `${raw(physics.contact_count)} 处 · ${physics.opposing_contact === true ? "有对向接触" : physics.opposing_contact === false ? "无对向接触" : "接触方向未知"}`;
  $("hand-contact-force").textContent = withUnit(physics.normal_force_n, 1, 2, "N");
  $("hand-contact-speed").textContent = withUnit(physics.relative_speed_m_s, 1000, 1, "mm/s");
  $("hand-slip-state").textContent = physics.slip_detected === true ? "检测到滑移" : physics.slip_detected === false ? "未检测到滑移" : "滑移状态未知";
  $("hand-slip-state").classList.toggle("warning", physics.slip_detected === true);
  const body = physics.cube_free_body === true ? "方块为自由刚体" : physics.cube_free_body === false ? "方块不是自由刚体" : "方块刚体状态未知";
  const weld = physics.object_welded === false ? "无焊接约束" : physics.object_welded === true ? "存在焊接约束" : "焊接约束状态未知";
  $("hand-object-constraint").textContent = `${body} · ${weld}`;
  $("hand-physics-note").textContent = physics.parameters_verified === true ? "动力学参数校验状态：已验证；验证范围见报告。" : "接触、力和滑移均来自仿真。动力学参数尚未由真机辨识验证，模型关节数不代表实物结构已核定。";
  $("simulation-mode-note").textContent = physical ? "六驱动与物理接触仿真 · 参数待真机辨识" : "几何捕获代理 · 无手指接触动力学";
  $("simulation-notice-title").textContent = physical ? "真实接口语义与物理接触仿真" : "近似关节动作与几何捕获模拟";
  $("simulation-notice-copy").textContent = physical ?
    "手部按 RH56H1 六通道命令运动，反馈来自仿真。抓取通过接触与相对运动检查，抬升继续检查滑移；实际结构、摩擦、力响应和通信时延仍需真机辨识。" :
    "模型手指开合用于观察动作顺序，目标开口是命令值。几何判据与闭合保持条件满足后，才模拟附着并抬升；闭指画面不验证摩擦抓持，详情保留在报告中。";
  $("simulation-notice-boundary").textContent = physical ? "手部运动学：待标定　·　接触动力学：仿真　·　真机抓持：未验证" : "硬件连接：关闭　·　手部运动学：未验证　·　接触抓持：未验证";
}

function updateHand(state) {
  const hand = state.hand || {}, model = state.hand_model || {};
  const fraction = Number.isFinite(hand.close_fraction) ? Math.min(1, Math.max(0, hand.close_fraction)) : null;
  const phases = {open: "张开", closing: "闭合中", holding: "闭合保持中", reopening: "重新张开中", held: "已完成闭合保持"};
  $("hand-phase").textContent = phases[hand.phase] || "等待手部数据";
  $("hand-progress").textContent = pct(fraction);
  $("hand-closure").hidden = fraction === null;
  if (fraction === null) $("hand-closure").removeAttribute("value");
  else $("hand-closure").value = fraction * 100;
  $("hand-target-width").textContent = Number.isFinite(hand.target_width_m) ? `${fmt(hand.target_width_m * 1000, 1)} mm` : "—";
  $("hand-hold").textContent = Number.isFinite(hand.hold_elapsed_s) ? `${fmt(hand.hold_elapsed_s)} s` : "—";
  $("hand-ready").textContent = `闭合保持：${typeof hand.ready_to_capture === "boolean" ? hand.ready_to_capture ? "已完成" : "未完成" : "等待数据"}`;
  const geometry = state.capture?.hand_geometry || {};
  const geometryStatus = geometry.reason === "Fingers have not closed yet" ? "待闭合" :
    geometry.geometry_ready === true ? "满足" : geometry.geometry_ready === false ? "未满足" : "等待数据";
  $("hand-geometry-state").textContent = `指间几何：${geometryStatus}`;
  const distances = geometry.finger_min_distances_m || {};
  const millimetres = value => `${fmt(value * 1000, 1).replace("-", "−")} mm`;
  const descriptions = Object.entries({index: "食指", middle: "中指", thumb: "拇指"})
    .filter(([key]) => Number.isFinite(distances[key]))
    .map(([key, name]) => `${name} ${millimetres(distances[key])}`);
  if (Number.isFinite(geometry.minimum_hand_cube_distance_m)) descriptions.push(`整手最小 ${millimetres(geometry.minimum_hand_cube_distance_m)}`);
  $("hand-geometry-distances").textContent = descriptions.join(" · ");
  $("hand-geometry-distances").hidden = descriptions.length === 0;
  const limits = [];
  if (Number.isFinite(geometry.maximum_finger_gap_m)) limits.push(`各指距方块 ≤ ${millimetres(geometry.maximum_finger_gap_m)}`);
  if (Number.isFinite(geometry.maximum_geometry_overlap_m)) limits.push(`整手包络重叠 ≤ ${millimetres(geometry.maximum_geometry_overlap_m)}`);
  $("hand-geometry-note").textContent = state.hand_physics?.enabled === true ?
    "几何距离用于辅助检查；当前抓取还需检查物理接触、手部反馈和相对运动，真机抓持未验证。" :
    `${limits.length ? `${limits.join("，")}。` : "模型距离检查。"}负值表示包络重叠；仍需全局捕获判据，接触抓持未验证。`;
  const articulation = (model.articulation || state.hand) ? "近似关节动作仿真" : "等待手部模型信息";
  $("hand-model-note").textContent = state.hand_physics?.enabled === true ? "RH56H1 六驱动与接触动力学仿真 · 手部运动学待标定 · 真机抓持未验证" : `${articulation} · 手部运动学未验证 · 接触抓持未验证`;
  document.querySelector('[data-camera="hand"]').disabled = !handCameraTarget(state);
  updateHandInterface(state);
}

function update(state) {
  lastState = state;
  sensorConnected = !state.service_error;
  const generation = state.algorithm_render?.cache_generation ?? null;
  if (generation !== algorithmGeneration) {
    algorithmGeneration = generation;
    algorithmRevision += 1;
    algorithmPacket = null;
    algorithmError = "";
    cloudView.needsFit = true;
  }
  if (state.algorithm_render?.available === false && algorithmPacket?.available === true) algorithmPacket = null;
  updateMotionLimits(state);
  $("connection").textContent = state.service_error ? "服务异常" : "本机连接";
  $("status-text").textContent = statusLabel(state.status);
  $("status-dot").className = `status-dot${state.status === "blocked" ? " bad" : state.status === "finished" || needsApproval(state) || planningNetworkGrasp(state) ? " warn" : ""}`;
  $("time-label").textContent = `t = ${fmt(state.time_s, 2)} s`;
  $("playback-tag").textContent = state.status === "blocked" ? "保护停止" : planningNetworkGrasp(state) ? "候选准备 · 仿真暂停" : needsApproval(state) ? "等待批准" : state.playback === "playing" ? "正在播放" : "已暂停";
  $("metric-position").textContent = `${fmt(typeof state.position_error_m === "number" ? state.position_error_m * 1000 : null, 1)} mm`;
  $("metric-orientation").textContent = `${fmt(state.orientation_error_deg, 1)}°`;
  $("metric-waist").textContent = `${fmt(state.waist_angle_rad, 3)} rad`;
  $("metric-progress").textContent = pct(completion(state.summary, state));

  const stage = state.stage || "natural";
  const sorting = state.sorting;
  $("sorting-status").hidden = !sorting?.enabled;
  if (sorting?.enabled) {
    $("simulation-heading").textContent = "识别颜色，抓取后分类放置。";
    $("simulation-intro").textContent = "沿用原示教、视觉抓取与抬升；批准第二步后，继续搬运到对应颜色区域上方并直接张手。放置区与桌面同高，不做慢速下放，也暂不判定抓稳或落区成功。";
    $("sorting-message").textContent = sorting.message || "等待完成抓取抬升";
    $("sorting-color").textContent = ({yellow: "黄色 → 黄色区域", green: "绿色 → 绿色区域"})[sorting.object_color] || "等待视觉确认";
    if (needsApproval(state)) $("approve-tracking").textContent = "批准第二步：抓取、抬升、按色搬运并张手";
    if (["planning_transfer", "transferring", "releasing"].includes(stage)) {
      $("reason-title").textContent = state.stage_label;
      $("reason-detail").textContent = sorting.message;
    }
    if (sorting.action_completed) {
      $("reason-title").textContent = "分拣动作完成";
      $("reason-detail").textContent = sorting.message;
    }
  }
  const capture = state.capture || {};
  const physical = state.hand_physics?.enabled === true;
  $("stage-title").textContent = state.status === "blocked" ? "动作已停止，等待处理" : planningNetworkGrasp(state) ? "生成并筛选网络抓取候选" : needsApproval(state) ? "等待批准第二步" : state.stage_label || stage;
  $("tracking-clock").textContent = `${fmt(state.tracking_time_s, 2)} s`;
  const handLabels = {open_proxy: "张开（符号状态）", closing_proxy: "条件闭合中", closed_proxy: "已几何捕获", open: "张开", closing: "闭合中", holding: "闭合保持中", reopening: "重新张开中", held: "已完成闭合保持", captured: "已几何捕获"};
  if (physical) handLabels.captured = "已建立抓持接触";
  handLabels.releasing = "张手释放";
  const handPhase = state.hand?.phase || state.hand_state;
  $("capture-label").textContent = physical ? "左手 / 接触抓取" : "左手 / 几何捕获";
  $("capture-state").textContent = `${handLabels[handPhase] || handPhase || "张开"} · ${capture.captured ? physical ? "接触抓取，继续监测滑移" : "保持捕获时相对位姿" : "尚未捕获"}`;
  updateClosureGate(state);
  $("lift-state").textContent = `${fmt((capture.lift_height_m ?? 0) * 1000, 1)} / 50.0 mm`;
  $("facing-state").textContent = `${fmt(state.bodyfront_error_deg, 1)}°`;
  const prep = state.preparation || {};
  $("stage-description").textContent = state.status === "blocked" ? "本步动作已拒绝，回合停止；碰撞配对、穿透量和时间见上方原因与下方事件。" :
    ["planning_transfer", "transferring", "releasing"].includes(stage) ? sorting?.message || "分拣动作进行中" :
    planningNetworkGrasp(state) ? "相机已确认目标。仿真时间暂停，后台继续网络候选生成与筛选；完成后仍需批准第二步。" :
    needsApproval(state) ? networkGraspState(state).blocked ? "抓取网络候选尚未就绪，第二步批准保持关闭；请查看相机卡内的推理与筛选结果。" : "机器人相机已确认目标；环境和画面冻结，等待一次批准后连续跟踪、抓取并抬升 5 cm。" :
    state.status === "finished" ? "回合已结束，可查看曲线和日志。" : ["natural", "preparing"].includes(stage) ?
    `按原示教路径限速播放；准备进度 ${pct(prep.progress ?? prep.progress_fraction)}。` :
    stage === "orienting" ? "腰部转向观察端，带动机器人相机寻找最早可见的目标；环境投放独立运行。" :
    state.perception_gate?.source === "contact_feedback" && state.perception_gate?.motion_allowed === true ? "第二步按接触反馈保持抓持并抬升 5 cm；持续检查接触与滑移，无需再次批准。" :
    usesOcclusionPrediction(state) && state.perception_gate?.motion_allowed === true ? "末段预期手部遮挡期间按短时预测跟随；预测位置不作为新的视觉实测，时间与误差限额继续生效。" :
    state.occlusion_prediction?.reobserving ? `预测跟随已停止：${predictionReasonLabel(state.occlusion_prediction.reason)}。等待相机重新检测，当前不执行朝目标的抓取运动。` :
    ["watching", "vision_lost"].includes(stage) ? "等待相机提供有效目标轨迹；当前不执行朝目标的抓取运动。" :
    capture.captured ? physical ? "保持抓持，沿原运动方向平滑减速并抬升 5 cm；持续检查接触和滑移。" : "按捕获瞬间的相对位姿保持方块，实际抬升到 5 cm 后完成。" :
    physical ? "跟踪并对准后，手指快速预形、慢速搜触、接触后保持；持续失准才取消闭合。" : "持续跟踪并尝试接近；位置、姿态、相对速度和持续时间满足判据才模拟捕获。";
  const stageOrder = {natural: 0, preparing: 0, orienting: 0, planning_grasp: 1, awaiting_approval: 1, watching: 1, vision_lost: 1, tracking: 2, closing: 2, captured: 2, lifting: 3, holding: 3, done: 4};
  document.querySelectorAll("[data-stage]").forEach((item, index) => {
    item.classList.toggle("active", index === stageOrder[stage] && !needsApproval(state) && state.status !== "blocked");
    item.classList.toggle("done", index < stageOrder[stage]);
  });
  if (typeof prep.progress === "number" && ["natural", "preparing"].includes(stage)) $("metric-progress").textContent = pct(prep.progress);
  if (needsApproval(state)) $("metric-progress").textContent = "待批准";
  if (planningNetworkGrasp(state)) $("metric-progress").textContent = "候选准备";
  if (["lifting", "holding"].includes(stage)) $("metric-progress").textContent = pct(Math.min(1, Math.max(0, (capture.lift_height_m ?? 0) / .05)));

  const saturation = state.saturation || state.limits || {};
  const collision = state.collision || state.collisions || {};
  $("limit-state").textContent = Array.isArray(saturation) ?
    saturation.length ? `本步饱和：${saturation.join("、")}` : "本步未报告饱和" :
    typeof saturation === "string" ? saturation :
    saturation.blocked ? "已触及限制" : saturation.any || saturation.saturated || saturation.count ? "存在饱和" : "未报告饱和";
  const hitLabel = collisionExplanation(collision) || state.block_reason;
  const motionBlocked = collision.motion_blocked ?? (collision.blocked || collision.passed === false);
  $("collision-state").textContent = typeof collision === "string" ? collision :
    motionBlocked ? `已阻断${hitLabel ? `：${hitLabel}` : ""}` :
    collision.passed === false ? "原始包络报告已记录；本步未阻断" : "本步未报告碰撞阻断";
  const preparation = state.preparation || state.preparing || {};
  $("preparation-state").textContent = typeof preparation === "string" ? preparation :
    preparation.status || preparation.reason || (typeof preparation.target_reached === "boolean" && state.stage ?
      preparation.target_reached ? "前任示教末点已到位" : `前任示教路径：${pct(preparation.progress ?? preparation.progress_fraction)}` : preparation.completed_before_time_zero ?
      `离线 IK 初位${preparation.target_reached ? "在阈内" : "未达目标"}；路径未验证` : "未报告");

  const geometry = state.geometry || {};
  const gap = pick(geometry, "shoulder_gap_m") ?? state.config?.shoulder_gap_m;
  const belt = pick(geometry, "belt_dimensions_m", "belt_size_m", "belt_dimensions");
  $("geometry-line").textContent = `肩关节距近边 ${fmt(gap, 2)} m${Array.isArray(belt) ? ` · 带面 ${belt.map(v => fmt(v, 2)).join(" × ")} m` : ""}${typeof geometry.belt_surface_height_m === "number" ? ` · 带面世界 Z ${fmt(geometry.belt_surface_height_m, 3)} m` : ""}`;
  $("start").disabled = state.playback === "playing" || needsApproval(state) || planningNetworkGrasp(state) || ["blocked", "finished"].includes(state.status);
  $("start").textContent = state.approval?.approved ? "▶ 继续第二步" : state.time_s > 0 ? "▶ 继续第一步" : "▶ 第一步：示教准备";
  $("pause").disabled = state.playback !== "playing" || needsApproval(state) || planningNetworkGrasp(state);
  $("step").disabled = needsApproval(state) || planningNetworkGrasp(state) || ["blocked", "finished"].includes(state.status);
  updateRunReason(state);
  updatePerception(state);
  drawAlgorithmView();
  updateNetworkGrasp(state);
  updateHand(state);
  updateComparison(state.comparison);
  updateDiagnostics(state.diagnostics || {});
  if (state.service_error) showError(state.service_error);
}

async function poll() {
  try {
    update(await get("/api/state"));
  } catch (error) {
    sensorConnected = false;
    drawAlgorithmView();
    $("connection").textContent = "连接中断";
    if (lastState?.hand_interface) {
      $("hand-interface").classList.add("stale");
      $("hand-feedback-state").textContent = "反馈连接中断 · 旧读数仅供参考";
      $("hand-feedback-age").textContent = "—";
    }
    showError(error.message);
  } finally {
    setTimeout(poll, 300);
  }
}

const cloudPosition = value => Array.isArray(value) && value.length === 3 && value.every(v => typeof v === "number" && Number.isFinite(v));
const sensorProfiles = {ideal: "理想深度", stereo_mild: "轻度双目深度噪声与缺失", reflection_stress: "反光压力 · 局部缺失"};
const algorithmLimitationLabels = {
  // The other three boundaries already appear in the view help, sensor status
  // and camera-card footer. Keep this line focused on the color candidate mask.
  "Display samples the delivered sensor RGB-D; it is not a network-specific job input.": "",
  "Orange largest-component points are color candidates; localization is reported separately.": "橙色点是颜色候选，定位结果以测量与轨迹确认为准。",
  "Only visible pixels with valid depth are projected; no hole filling or hidden-surface completion.": "",
  "Rendered RGB-D and optional sensor degradation have not established real-camera accuracy.": "",
};

function algorithmPoints() {
  if (!algorithmPacket?.available || algorithmPacket.frame !== "world") return [];
  const positions = algorithmPacket.points_world_m;
  if (!Array.isArray(positions)) return [];
  return positions.flatMap((position, i) => {
    if (!cloudPosition(position)) return [];
    const target = algorithmPacket.target_mask?.[i] === true;
    if (!$("algorithm-context").checked && !target) return [];
    const rgb = algorithmPacket.colors_rgb?.[i];
    const color = cloudPosition(rgb) ? rgb.map(v => Math.max(0, Math.min(255, Math.round(v)))) : [135, 166, 159];
    return [{position, target, color}];
  });
}

function observedCloudBounds(points) {
  const lower = [Infinity, Infinity, Infinity], upper = [-Infinity, -Infinity, -Infinity];
  for (const {position} of points) for (let axis = 0; axis < 3; axis++) {
    lower[axis] = Math.min(lower[axis], position[axis]);
    upper[axis] = Math.max(upper[axis], position[axis]);
  }
  return {center: lower.map((value, i) => (value + upper[i]) / 2),
    radius: Math.max(.025, Math.hypot(...upper.map((value, i) => value - lower[i])) / 2)};
}

const cloudFrameKey = () => JSON.stringify([algorithmGeneration, algorithmPacket?.frame_id, algorithmPacket?.capture_time_s]);

function fitAlgorithmView() {
  const points = algorithmPoints();
  if (!points.length) {cloudView.needsFit = true; return;}
  Object.assign(cloudView, observedCloudBounds(points));
  cloudView.zoom = 1;
  cloudView.needsFit = false;
  cloudView.frameKey = cloudFrameKey();
}

function drawAlgorithmView() {
  const canvas = $("algorithm-cloud");
  if (!canvas) return;
  const packet = algorithmPacket;
  const capture = packet?.capture_time_s;
  const age = typeof capture === "number" && typeof lastState?.time_s === "number" ? Math.max(0, lastState.time_s - capture) : null;
  const maxAge = packet?.max_age_s ?? lastState?.vision?.max_age_s ?? .3;
  const stale = !sensorConnected || packet?.stale === true || typeof age === "number" && age > maxAge;
  const error = algorithmError || lastState?.algorithm_render?.error;
  const points = algorithmPoints();
  const present = packet?.available === true && packet.frame === "world";
  const captured = packet?.frame === "world" && typeof capture === "number" && Number.isFinite(capture);
  const empty = !present || points.length === 0;
  $("algorithm-empty").hidden = !empty;
  $("algorithm-empty").textContent = error ? "点云读取失败" : !sensorConnected ? "连接中断，观测不可确认" : captured ?
    $("algorithm-context").checked ? "当前帧没有有效观测点" : "当前帧没有目标观测点" : "等待有效深度观测…";
  $("algorithm-panel").classList.toggle("stale", stale || !!error);
  $("algorithm-status").textContent = error ? `点云不可用：${error}` : !sensorConnected ? "连接中断 · 缓存点仅供回看" : !captured ?
    "等待当前 RGB-D 观测" : `${stale ? "过期观测 · 仅供回看" : "当前 RGB-D 观测"}${!present ? " · 无有效点" : ""} · 采集 ${fmt(capture, 3)} s · 年龄 ${fmt(age, 3)} s · 帧 ${String(packet.frame_id ?? "—")}`;
  const counts = packet?.counts || {};
  $("algorithm-counts").textContent = `有效深度 ${counts.valid_depth_pixels ?? "—"} / ${counts.rendered_pixels ?? "—"} 像素 · 目标点 ${counts.target_points ?? "—"} · 展示 ${points.length}${$("algorithm-context").checked ? "" : "（仅目标）"}`;
  const observation = present ? packet.observation : null;
  const alignedObservation = observation?.source === "measured" && cloudPosition(observation.position_m) &&
    typeof capture === "number" && typeof observation.capture_time_s === "number" && Math.abs(capture - observation.capture_time_s) < 1e-6;
  // A depth-empty capture may still carry a valid controller prediction. Keep
  // that text separate from measured geometry, and discard disconnected/old data.
  const estimate = captured && !stale && !error && (present || packet.estimate?.source === "prediction") ? packet.estimate : null;
  const estimateSources = {visual: "视觉估计", reacquired_visual: "重获视觉估计", prediction: "预测（非实测）", contact_feedback: "接触反馈估计（非视觉）", none: "无"};
  const estimateValid = estimate?.source !== "none" && estimateSources[estimate?.source] && cloudPosition(estimate?.position_m);
  const coordinates = position => position.map(v => fmt(v, 3)).join(", ");
  $("algorithm-centers").textContent = `测量中心：${alignedObservation ? `${stale ? "历史帧 · " : ""}${observation.track_confirmed ? "轨迹已确认" : "待轨迹确认"} (${coordinates(observation.position_m)}) m` : observation ? "无同帧测量（旧中心不叠加）" : "未检测"}；当前估计：${estimateValid ? `${estimateSources[estimate.source]} (${coordinates(estimate.position_m)}) m · 年龄 ${fmt(estimate.age_s, 3)} s` : "无"}`;
  const profile = packet?.sensor?.profile ?? lastState?.config?.sensor_profile;
  $("algorithm-sensor").textContent = `已应用传感器条件：${sensorProfiles[profile] || profile || "未报告"} · ${packet?.sensor?.calibrated === true ? "后端报告已标定" : "未做实机标定"}`;
  const limitations = Array.isArray(packet?.limitations) ? packet.limitations : [];
  $("algorithm-limitations").textContent = [...new Set(limitations.map(value =>
    Object.hasOwn(algorithmLimitationLabels, value) ? algorithmLimitationLabels[value] : "存在其他观测限制。"))].filter(Boolean).join(" ");
  canvas.setAttribute("aria-label", `当前观测点云，${points.length} 个点${stale ? "，观测过期" : ""}。拖动旋转，滚轮缩放，Home 键重新居中。`);
  if (sensorView !== "algorithm") return;
  const bounds = canvas.getBoundingClientRect();
  if (!bounds.width || !bounds.height) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(bounds.width * ratio);
  canvas.height = Math.round(bounds.height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  const width = bounds.width, height = bounds.height;
  ctx.fillStyle = "#0d1718";
  ctx.fillRect(0, 0, width, height);
  if (!points.length) return;
  if (cloudView.needsFit) fitAlgorithmView();
  else if (!$("algorithm-context").checked && cloudView.frameKey !== cloudFrameKey()) {
    // Follow only new observed target samples. No truth/prediction coordinates;
    // retain user rotation/zoom and avoid scale jitter as visible faces change.
    const observed = observedCloudBounds(points);
    cloudView.center = observed.center;
    cloudView.radius = Math.max(cloudView.radius, observed.radius);
    cloudView.frameKey = cloudFrameKey();
  }
  const {yaw, pitch, center, radius, zoom} = cloudView;
  const right = [-Math.sin(yaw), Math.cos(yaw), 0];
  const up = [-Math.cos(yaw) * Math.sin(pitch), -Math.sin(yaw) * Math.sin(pitch), Math.cos(pitch)];
  const depth = [Math.cos(yaw) * Math.cos(pitch), Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch)];
  const dot = (a, b) => a.reduce((sum, value, i) => sum + value * b[i], 0);
  const scale = Math.min(width, height) * .39 / radius * zoom;
  const project = position => {
    const v = position.map((value, i) => value - center[i]);
    return [width / 2 + dot(v, right) * scale, height * .52 - dot(v, up) * scale, dot(v, depth)];
  };
  const projected = points.map(point => ({...point, screen: project(point.position)})).sort((a, b) => a.screen[2] - b.screen[2]);
  for (const point of projected) {
    ctx.globalAlpha = stale ? .3 : point.target ? 1 : .62;
    ctx.fillStyle = `rgb(${point.color.join(",")})`;
    const size = point.target ? 3 : 2;
    ctx.fillRect(point.screen[0] - size / 2, point.screen[1] - size / 2, size, size);
  }
  ctx.globalAlpha = 1;
  // Orientation key only: it neither marks the object origin nor fills surfaces.
  ["X", "Y", "Z"].forEach((label, axis) => {
    const vector = [0, 0, 0]; vector[axis] = 24;
    const x = 30 + dot(vector, right), y = height - 32 - dot(vector, up);
    ctx.strokeStyle = ctx.fillStyle = ["#ed8a78", "#b7e685", "#8fc6ef"][axis];
    ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(30, height - 32); ctx.lineTo(x, y); ctx.stroke();
    ctx.font = "12px sans-serif"; ctx.fillText(label, x + 3, y - 3);
  });
  const marker = (position, measured) => {
    const [x, y] = project(position);
    ctx.strokeStyle = stale ? "#7f8c88" : measured ? "#8bead4" : "#ffc276";
    ctx.lineWidth = 2;
    ctx.beginPath();
    if (measured) {ctx.moveTo(x - 7, y); ctx.lineTo(x + 7, y); ctx.moveTo(x, y - 7); ctx.lineTo(x, y + 7);}
    else {ctx.moveTo(x, y - 8); ctx.lineTo(x + 8, y); ctx.lineTo(x, y + 8); ctx.lineTo(x - 8, y); ctx.closePath();}
    ctx.stroke();
  };
  if (alignedObservation) marker(observation.position_m, true);
  if (estimateValid && ["prediction", "contact_feedback"].includes(estimate.source)) marker(estimate.position_m, false);
}

function setupAlgorithmView() {
  const canvas = $("algorithm-cloud");
  const choose = view => {
    sensorView = view;
    $("algorithm-panel").hidden = view !== "algorithm";
    $("rgb-panel").hidden = view !== "rgb";
    $("view-algorithm").setAttribute("aria-pressed", String(view === "algorithm"));
    $("view-rgb").setAttribute("aria-pressed", String(view === "rgb"));
    drawAlgorithmView();
  };
  $("view-algorithm").onclick = () => choose("algorithm");
  $("view-rgb").onclick = () => choose("rgb");
  $("algorithm-fit").onclick = () => {fitAlgorithmView(); drawAlgorithmView();};
  $("algorithm-context").onchange = () => {fitAlgorithmView(); drawAlgorithmView();};
  let pointer = null;
  canvas.onpointerdown = event => {
    if (event.button !== 0) return;
    pointer = {id: event.pointerId, x: event.clientX, y: event.clientY};
    canvas.setPointerCapture(event.pointerId); canvas.focus();
  };
  canvas.onpointermove = event => {
    if (!pointer || pointer.id !== event.pointerId) return;
    cloudView.yaw -= (event.clientX - pointer.x) * .009;
    cloudView.pitch = Math.max(-1.4, Math.min(1.4, cloudView.pitch + (event.clientY - pointer.y) * .009));
    pointer.x = event.clientX; pointer.y = event.clientY; drawAlgorithmView();
  };
  canvas.onpointerup = canvas.onpointercancel = canvas.onlostpointercapture = () => {pointer = null;};
  canvas.addEventListener("wheel", event => {
    event.preventDefault(); cloudView.zoom = Math.max(.25, Math.min(8, cloudView.zoom * Math.exp(-event.deltaY * .0015))); drawAlgorithmView();
  }, {passive: false});
  canvas.onkeydown = event => {
    if (event.key === "Home") fitAlgorithmView();
    else if (event.key === "ArrowLeft") cloudView.yaw -= .1;
    else if (event.key === "ArrowRight") cloudView.yaw += .1;
    else if (event.key === "ArrowUp") cloudView.pitch = Math.min(1.4, cloudView.pitch + .1);
    else if (event.key === "ArrowDown") cloudView.pitch = Math.max(-1.4, cloudView.pitch - .1);
    else return;
    event.preventDefault(); drawAlgorithmView();
  };
  new ResizeObserver(drawAlgorithmView).observe(canvas);
  const refresh = async () => {
    if (document.visibilityState === "visible" && sensorView === "algorithm" && lastState?.algorithm_render) {
      const revision = algorithmRevision, generation = algorithmGeneration;
      try {
        const packet = await get("/api/vision/algorithm");
        if (revision === algorithmRevision && (packet.cache_generation ?? null) === generation) {
          algorithmPacket = packet; algorithmError = ""; drawAlgorithmView();
        }
      } catch (error) {
        if (revision === algorithmRevision) {
          algorithmPacket = null; algorithmError = error.message; drawAlgorithmView();
        }
      }
    }
    setTimeout(refresh, 200);
  };
  refresh();
}

function frameLoop() {
  const frame = $("frame");
  frame.onload = () => { $("frame-wait").hidden = true; };
  frame.onerror = () => { $("frame-wait").hidden = false; };
  const refresh = () => {
    if (document.visibilityState === "visible") frame.src = `/frame.jpg?t=${Date.now()}`;
    setTimeout(refresh, 60);
  };
  refresh();
  const visionFrame = $("vision-frame");
  visionFrame.onload = () => { $("vision-frame-wait").hidden = true; };
  visionFrame.onerror = () => { $("vision-frame-wait").hidden = false; };
  const refreshVision = () => {
    if (document.visibilityState === "visible" && sensorView === "rgb" && lastState?.vision_render?.available) visionFrame.src = `/vision.jpg?t=${Date.now()}`;
    else if (!lastState?.vision_render?.available) $("vision-frame-wait").hidden = false;
    setTimeout(refreshVision, 200);
  };
  refreshVision();
}

function setupFreeCamera(initialCamera) {
  const defaults = {azimuth: 135, elevation: -14, distance: 2.65, lookat: [.1, 0, .63]};
  const clone = (view) => ({...view, lookat: [...view.lookat]});
  let camera = clone({...defaults, ...initialCamera});
  const viewport = $("camera-viewport");
  viewport.style.touchAction = "none";
  viewport.style.cursor = "grab";
  const clamp = (value, lower, upper) => Math.max(lower, Math.min(upper, value));
  const pointers = new Map();
  let dirty = false;
  let sending = false;
  let timer = null;
  async function flush() {
    timer = null;
    if (sending || !dirty) return;
    sending = true;
    dirty = false;
    try {
      await post("/api/camera", clone(camera));
    } catch (error) {
      showError(`视角更新失败：${error.message}`);
    } finally {
      sending = false;
      if (dirty) schedule();
    }
  }
  function schedule() {
    if (!timer && !sending) timer = setTimeout(flush, 80);
  }
  function changed() {
    dirty = true;
    schedule();
  }
  function orbit(dx, dy) {
    camera.azimuth = ((camera.azimuth - dx * .35 + 540) % 360 + 360) % 360 - 180;
    camera.elevation = clamp(camera.elevation - dy * .3, -89, 89);
  }
  function pan(dx, dy) {
    const az = camera.azimuth * Math.PI / 180;
    const el = camera.elevation * Math.PI / 180;
    const scale = 2 * camera.distance * Math.tan(Math.PI / 8) / Math.max(1, viewport.clientHeight);
    const right = [-Math.sin(az), Math.cos(az), 0];
    const up = [Math.cos(az) * Math.sin(el), Math.sin(az) * Math.sin(el), Math.cos(el)];
    camera.lookat = camera.lookat.map((value, i) => clamp(value + (-right[i] * dx + up[i] * dy) * scale, -3, 3));
  }
  function zoom(factor) {
    camera.distance = clamp(camera.distance * factor, .35, 6);
  }
  const point = (event) => ({x: event.clientX, y: event.clientY});
  const touchPair = () => {
    const values = [...pointers.values()];
    const a = values[0], b = values[1];
    return {x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, distance: Math.hypot(a.x - b.x, a.y - b.y)};
  };
  viewport.addEventListener("pointerdown", (event) => {
    if (event.pointerType === "mouse" && ![0, 1, 2].includes(event.button)) return;
    event.preventDefault();
    viewport.focus({preventScroll: true});
    viewport.setPointerCapture(event.pointerId);
    pointers.set(event.pointerId, point(event));
    viewport.style.cursor = "grabbing";
  });
  viewport.addEventListener("pointermove", (event) => {
    if (!pointers.has(event.pointerId)) return;
    event.preventDefault();
    const previous = pointers.get(event.pointerId);
    if (pointers.size === 2) {
      const before = touchPair();
      pointers.set(event.pointerId, point(event));
      const after = touchPair();
      pan(after.x - before.x, after.y - before.y);
      if (before.distance > 1 && after.distance > 1) zoom(before.distance / after.distance);
    } else if (pointers.size === 1) {
      pointers.set(event.pointerId, point(event));
      const dx = event.clientX - previous.x, dy = event.clientY - previous.y;
      if (event.shiftKey || (event.buttons & 6)) pan(dx, dy);
      else orbit(dx, dy);
    } else {
      pointers.set(event.pointerId, point(event));
      return;
    }
    changed();
  });
  const release = (event) => {
    pointers.delete(event.pointerId);
    viewport.style.cursor = pointers.size ? "grabbing" : "grab";
  };
  ["pointerup", "pointercancel", "lostpointercapture"].forEach((name) => viewport.addEventListener(name, release));
  viewport.addEventListener("contextmenu", (event) => event.preventDefault());
  viewport.addEventListener("dragstart", (event) => event.preventDefault());
  viewport.addEventListener("wheel", (event) => {
    event.preventDefault();
    const pixels = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? viewport.clientHeight : 1);
    zoom(Math.exp(clamp(pixels * .0015, -1, 1)));
    changed();
  }, {passive: false});
  viewport.addEventListener("keydown", (event) => {
    const motion = {ArrowLeft: [-20, 0], ArrowRight: [20, 0], ArrowUp: [0, -20], ArrowDown: [0, 20]}[event.key];
    if (motion) (event.shiftKey ? pan : orbit)(...motion);
    else if (event.key === "+" || event.key === "=") zoom(.9);
    else if (event.key === "-") zoom(1.1);
    else if (event.key === "Home") camera = clone(defaults);
    else return;
    event.preventDefault();
    changed();
  });
  const views = {front: defaults, reset: defaults,
    side: {...defaults, azimuth: 45, elevation: -8},
    top: {...defaults, elevation: -75, distance: 2.9}};
  document.querySelectorAll("[data-camera]").forEach((button) => {
    button.onclick = () => {
      if (button.dataset.camera === "hand") {
        const target = handCameraTarget(lastState);
        if (!target) return;
        camera = {azimuth: 135, elevation: -15, distance: .6, lookat: [...target]};
      } else camera = clone(views[button.dataset.camera]);
      changed();
    };
  });
}

async function init() {
  setupAlgorithmView();
  $("spawn_mode").onchange = updateSpawnBounds;
  $("start").onclick = () => action("start");
  $("pause").onclick = () => action("pause");
  $("step").onclick = () => action("step");
  $("reset").onclick = () => action("reset");
  $("spawn-object").onclick = () => action("spawn_object");
  $("compare").onclick = () => action("compare");
  $("approve-tracking").onclick = () => action("approve_tracking");
  $("approve-comparison").onclick = () => action("approve_comparison");
  $("config-form").onsubmit = (event) => {
    event.preventDefault();
    if (event.currentTarget.reportValidity()) action("configure", configFromForm());
  };
  new ResizeObserver(drawDiagnostics).observe($("position-chart").parentElement);
  try {
    const data = await get("/api/bootstrap");
    token = data.token;
    setupFreeCamera(data.state.camera);
    syncForm(data.state.config || {});
    update(data.state);
    poll();
    frameLoop();
  } catch (error) {
    showError(`服务初始化失败：${error.message}`);
  }
}

init();
