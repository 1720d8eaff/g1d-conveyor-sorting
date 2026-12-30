"use strict";

(() => {
  // The simulation page retains its existing behavior and makes no hardware requests.
  if (window.location.pathname.replace(/\/+$/, "") !== "/hardware") return;
  const node = id => document.getElementById(id);
  const set = (id, value) => { node(id).textContent = value; };
  const finite = value => typeof value === "number" && Number.isFinite(value);
  const millimeters = value => finite(value) ? `${(value * 1000).toFixed(0)} mm` : "未知";
  const centimeters = value => finite(value) ? `${(value * 100).toFixed(0)} cm` : "未知";
  const flag = (value, yes, no) => value === true ? yes : value === false ? no : "未知";
  const blockerLabels = {
    geometry_not_confirmed: "现场工位尺寸与位置尚未确认。",
    geometry_unverified: "现场工位尺寸与位置尚未核验。",
    current_geometry_unverified: "当前底盘、桌面和传送带位置尚未核验。",
    preaction_mapping_unverified: "示教预动作与当前真机姿态的映射尚未核验。",
    taught_motion_unverified: "当前工位下的示教动作尚未核验。",
    motion_execution_unavailable: "真机执行接口尚未开放。",
    feedback_stale: "真实关节反馈已过期。",
    hardware_disconnected: "真实关节反馈连接不可用。",
    camera_unavailable: "尚无可用的真实相机画面。"
  };
  document.body.classList.add("hardware-mode");
  document.title = "G1-D · 真机两步抓取";
  document.querySelector(".brand > span:last-child").textContent = "传送带真机联调";
  document.querySelector(".top-meta .local-tag").textContent = "真实机器人 · 现场监督";
  document.querySelector(".hero .eyebrow").textContent = "HARDWARE / 沿用第一步示教、第二步抓取";
  document.querySelector(".hero h1").textContent = "准备设备，预动作，再放块抓取。";
  document.querySelector(".hero .lede").textContent = "先将立柱设到绝对 15 cm。第一步可选预动作＋转腰，或仅预动作并保持当前腰角；第二步倒计时 2 秒后自动定位、抓取并抬升 5 cm。正常规划失败恢复到预动作后，可再次点击第二步。";
  document.querySelector(".hero-status").setAttribute("aria-label", "真实执行流程状态");
  document.querySelector(".workspace").hidden = true;
  for (const link of document.querySelectorAll(".mode-nav a")) {
    if (link.getAttribute("href") === "/hardware") link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  node("hardware-context").hidden = false;
  let workflow = null, column = null, actionPending = false, columnPending = false, stopPending = false, actionError = "", statusAvailable = false, demoMode = false, executionMode = null;
  let sortingReadiness = null;
  let sortingChoice = null;
  node("hardware-auto-grasp").checked = false;
  node("hardware-auto-grasp").addEventListener("change", () => renderWorkflow(workflow));
  node("hardware-sort-after-lift").checked = false;
  node("hardware-sort-after-lift").addEventListener("change", () => {
    sortingChoice = node("hardware-sort-after-lift").checked;
  });
  let configuredLocalizationMode = null;
  let graspHeight = null, heightPending = false, heightError = "";
  let staticAlignmentSupported = false;
  // Browser form restoration or a previous click is not this operation's confirmation.
  node("hardware-static-confirmed").checked = false;
  let motionPending = false, motionInitialized = false, motionApplied = null, motionError = "";
  let biasDisplay = null, biasPending = false, biasEdited = false, biasError = "";
  const biasEditedFields = new Set();
  function readBias() {
    const read = (id, key) => !biasEditedFields.has(id) && finite(biasDisplay?.[key]) ? biasDisplay[key] : String(node(id).value).trim() === "" ? NaN : Number(node(id).value)/100;
    const value = {frame_id:"AGV_link", base_left_m:read("hardware-bias-left", "base_left_m"), base_forward_m:read("hardware-bias-forward", "base_forward_m")};
    if (![value.base_left_m, value.base_forward_m].every(v => finite(v) && Math.abs(v) <= .2))
      throw new Error("左右、近远偏置请输入 -20～20 cm。");
    return value;
  }
  function renderBiasEditor(available) {
    const fixed = biasDisplay?.available === true && biasDisplay.frame_id === "AGV_link";
    const cubeMode = configuredLocalizationMode === "cube_center_fixed_offset";
    const locked = cubeMode || !available || !fixed || biasPending || actionPending || columnPending || heightPending || stopPending || motionPending || scenePending || workflow?.busy || column?.busy || graspHeight?.busy;
    for (const id of ["hardware-bias-left", "hardware-bias-forward", "hardware-bias-apply"]) node(id).disabled = !!locked;
    if (fixed && !biasEdited) {
      // Preserve the exact migrated values until the operator changes a field.
      node("hardware-bias-left").value = (biasDisplay.base_left_m*100).toFixed(2);
      node("hardware-bias-forward").value = (biasDisplay.base_forward_m*100).toFixed(2);
    }
    set("hardware-bias-edit-status", cubeMode ? "方块定位实验使用独立的固定中心偏移；本栏保留原网络模式偏置，当前不叠加。完成重复性实验后再单独校正固定偏移。" : biasError || (biasPending ? "正在应用两轴偏置…" : biasEdited ? "输入尚未应用；点击应用后用于下一轮。" : fixed ? "固定基座 AGV_link：改左右不改变近远；改近远不改变左右。" : "旧版机身偏置仅供回放，等待固定基座配置。"));
  }
  for (const id of ["hardware-bias-left", "hardware-bias-forward"])
    node(id).addEventListener("input", () => {biasEdited = true; biasEditedFields.add(id); biasError = ""; renderBiasEditor(statusAvailable);});
  node("hardware-bias-apply").addEventListener("click", async () => {
    if (node("hardware-bias-apply").disabled || biasPending) return;
    let requested;
    try {requested = readBias();} catch(error) {biasError = error.message; renderBiasEditor(statusAvailable); return;}
    biasPending = true; biasError = ""; renderWorkflow(workflow);
    try {
      const result = await postAction("/api/hardware-grasp-bias", requested);
      biasDisplay = result.grasp_bias_display; biasEdited = false; biasEditedFields.clear();
    } catch(error) {biasError = error.message;}
    finally {biasPending = false; await poll(); renderWorkflow(workflow);}
  });
  let scenePending = false, sceneInitialized = false, sceneApplied = null, sceneBaseline = null, sceneError = "";
  const validScene = value => value && ["shoulder_gap_m", "lateral_offset_m", "belt_height_adjust_m"].every(key => finite(value[key]))
    && value.shoulder_gap_m >= .1 && value.shoulder_gap_m <= .8
    && Math.abs(value.lateral_offset_m) <= .2 && Math.abs(value.belt_height_adjust_m) <= .2;
  function readScene() {
    const fields = [["shoulder_gap_m", "hardware-scene-gap"], ["lateral_offset_m", "hardware-scene-lateral"],
      ["belt_height_adjust_m", "hardware-scene-height"]];
    const value = Object.fromEntries(fields.map(([key, id]) => [key, String(node(id).value).trim() === "" ? NaN : Number(node(id).value) / 100]));
    if (!validScene(value)) throw new Error("肩距需在 10～80 cm；左右与高度修正需在 -20～20 cm。");
    return value;
  }
  function renderScene(available = statusAvailable) {
    const stage = workflow?.stage;
    const locked = !available || scenePending || actionPending || columnPending || heightPending || graspHeight?.busy === true || stopPending || workflow?.busy === true
      || column?.busy === true || ["prepared", "returning_to_preaction", "completed", "holding", "static_alignment_held"].includes(stage);
    for (const id of ["hardware-scene-gap", "hardware-scene-lateral", "hardware-scene-height", "hardware-scene-apply"])
      node(id).disabled = locked;
    let edited = true;
    try { const value = readScene(); edited = !sceneApplied || Object.keys(value).some(key => Math.abs(value[key] - sceneApplied[key]) > 1e-8); }
    catch (_) {}
    const applied = sceneApplied ? `已应用：近边 ${(sceneApplied.shoulder_gap_m * 100).toFixed(1)} cm，左右 ${(sceneApplied.lateral_offset_m * 100).toFixed(1)} cm，高度修正 ${(sceneApplied.belt_height_adjust_m * 100).toFixed(1)} cm` : "工位模型待读取";
    const top = sceneApplied && finite(sceneBaseline?.belt_top_agv_m)
      ? ` · 规划带面 AGV z=${((sceneBaseline.belt_top_agv_m + sceneApplied.belt_height_adjust_m) * 100).toFixed(1)} cm` : "";
    set("hardware-scene-readout", `${scenePending ? "正在应用…" : applied}${top}${edited ? " · 输入尚未应用" : ""}${["prepared", "returning_to_preaction", "completed", "holding", "static_alignment_held"].includes(stage) ? " · 当前姿态使用已锁定的旧场景；先停止再调整" : ""}`);
    set("hardware-scene-error", sceneError);
    node("hardware-scene-error").hidden = !sceneError;
  }
  for (const id of ["hardware-scene-gap", "hardware-scene-lateral", "hardware-scene-height"])
    node(id).addEventListener("input", () => { sceneInitialized = true; sceneError = ""; renderScene(); });
  node("hardware-scene-apply").addEventListener("click", async () => {
    if (node("hardware-scene-apply").disabled || scenePending) return;
    let requested;
    try { requested = readScene(); } catch (error) { sceneError = error.message; renderScene(); return; }
    scenePending = true; sceneError = ""; renderWorkflow(workflow);
    try {
      const result = await postAction("/api/hardware-scene-settings", requested);
      sceneApplied = validScene(result.scene_settings) ? result.scene_settings : requested;
      sceneBaseline = result.scene_baseline || sceneBaseline;
    } catch (error) { sceneError = error.message; }
    finally { scenePending = false; await poll(); renderWorkflow(workflow); }
  });
  node("hardware-motion-mode").value = "manual";
  node("hardware-motion-speed").value = "4";
  node("hardware-motion-direction-select").value = "";
  const directionLabels = {robot_left:"基座向左（+Y）", robot_right:"基座向右（−Y）", robot_forward:"远离基座（+X）", robot_backward:"靠近基座（−X）"};
  const validMotion = value => value && ["manual", "vision"].includes(value.mode) && finite(value.manual_speed_cm_s) && value.manual_speed_cm_s >= 0 && value.manual_speed_cm_s <= 20 &&
    (value.manual_direction == null || Object.hasOwn(directionLabels, value.manual_direction));
  const motionLabel = value => value?.mode === "vision" ? "视觉自动测速" : `手动 ${value.manual_speed_cm_s.toFixed(1)} cm/s${value.manual_speed_cm_s === 0 ? "（停带）" : ` · ${directionLabels[value.manual_direction] || "待选择方向"}`}`;
  function readMotion() {
    const raw = String(node("hardware-motion-speed").value).trim();
    const value = {mode: node("hardware-motion-mode").value, manual_speed_cm_s: raw === "" ? NaN : Number(raw)};
    if (executionMode === "predictive_topdown" && value.mode !== "manual") throw new Error("预测式抓取需要手填基准速度和方向；稳定视觉校正在本轮主规划前统一选择。");
    if (!validMotion(value)) throw new Error("方块速度请输入 0～20 cm/s；0 表示停带。");
    if (value.mode === "manual") {
      value.manual_direction = node("hardware-motion-direction-select").value || null;
      if (value.manual_speed_cm_s > 0 && !Object.hasOwn(directionLabels, value.manual_direction)) throw new Error("方块速度大于 0 时，请选择机器人基座移动方向。");
    }
    return value;
  }
  function renderMotion(available = statusAvailable) {
    const locked = !available || motionPending || actionPending || columnPending || heightPending || graspHeight?.busy === true || stopPending || workflow?.busy === true || column?.busy === true;
    node("hardware-motion-mode").disabled = locked || executionMode === "predictive_topdown";
    node("hardware-motion-speed").disabled = locked || node("hardware-motion-mode").value === "vision";
    node("hardware-motion-direction-select").disabled = locked || node("hardware-motion-mode").value === "vision";
    node("hardware-motion-apply").disabled = locked;
    let edited = true;
    try {const value = readMotion(); edited = !motionApplied || value.mode !== motionApplied.mode || value.manual_speed_cm_s !== motionApplied.manual_speed_cm_s || value.manual_direction !== motionApplied.manual_direction;} catch (_) {}
    const applied = motionApplied ? `已应用：${motionLabel(motionApplied)}` : "已应用设置待读取";
    const lockedMotion = workflow?.busy === true && validMotion(workflow?.target_motion) ? ` · 本轮锁定：${motionLabel(workflow.target_motion)}` : "";
    set("hardware-motion-applied", `${motionPending ? "正在应用…" : applied}${lockedMotion}${edited ? " · 输入已修改，尚未应用；点击第二步也会采用当前输入。" : ""}`);
    set("hardware-motion-error", motionError);
    node("hardware-motion-error").hidden = !motionError;
    renderBias(available);
    renderStaticAlignment(available);
  }
  function renderStaticAlignment(available = statusAvailable) {
    let stoppedInput = false;
    try {const motion = readMotion(); stoppedInput = motion.mode === "manual" && motion.manual_speed_cm_s === 0;} catch (_) {}
    const eligible = available && !demoMode && staticAlignmentSupported && executionMode === "predictive_topdown" && stoppedInput
      && workflow?.can_grasp === true && workflow?.busy !== true && column?.busy !== true && graspHeight?.busy !== true
      && !actionPending && !columnPending && !heightPending && !stopPending && !motionPending && !scenePending && !biasPending;
    node("hardware-static-confirmed").disabled = !eligible;
    if (!eligible) node("hardware-static-confirmed").checked = false;
    node("hardware-static-alignment").disabled = !eligible || node("hardware-static-confirmed").checked !== true;
  }
  node("hardware-static-confirmed").addEventListener("change", () => renderStaticAlignment());
  function renderBias(available = statusAvailable) {
    renderBiasEditor(available);
    const bias = biasDisplay;
    const fixed = bias?.frame_id === "AGV_link";
    const known = available && bias?.available === true && bias.shared_across_belt_speeds === true
      && ["camera_right_m", "robot_left_m", "robot_forward_m", "upward_m"].every(key => finite(bias[key]))
      && (!fixed || [bias.base_left_m, bias.base_forward_m].every(finite))
      && (bias.height_mode !== "fixed_tcp_z" || finite(bias.fixed_tcp_z_m));
    const container = node("hardware-bias-rows");
    container.replaceChildren();
    if (configuredLocalizationMode === "cube_center_fixed_offset") {
      set("hardware-bias-status", "当前使用方块几何中心＋固定总偏移；下方原网络偏置不参与本轮 XY 计算。具体本轮偏移见定位状态。");
      set("hardware-bias-height-note", "抓取高度与手腕姿态沿用示教设置；几何中心定位不修改 Z 或手腕角度。");
      return;
    }
    if (!known) {
      set("hardware-bias-status", "当前偏置不可用，等待读取配置；不使用旧值或默认零偏置。");
      set("hardware-bias-height-note", "");
      return;
    }
    const speedValue = String(node("hardware-motion-speed").value ?? "").trim();
    const inputSpeed = speedValue === "" ? NaN : Number(speedValue);
    const validSpeed = value => finite(value) && value >= 0 && value <= 20;
    const manual = node("hardware-motion-mode").value === "manual";
    const appliedSpeed = motionApplied?.mode === "manual" && validSpeed(motionApplied.manual_speed_cm_s)
      ? motionApplied.manual_speed_cm_s : null;
    const previewSpeed = manual && validSpeed(inputSpeed) ? inputSpeed : null;
    const speeds = [...new Set([0, 1, 2, 3, 4, appliedSpeed, previewSpeed].filter(validSpeed))].sort((a,b) => a-b);
    const cm = value => Number((Math.abs(value) * 100).toFixed(2)).toString();
    const signed = (value, positive, negative) => value === 0 ? "0" : `${value > 0 ? positive : negative} ${cm(value)}`;
    const direction = node("hardware-motion-direction-select").value;
    const predictionDirection = {robot_left:"基座左 +Y", robot_right:"基座右 −Y", robot_forward:"基座前 +X", robot_backward:"基座后 −X"}[direction];
    for (const speed of speeds) {
      const row = document.createElement("tr");
      const applied = speed === appliedSpeed, preview = speed === previewSpeed && previewSpeed !== appliedSpeed;
      row.setAttribute("data-applied", String(applied)); row.setAttribute("data-preview", String(preview));
      const values = [
        `${speed}${speed === 0 ? " · 停带" : ""}${applied ? " · 已应用" : preview ? " · 输入预览" : ""}`,
        signed(fixed ? bias.base_forward_m : bias.robot_forward_m, fixed ? "远 +X" : "旧机身前 +", fixed ? "近 −X" : "旧机身后 −"),
        signed(fixed ? bias.base_left_m : bias.robot_left_m, fixed ? "左 +Y" : "旧机身左 +", fixed ? "右 −Y" : "旧机身右 −"),
        fixed ? "固定基座 · 不随腰转" : `旧相机右 ${signed(bias.camera_right_m, "+", "−")}`,
        bias.height_mode === "fixed_tcp_z" ? `${cm(bias.fixed_tcp_z_m)} · AGV` : "按候选姿态",
        speed === 0 ? "0" : manual && predictionDirection ? `${predictionDirection} ${speed}` : "待选手动方向"
      ];
      row.replaceChildren(...values.map(value => {const cell = document.createElement("td"); cell.textContent = value; return cell;}));
      container.appendChild(row);
    }
    const previewLabel = previewSpeed !== null ? `${previewSpeed} cm/s${previewSpeed === appliedSpeed ? "（已应用）" : "（输入预览）"}` : "输入有效手动速度后显示预览";
    set("hardware-bias-status", `当前查看：${previewLabel}。表格为下次抓取配置${workflow?.busy ? "；本轮执行已锁定，不能用此表替代本轮记录" : ""}。`);
    set("hardware-bias-height-note", bias.height_mode === "fixed_tcp_z"
      ? `最终抓取 TCP 固定为 ${cm(bias.fixed_tcp_z_m)} cm（基座 AGV_link），高位接近和抬升仍会改变 Z。${fixed ? "旧相机右偏和旧机身补偿已合并到这两个固定基座值，不再重复叠加。" : "旧版各项参考方向不同，不能直接相加。"}`
      : `当前未启用固定 Z，上移配置为 ${signed(bias.upward_m, "+", "−")} cm；最终高度由候选姿态决定。`);
  }
  for (const [id, event] of [["hardware-motion-mode", "change"], ["hardware-motion-speed", "input"], ["hardware-motion-direction-select", "change"]]) {
    node(id).addEventListener(event, () => {motionInitialized = true; motionError = ""; renderMotion();});
  }
  node("hardware-motion-apply").addEventListener("click", async () => {
    if (node("hardware-motion-apply").disabled || motionPending) return;
    let requested;
    try {requested = readMotion();} catch (error) {motionError = error.message; renderMotion(); return;}
    motionPending = true; motionError = ""; renderWorkflow(workflow);
    try {
      const result = await postAction("/api/hardware-motion-settings", requested);
      motionApplied = validMotion(result.target_motion_settings) ? result.target_motion_settings : requested;
      motionInitialized = true;
    } catch (error) {motionError = error.message;}
    finally {motionPending = false; await poll(); renderWorkflow(workflow);}
  });
  const preactionModeLabels = {with_waist: "预动作＋转腰", without_waist: "仅预动作 · 保持当前腰角"};
  const validPreactionScale = value => finite(value) && value >= 1 && value <= 2;
  const preactionScaleText = value => `${Number(value.toFixed(2))}×`;
  const controlModeLabels = {coordinated: "腰臂协同", fixed: "仅左臂 · 保持腰角"};
  let controlModeInitialized = false;
  node("hardware-grasp-control-mode").value = "coordinated";
  node("hardware-grasp-control-mode").addEventListener("change", () => {
    controlModeInitialized = true;
    renderWorkflow(workflow);
  });
  const stageLabels = {idle: "等待第一步", ready: "等待第一步", preparing: "执行预动作", preaction: "执行预动作", preopening: "第一步 · 预张手",
    executing_preaction: "执行预动作", watching: "保持观察姿态", prepared: "预动作完成 · 保持观察", ready_to_grasp: "可开始第二步",
    countdown: "放置方块倒计时", waiting_target: "等待目标定位", waiting_vision: "等待真实视觉",
    waiting_network: "等待抓取候选", waiting: "等待真实目标与抓取候选", planning: "准备抓取路径", tracking: "定位与接近", grasping: "执行抓取",
    checking_path: "检查预动作路径", confirming_target: "确认方块轨迹", rechecking_intercept: "复核未来抓点", inferring: "AnyGrasp 推理中", inference_unavailable: "AnyGrasp 尚未就绪 · 保持观察",
    waiting_entry: "转腰跟随 · 等待方块入区", entry_heading_settling: "已到入区时刻 · 准备抓取",
    planning_grasp: "规划未来抓点路径", approaching: "从上方接近", descending: "随带向下包络",
    closing: "边跟随边闭手", lifting: "抬升 5 cm", holding: "保持并核对抓持",
    sorting_plan: "分拣 · 检查搬运路径", sorting_planning: "分拣 · 检查搬运路径", sorting_transport: "分拣 · 搬到对应区域上方",
    sorting_release: "分拣 · 已发张手指令", sorting_blocked_holding: "分拣未到释放条件 · 保持闭手",
    sorting_release_hold: "分拣 · 张手后原地保持", sorting_return: "分拣 · 返回预抓取位",
    sorting_return_completed: "分拣 · 已返回预抓取位并保持",
    returning: "正在返回预动作姿态", recovering: "正在返回预动作姿态", returned_prepared: "已恢复预动作 · 可重试第二步",
    static_alignment: "静态对准 · 仅上方保持", static_alignment_held: "静态对准完成 · 上方保持",
    static_aligning: "静态对准 · 接近上方参考", static_alignment_settling: "静态对准 · 等待姿态稳定",
    static_alignment_ready: "静态对准 · 确认上方保持", static_alignment_waiting: "静态对准 · 等待可用目标或路径",
    completed: "本次流程完成", stopped: "本次流程已停止", stopping: "正在停止", error: "真实流程异常"};
  function renderWorkflow(next, available = statusAvailable) {
    workflow = next && typeof next === "object" ? next : null;
    const busy = workflow?.busy === true || column?.busy === true || graspHeight?.busy === true || actionPending || columnPending || heightPending || stopPending || motionPending || scenePending || biasPending;
    window.G1HardwareObservation?.setEditingState({available, busy});
    const canPrepare = available && !busy && workflow?.can_prepare === true;
    for (const id of ["hardware-preaction", "hardware-preaction-no-waist"]) {
      node(id).disabled = !canPrepare;
    }
    const showAutoGrasp = !demoMode && workflow?.auto_grasp_available === true;
    node("hardware-auto-grasp-option").hidden = !showAutoGrasp;
    node("hardware-auto-grasp-hint").hidden = !showAutoGrasp;
    node("hardware-auto-grasp").disabled = !showAutoGrasp || !canPrepare;
    if (node("hardware-auto-grasp").disabled) node("hardware-auto-grasp").checked = false;
    node("hardware-grasp").disabled = !available || busy || workflow?.can_grasp !== true;
    node("hardware-grasp-control-mode").disabled = !available || busy;
    if (!controlModeInitialized && controlModeLabels[workflow?.default_grasp_control_mode]) {
      node("hardware-grasp-control-mode").value = workflow.default_grasp_control_mode;
      controlModeInitialized = true;
    }
    if (workflow?.busy === true && controlModeLabels[workflow?.grasp_control_mode]) {
      node("hardware-grasp-control-mode").value = workflow.grasp_control_mode;
    }
    const coordinated = node("hardware-grasp-control-mode").value === "coordinated";
    const sortingPending = node("hardware-auto-grasp").checked
      && coordinated && sortingReadiness?.available === false;
    const canSort = coordinated && (sortingReadiness?.available === true || sortingPending);
    node("hardware-sort-after-lift").disabled = !available || busy || !canSort;
    if (!busy) node("hardware-sort-after-lift").checked = canSort
      && (sortingChoice ?? sortingReadiness.default_enabled === true);
    set("hardware-sorting-readiness", sortingReadiness?.available === true
      ? (sortingReadiness.physical_layout_verified === true ? "实测区域已注册。" : "使用已批准的工位模型落点，实物落点尚待验证。")
        + "勾选后抓取抬升会继续搬运、张手，保持后返回预抓取位；暂不判断抓稳与落区成功。"
      : sortingPending ? "可预选分拣。勾选后，预动作完成时先核对放置区域，核对通过才开始抓取。"
      : sortingReadiness?.reason || "等待实物放置区域注册与当前工位核对。");
    const recovered = workflow?.stage === "prepared" && workflow?.result?.status === "planning_failure_recovered";
    const returned = workflow?.stage === "prepared"
      && workflow?.can_grasp === true
      && workflow?.result?.prepared_for_next_grasp === true
      && typeof workflow?.result?.sorting?.preaction_hold_verified?.stream_session_id === "string"
      && workflow?.result?.sorting?.return_to_preaction?.returned_to_preaction === true
      && workflow?.result?.sorting?.return_to_preaction?.measured_arrival === true
      && workflow?.result?.sorting?.return_to_preaction?.nominal_arrival === true;
    const releaseUnsettled = workflow?.stage === "completed"
      && workflow?.result?.sorting?.reason_code === "release_not_settled";
    const autoCountdown = workflow?.auto_grasp_after_preaction === true && workflow.stage === "countdown";
    const label = actionPending ? "正在提交步骤…" : autoCountdown ? "预动作完成 · 即将自动进入第二步"
      : returned ? "分拣 · 已返回预抓取位并保持" : releaseUnsettled
      ? "分拣 · 未确认停稳，保持闭手" : recovered ? "已恢复预动作 · 可重试第二步"
      : workflow ? stageLabels[workflow.stage] || workflow.stage || "读取真实流程" : "等待真实执行器";
    const graspColor = workflow?.busy && workflow.operation === "grasp"
      && {yellow: "黄块", green: "绿块"}[workflow.telemetry?.object_color];
    set("hardware-workflow-stage", graspColor ? `${label} · 本轮${graspColor}` : label);
    set("status-text", available ? label : "等待状态连接恢复");
    set("hardware-workflow-message", returned
      ? "已完成搬运张手、原地保持和返回转腰后预抓取位；可直接点击第二步开始下一轮。实际落区结果请现场确认。"
      : releaseUnsettled ? "释放前未确认关节停稳，机械臂保持在放置区上方，夹持指令继续保持。"
      : workflow?.message || "等待真实执行器状态。");
    const intercept = workflow?.telemetry?.intercept || workflow?.result?.intercept;
    const confirmation = workflow?.telemetry?.predictive_confirmation;
    const locMode = workflow?.telemetry?.localization_mode || workflow?.result?.localization_mode
      || configuredLocalizationMode;
    const locOffset = workflow?.telemetry?.localization_offset_agv_xy_m
      || workflow?.result?.localization_offset_agv_xy_m;
    const locOffsetContext = workflow?.busy === true && workflow?.operation === "grasp"
      ? "本轮" : "上轮记录";
    const phaseAdvance = workflow?.busy
      ? workflow?.telemetry?.cube_phase_advance_m ?? workflow?.telemetry?.green_phase_advance_m
      : workflow?.result?.cube_high_phase?.advance_m ?? workflow?.result?.green_high_phase?.advance_m;
    const phaseColor = workflow?.busy ? workflow?.telemetry?.object_color
      : workflow?.result?.cube_high_phase?.object_color ?? (workflow?.result?.green_high_phase ? "green" : null);
    const phaseLabel = {yellow: "黄块", green: "绿块"}[phaseColor] || "方块";
    const phaseNote = finite(phaseAdvance) && phaseAdvance > 0
      ? `${phaseLabel}高位复核沿运动方向前移 ${(phaseAdvance * 1000).toFixed(1)} mm。` : "";
    const lastReject = workflow?.busy && ["confirming_target", "waiting"].includes(workflow.stage)
      && workflow.telemetry?.localization_reason;
    set("hardware-localization-status", lastReject
      ? `最近一帧定位未通过（帧 ${workflow.telemetry.source_seq ?? "未知"}） · ${lastReject}${
          Number.isInteger(workflow.telemetry.confirmation_valid_frames)
            ? `。本次复核此前已取得 ${workflow.telemetry.confirmation_valid_frames}/3 帧。` : ""}`
      : locMode === "cube_center_fixed_offset"
      ? `方块定位实验：同帧几何中心＋固定手部偏移；静态与动态使用同一中心定义。${Array.isArray(locOffset) && locOffset.length === 2 && locOffset.every(finite)
        ? `${locOffsetContext}偏移 X ${(locOffset[0]*1000).toFixed(1)} mm / Y ${(locOffset[1]*1000).toFixed(1)} mm。` : ""}${phaseNote}手腕姿态与抓取高度沿用示教；固定偏移尚待实抓核对。`
      : locMode === "network_candidate" ? "定位方式：原网络抓点；后续沿用可见点云质心跟踪。" : "等待读取本轮定位方式。");
    const anchorPreview = workflow?.telemetry?.cube_anchor_preview || workflow?.result?.cube_anchor_preview;
    const anchorDelta = anchorPreview?.preview_minus_active_xy_m;
    const previewAvailable = anchorPreview?.status === "available"
      && anchorPreview.applied_to_motion === false && anchorPreview.physical_calibration_verified === false
      && Array.isArray(anchorDelta) && anchorDelta.length === 2 && anchorDelta.every(finite);
    node("hardware-cube-anchor-preview").hidden = !anchorPreview;
    const signedMm = value => `${value >= 0 ? "+" : ""}${(value * 1000).toFixed(1)}`;
    set("hardware-cube-anchor-preview", previewAvailable
      ? `方块中心对照 · 初始帧首选抓点：改用几何中心参考后的变化，前后 X ${signedMm(anchorDelta[0])} mm、左右 Y ${signedMm(anchorDelta[1])} mm（+X 朝前，+Y 朝机器人左侧）。仅作对照，未用于动作；含中心定义及配对姿态差异，不是实物抓偏量，夹持偏移尚待现场核对。`
      : anchorPreview ? "方块中心对照：本轮缺少完整的同帧几何或姿态证据，未生成替代抓点；原抓取目标保持不变。" : "");
    const entry = workflow?.telemetry?.entry_window;
    const entryActive = ["waiting_entry", "entry_heading_settling"].includes(workflow?.stage) && entry;
    const entryPoint = entry?.entry_center_m;
    const heading = entry?.facing;
    const entryDistance = finite(entry?.remaining_s) && entry?.velocity_m_s?.length === 3
      ? Math.hypot(...entry.velocity_m_s) * entry.remaining_s * 100 : null;
    const entryChecks = finite(entry?.planning_elapsed_s)
      ? `累计计算 ${entry.planning_elapsed_s.toFixed(1)} 秒；检查 ${finite(entry.probes) ? entry.probes : "?"} 次；预算中断 ${finite(entry.pending_budget_count) ? entry.pending_budget_count : "?"} 次${entry.interior_anchor_search_active === true ? "；优先检查窗口内部" : ""}。` : "";
    set("hardware-entry-status", entryActive
      ? `${entry.waist_following ? "腰部跟随目标方向" : "保持腰角等待"}；${entryPoint?.length === 3 ? `预计入口 AGV_link：${entryPoint.map(v => finite(v) ? v.toFixed(3) : "?").join(", ")} m` : "正在搜索沿传送方向的可抓入口"}；${finite(entry.remaining_s) ? `距离入区约 ${entry.remaining_s.toFixed(1)} 秒${finite(entryDistance) ? ` / ${entryDistance.toFixed(1)} cm` : ""}` : "入区时间待计算"}${finite(heading?.watch_joint_target_rad) ? `；目标腰角 ${(heading.watch_joint_target_rad * 180 / Math.PI).toFixed(1)}°` : ""}${finite(heading?.watch_yaw_velocity_rad_s) ? `，当前转速 ${(heading.watch_yaw_velocity_rad_s * 180 / Math.PI).toFixed(1)}°/s` : ""}。按已记录位置和本轮速度推算；入区后另计手臂接近耗时。`
      : "");
    if (entryActive && entryChecks) node("hardware-entry-status").textContent += entryChecks;
    node("hardware-entry-status").hidden = !entryActive;
    const center = intercept?.predicted_center_m || intercept?.planned_center_m;
    const moving = intercept?.arrival_semantics === "coarse_handoff_then_locked_follow";
    const futureClose = intercept?.moving_path?.future_close_tcp_m;
    const closeText = moving && futureClose?.length === 3
      ? `；预计闭手 TCP：${futureClose.map(v => finite(v) ? v.toFixed(3) : "?").join(", ")} m（耗时估计）` : "";
    const speedSourceLabel = intercept?.speed_source === "stable_visual_once" ? "稳定视觉校正后固定"
      : intercept?.speed_source === "visual_gap_recheck" ? "规划期间位移校正后固定" : "手填值";
    const selectedSpeedText = finite(intercept?.effective_speed_cm_s)
      ? `；本轮采用 ${intercept.effective_speed_cm_s.toFixed(2)} cm/s（${speedSourceLabel}）` : "";
    set("hardware-intercept-status", center && finite(intercept?.arrival_board_s)
      ? `${moving ? "上方接近时的物体中心" : "未来抓点"} AGV_link：${center.map(v => finite(v) ? v.toFixed(3) : "?").join(", ")} m；板端到达时刻 ${intercept.arrival_board_s.toFixed(2)} s${closeText}；手填基准 ${finite(intercept.manual_speed_cm_s) ? intercept.manual_speed_cm_s.toFixed(1) : "?"} cm/s，视觉实测 ${finite(intercept.visual_speed_cm_s) ? intercept.visual_speed_cm_s.toFixed(1) : "待测"} cm/s${selectedSpeedText}；${intercept.ready === true ? "启动复核通过" : intercept.reason || "规划中"}`
      : confirmation ? `定位确认：${confirmation.observation_count || 0} 帧，跨越 ${finite(confirmation.observation_span_s) ? confirmation.observation_span_s.toFixed(2) : "0"} s；${confirmation.reason || "等待"}`
      : "预测抓点：等待目标定位。");
    const recovery = workflow?.telemetry?.recovery;
    const reason = workflow?.result?.planning_failure_reason || recovery?.reason;
    const recoveryActive = ["returning", "recovering", "returned_prepared"].includes(workflow?.stage) || recovered;
    set("hardware-recovery-reason", recoveryActive && reason
      ? `本次规划未完成：${reason}。${recovered ? "已恢复预动作并保持，可重新放块后点击第二步；不会自动重试。" : "正在检查返回路径与反馈，完成后才重新开放第二步。"}` : "");
    node("hardware-recovery-reason").hidden = !recoveryActive || !reason;
    set("hardware-grasp", recovered ? "第二步 · 重新放块并重试抓取" : "第二步 · 倒计时 2 秒后自动抓取");
    const modeLabel = preactionModeLabels[workflow?.preaction_mode];
    set("hardware-preaction-mode", modeLabel ? `本次第一步：${modeLabel}` : "");
    node("hardware-preaction-mode").hidden = !modeLabel;
    const remaining = workflow?.countdown_remaining_s;
    node("hardware-countdown").hidden = !finite(remaining) || remaining <= 0;
    set("hardware-countdown", finite(remaining) && remaining > 0
      ? `${remaining.toFixed(1)} s · ${autoCountdown ? "即将自动抓取，请保持手已移开" : "放好方块并移开手"}` : "");
    set("time-label", finite(remaining) && remaining > 0 ? `倒计时 ${remaining.toFixed(1)} s` : demoMode ? "离线演示流程" : "真实流程");
    const error = actionError || workflow?.error || workflow?.stop_error;
    set("hardware-workflow-error", error ? String(error) : "");
    node("hardware-workflow-error").hidden = !error;
    renderColumn(available);
    renderMotion(available);
    renderScene(available);
    renderGraspHeight(available);
  }
  function renderColumn(available = statusAvailable) {
    const blocked = !available || actionPending || columnPending || heightPending || graspHeight?.busy === true || stopPending || workflow?.busy === true || workflow?.can_grasp === true || workflow?.stage === "static_alignment_held" || column?.busy === true;
    node("hardware-column-raise15").disabled = blocked || column?.available !== true || column?.can_raise !== true;
    const zeroValid = column?.zero_valid === true && column?.current_boot_verified === true;
    node("hardware-column-zero").hidden = zeroValid || column?.can_zero !== true;
    node("hardware-column-zero").disabled = blocked || column?.available !== true || column?.can_zero !== true;
    set("hardware-column-height", column?.current_boot_verified === true && finite(column?.height_m)
      ? `${(column.height_m * 100).toFixed(1)} cm · 最近柱反馈` : "当前高度待反馈");
    set("hardware-column-zero-status", zeroValid ? "零位有效 · 已核验本次启动"
      : column?.zero_valid === false ? "零位未确认 · 仅在机械最低点记录" : "零位待核验 · 升柱前检查本次启动");
    const status = columnPending ? "正在提交立柱操作…" : column?.message || "等待立柱接口状态。";
    set("hardware-column-status", `${status}${column?.error ? " · " + column.error : ""} 目标为绝对 15 cm，重复点击不累加。`);
  }
  function renderGraspHeight(available = statusAvailable) {
    const blocked = !available || graspHeight?.available !== true || heightPending || actionPending || columnPending
      || stopPending || motionPending || scenePending || workflow?.busy === true || column?.busy === true || graspHeight?.busy === true;
    for (const action of ["up", "down"]) node(`hardware-grasp-height-${action}`).disabled = blocked || graspHeight?.can_adjust !== true;
    node("hardware-grasp-height-record").disabled = blocked || graspHeight?.can_record !== true;
    node("hardware-grasp-height-disable").disabled = blocked || graspHeight?.enabled !== true;
    set("hardware-grasp-height-current", available && graspHeight?.available === true && finite(graspHeight.current_height_m)
      ? `${(graspHeight.current_height_m * 100).toFixed(2)} cm` : "当前高度不可用");
    set("hardware-grasp-height-recorded", finite(graspHeight?.recorded_height_m)
      ? `${(graspHeight.recorded_height_m * 100).toFixed(2)} cm` : "尚未记录");
    set("hardware-grasp-height-mode", graspHeight?.enabled === true ? "固定高度与手姿 · 视觉确定 X/Y" : "未启用固定高度与手姿");
    set("hardware-grasp-height-status", heightPending ? "正在提交高度操作…"
      : graspHeight?.message || "完成预动作并保持后，可逐次调整末端高度；不会自动记录预动作高度。");
    const error = heightError || graspHeight?.error;
    set("hardware-grasp-height-error", error ? String(error) : "");
    node("hardware-grasp-height-error").hidden = !error;
  }
  for (const action of ["up", "down", "record", "disable"]) {
    node(`hardware-grasp-height-${action}`).addEventListener("click", async () => {
      if (node(`hardware-grasp-height-${action}`).disabled || heightPending) return;
      heightPending = true; heightError = ""; stopRequested = false;
      renderWorkflow(workflow);
      try {
        const result = await postAction("/api/hardware-grasp-height", {action});
        graspHeight = result.grasp_height || result;
      } catch (error) { heightError = error.message; }
      finally { await poll(); heightPending = false; renderWorkflow(workflow); }
    });
  }
  async function postAction(path, payload = {}) {
    const bootstrap = await fetch("/api/control-token", {cache: "no-store"});
    if (!bootstrap.ok) throw new Error("无法读取本页控制令牌");
    const {token} = await bootstrap.json();
    const response = await fetch(path, {
      method: "POST", headers: {"Content-Type": "application/json", "X-Control-Token": token},
      body: JSON.stringify(payload), cache: "no-store"
    });
    const result = await response.json();
    if (!response.ok || result.accepted === false) throw new Error(result.error || result.reason || `HTTP ${response.status}`);
    return result;
  }
  for (const [id, path, payload] of [
    ["hardware-preaction", "/api/hardware-preaction", {preaction_mode: "with_waist"}],
    ["hardware-preaction-no-waist", "/api/hardware-preaction", {preaction_mode: "without_waist"}],
    ["hardware-grasp", "/api/hardware-grasp", {}],
    ["hardware-static-alignment", "/api/hardware-static-alignment", {}]
  ]) {
    node(id).addEventListener("click", async () => {
      if (node(id).disabled || actionPending) return;
      const staticAlignment = id === "hardware-static-alignment";
      const preaction = path === "/api/hardware-preaction";
      const autoGrasp = preaction && !node("hardware-auto-grasp").disabled && node("hardware-auto-grasp").checked;
      const operatorStaticConfirmed = node("hardware-static-confirmed").checked === true;
      node("hardware-static-confirmed").checked = false;
      let targetMotion;
      if (id === "hardware-grasp" || staticAlignment || autoGrasp) {
        try {targetMotion = readMotion(); motionError = "";}
        catch (error) {motionError = error.message; renderMotion(); return;}
      }
      if (staticAlignment && (!operatorStaticConfirmed || executionMode !== "predictive_topdown"
          || targetMotion.mode !== "manual" || targetMotion.manual_speed_cm_s !== 0)) {
        actionError = "静态对准需要本次确认实物已手动停稳，并将手填速度设为 0。";
        renderWorkflow(workflow);
        return;
      }
      const graspOptions = {grasp_control_mode: node("hardware-grasp-control-mode").value, target_motion: targetMotion};
      const sorting = node("hardware-sort-after-lift").checked === true;
      const request = autoGrasp ? {...payload, auto_grasp: {...graspOptions, sort_after_lift: sorting}}
        : staticAlignment ? {...graspOptions, operator_static_confirmed: true}
        : preaction ? payload : {...graspOptions, ...(sorting ? {sort_after_lift: true} : {})};
      actionPending = true;
      actionError = "";
      stopRequested = false;
      renderWorkflow(workflow);
      try {
        const result = await postAction(path, request);
        if (result.workflow) workflow = result.workflow;
        else if (typeof result.stage === "string") workflow = result;
      } catch (error) {
        actionError = error.message;
      } finally {
        await poll();
        actionPending = false;
        renderWorkflow(workflow);
      }
    });
  }
  for (const [id, path, payload] of [
    ["hardware-column-raise15", "/api/hardware-column-raise15", {}],
    ["hardware-column-zero", "/api/hardware-column-zero", {confirmed_mechanical_bottom: true}]
  ]) {
    node(id).addEventListener("click", async () => {
      if (node(id).disabled || actionPending || columnPending || stopPending) return;
      columnPending = true;
      actionError = "";
      stopRequested = false;
      renderWorkflow(workflow);
      try {
        const result = await postAction(path, payload);
        if (result.column) column = result.column;
        else if (typeof result.stage === "string" && finite(result.target_cm)) column = result;
      } catch (error) { actionError = error.message; }
      finally { await poll(); columnPending = false; renderWorkflow(workflow); }
    });
  }
  let stopRequested = false;
  node("hardware-stop").addEventListener("click", async () => {
    const button = node("hardware-stop");
    button.disabled = true;
    stopPending = true;
    stopRequested = true;
    renderWorkflow(workflow);
    set("hardware-stop-result", "正在向真实控制器发送停止请求…");
    try {
      const result = await postAction("/api/hardware-stop");
      if (result.column) column = result.column;
      if (result.workflow) renderWorkflow(result.workflow);
      else if (typeof result.stage === "string") renderWorkflow(result);
      set("hardware-stop-result", column?.busy === true || column?.stage === "stopping"
        ? "停止已请求；等待立柱原控制器退出确认，机械臂释放状态单独核对。"
        : column?.stop_confirmed === false ? "立柱停止未获确认，请核对现场状态；不能仅凭机械臂停稳继续操作。"
        : result.control_released === true
          ? "控制器确认已交还控制；等待关节反馈确认停稳。"
          : "停止请求已送达；正在中止轨迹并交还控制。" );
    } catch (error) {
      set("hardware-stop-result", `停止未获确认：${error.message}。请使用现场遥控停止。`);
    } finally { stopPending = false; button.disabled = false; renderWorkflow(workflow); }
  });

  let timer = null, imageTimeout = null, pending = false, active = true, imagePending = false;
  const camera = node("hardware-camera");
  const clearCamera = message => {
    clearTimeout(imageTimeout);
    camera.hidden = true;
    camera.removeAttribute("src");
    imagePending = false;
    node("hardware-camera-wait").hidden = false;
    set("hardware-camera-wait", message);
  };
  camera.addEventListener("load", () => {
    clearTimeout(imageTimeout);
    imagePending = false;
    if (!camera.getAttribute("src")) return;
    camera.hidden = false;
    node("hardware-camera-wait").hidden = true;
  });
  camera.addEventListener("error", () => clearCamera("真实相机图像暂不可用；请查看视觉页的观察状态。"));

  function render(value) {
    statusAvailable = true;
    if (validScene(value.scene_settings)) {
      sceneApplied = value.scene_settings;
      sceneBaseline = value.scene_baseline || sceneBaseline;
      if (!sceneInitialized) {
        node("hardware-scene-gap").value = (sceneApplied.shoulder_gap_m * 100).toFixed(1);
        node("hardware-scene-lateral").value = (sceneApplied.lateral_offset_m * 100).toFixed(1);
        node("hardware-scene-height").value = (sceneApplied.belt_height_adjust_m * 100).toFixed(1);
        sceneInitialized = true;
      }
    }
    if (validMotion(value.target_motion_settings)) {
      motionApplied = value.target_motion_settings;
      if (!motionInitialized) {
        node("hardware-motion-mode").value = motionApplied.mode;
        node("hardware-motion-speed").value = String(motionApplied.manual_speed_cm_s);
        node("hardware-motion-direction-select").value = motionApplied.manual_direction || "";
        motionInitialized = true;
      }
    }
    biasDisplay = value.grasp_bias_display || null;
    column = value.column && typeof value.column === "object" ? value.column : null;
    demoMode = value.demo_mode === true;
    node("hardware-demo-banner").hidden = !demoMode;
    node("hardware-camera-controls").hidden = demoMode;
    document.body.classList.toggle("hardware-demo-mode", demoMode);
    document.title = demoMode ? "G1-D · 工作台离线演示" : "G1-D · 真机工作台";
    document.querySelector(".top-meta .local-tag").textContent = demoMode ? "离线演示 · 无设备连接" : "真实机器人 · 现场监督";
    document.querySelector(".hardware-boundary").textContent = demoMode
      ? "当前为离线演示：设备状态、相机画面、预测与抓取过程均为演示数据。按钮沿用正式工作台接口，由隔离演示后端响应；不连接或控制机器人。"
      : "这里的设备准备与两步按钮控制真实机器人。先设置立柱，再完成预动作并保持观察；第二步倒计时 2 秒，请放好方块并移开手，随后自动定位、抓取并抬升 5 cm。第二步内部无需再次批准。";
    set("hardware-stop", demoMode ? "■ 停止演示流程" : "■ 一键停止真机");
    if (!stopRequested) set("hardware-stop-result", demoMode
      ? "停止当前演示流程；本页不发送设备命令。" : "停止当前真机轨迹并交还控制。");
    document.querySelector(".hardware-observation .hardware-camera-title > strong").textContent = demoMode
      ? "同帧 RGB-D · 合成演示" : "同帧 RGB-D · 真实观测";
    executionMode = value.execution_contract?.execution_mode || null;
    sortingReadiness = value.execution_contract?.sorting || null;
    configuredLocalizationMode = value.execution_contract?.localization_mode || null;
    staticAlignmentSupported = value.execution_contract?.static_alignment_supported === true;
    if (executionMode === "predictive_topdown") node("hardware-motion-mode").value = "manual";
    renderWorkflow(value.workflow);
    window.G1HardwareObservation?.setTelemetry(value.workflow?.telemetry);
    window.G1HardwareObservation?.setMotionPreview?.(value.motion_preview);
    const execution = value.execution_contract;
    const shapeAudit = execution?.cube_shape_audit;
    const shapeLine = node("hardware-cube-shape-audit");
    shapeLine.hidden = shapeAudit?.mode !== "log_only";
    if (!shapeLine.hidden) {
      const last = shapeAudit.latest;
      const verdict = {would_pass: "会放行", would_skip_non_cube: "形状不像方块，会跳过",
        would_wait: "拿不准，追加帧证据不足", would_skip_unresolved: "复核后仍拿不准，会跳过",
        unavailable: "缺少可用记录"};
      const result = verdict[last?.shadow_decision];
      const pending = {queued: "正在后台核对最近一组", write_failed: "最近一组日志写入失败",
        queue_full: "后台队列已满，最近一组缺少记录", unavailable: "最近一组缺少记录"};
      set("hardware-cube-shape-audit", result
        ? `方块形状（仅记录） · 最近一次：${result}。抓取额外等待 0 秒。`
        : `方块形状（仅记录） · ${pending[last?.status] || "等待首组抓取定位"}。`);
    }
    const preparedTiming = workflow?.operation === "prepare"
      ? validPreactionScale(workflow?.telemetry?.preaction_speed_scale) ? workflow.telemetry
        : validPreactionScale(workflow?.result?.preaction_speed_scale) ? workflow.result : null
      : null;
    const plannedDuration = finite(preparedTiming?.planned_duration_s) && preparedTiming.planned_duration_s >= 0
      ? ` · 计划 ${preparedTiming.planned_duration_s.toFixed(1)} s` : "";
    set("hardware-preaction-speed", preparedTiming
      ? `本轮预动作${preactionScaleText(preparedTiming.preaction_speed_scale)}${plannedDuration}`
      : validPreactionScale(execution?.preaction_speed_scale)
      ? `下次预动作${preactionScaleText(execution.preaction_speed_scale)}` : "预动作倍率待读取");
    if (execution) {
      const legacy = execution.execution_mode === "legacy_planned";
      node("hardware-grasp-coordinated").disabled = legacy;
      if (legacy && !workflow?.busy) node("hardware-grasp-control-mode").value = "fixed";
      const selected = workflow?.grasp_control_mode || node("hardware-grasp-control-mode").value;
      const speed = finite(execution.arm_speed_rad_s) && finite(execution.waist_speed_rad_s)
        ? ` 手臂 / 腰部速度上限 ${execution.arm_speed_rad_s} / ${execution.waist_speed_rad_s} rad/s。` : "";
      const mapping = execution.localization_mode === "cube_center_fixed_offset"
        ? " 使用方块几何中心与固定手部偏移，沿用示教手腕姿态。" : execution.grasp_mapping === "taught_reference_se3"
        ? " 沿用示教参考，抓取方向随网络候选调整。" : "";
      const strategy = legacy ? "历史轨迹入口" : execution.execution_mode === "predictive_topdown" ? "预测式俯视抓取" : "连续跟踪抓取";
      set("hardware-execution-contract", `${strategy} · 第二步：${controlModeLabels[selected] || selected}。第一步是否转腰与第二步运动方式独立；提交抓取请求时锁定本轮选择。${speed}${mapping}`);
    }
    const inference = value.inference_status;
    set("hardware-inference-status", inference?.message ? `AnyGrasp 最近一次检查：${inference.message} 预动作可独立执行。` : "");
    const connected = value.connected === true;
    const fresh = connected && value.feedback_fresh === true;
    if (stopRequested) {
      if (column?.busy === true || column?.stage === "stopping") {
        set("hardware-stop-result", "停止已请求；等待立柱原控制器退出确认，机械臂释放状态单独核对。");
      } else if (column?.stop_confirmed === false) {
        set("hardware-stop-result", "立柱停止未获确认，请核对现场状态；不能仅凭机械臂停稳继续操作。");
      } else if (fresh && value.control_released === true) {
        set("hardware-stop-result", value.measured_stopped === true
          ? "已交还控制，关节反馈已停稳。" : "已交还控制；等待关节反馈停稳。");
      } else if (value.stop_status?.error) {
        set("hardware-stop-result", `停止交接未完成：${value.stop_status.error}`);
      }
    }
    set("hardware-connection", demoMode ? "演示反馈 · 非真机" : fresh ? "真机反馈新鲜" : connected ? "真机反馈已过期" : "等待真机连接");
    set("connection", demoMode ? "离线演示" : fresh ? "真机已连接" : "等待新鲜状态");
    set("hardware-backend", connected && typeof value.backend_state === "string" ? value.backend_state : "未知");
    set("hardware-released", fresh ? flag(value.control_released, "已释放", "未确认释放") : "未知 · 需新鲜反馈");
    set("hardware-stopped", fresh ? flag(value.measured_stopped, "反馈满足停稳条件", "尚未确认停稳") : "未知 · 需新鲜反馈");
    set("hardware-feedback-age", finite(value.lowstate_age) ? `${(value.lowstate_age * 1000).toFixed(0)} ms${fresh ? "" : " · 过期/不可用"}` : "未知");
    const liftSource = value.lift_reference_source || {};
    const staleLiftReference = !demoMode && liftSource.kind === "column_motion_result_snapshot"
      && liftSource.current_boot_verified !== true;
    const liftNote = demoMode ? "演示升柱参考，非实测"
      : liftSource.kind === "column_motion_result_snapshot"
      ? "本次开机升柱结果快照，非连续柱反馈"
      : liftSource.kind === "operator_reference" ? "操作者参考，非实测" : "来源未确认的参考值，非连续柱反馈";
    set("hardware-column", staleLiftReference
      ? `旧参考 ${millimeters(value.lift_reference_m)} · 待本次升柱确认，非连续柱反馈`
      : `${millimeters(value.lift_reference_m)} · ${liftNote}`);
    const baseline = value.baseline || {};
    set("hardware-baseline", `${baseline.label || "2026-10-25 仿真基线"}：肩距近边 ${centimeters(baseline.shoulder_gap_m)}，模型立柱 ${millimeters(baseline.column_raise_m)}。与当前真机参考分别显示。`);
    const onsite = value.onsite_observations || {};
    const measuredSite = onsite.source === "operator_measurement";
    const rotationConfirmed = measuredSite && onsite.rotation_clearance_confirmed === true && onsite.confirmation_scope === "rotation_only";
    const shoulderConfirmed = measuredSite && onsite.stationary_right_shoulder_clearance_operator_confirmed === true && onsite.stationary_right_shoulder_scope === "current_pose_right_arm_fixed";
    set("hardware-geometry", `现场尺寸${measuredSite ? "（操作者测量）" : ""}：肩距近边 ${centimeters(measuredSite ? onsite.shoulder_gap_m : null)}，带面离地 ${centimeters(measuredSite ? onsite.belt_top_height_m : null)}。${onsite.arm_table_clearance_operator_confirmed === true ? "操作者已确认左臂与桌面间隙，按现场看护方式联调。" : `${rotationConfirmed ? "操作者仅确认旋转不碰桌" : "旋转间隙尚未确认"}；实测起点到示教起点及完整预动作/抓取路径尚未核验。`}${shoulderConfirmed ? "操作者确认当前姿态右肩无实体接触（仅限右臂保持不动）。" : ""}`);
    const jointLabels = {torso_Joint: "腰部旋转", Yaw_Joint: "腰部俯仰", left_shoulder_pitch_joint: "左肩俯仰", left_shoulder_roll_joint: "左肩展开", left_shoulder_yaw_joint: "左肩旋转", left_elbow_joint: "左肘", left_wrist_roll_joint: "左腕 roll", left_wrist_pitch_joint: "左腕 pitch", left_wrist_yaw_joint: "左腕 yaw"};
    const joints = Object.entries(jointLabels).filter(([name]) => finite(value.measured_positions?.[name])).map(([name, label]) => `${label} ${value.measured_positions[name].toFixed(3)} rad`);
    set("hardware-joints", fresh ? joints.length ? joints.join("；") : "当前响应未包含关节角度。" : "反馈不可用或已过期，当前关节角度不作实测展示。");
    const prep = value.preaction_record;
    const prepLabels = {checking_measured_start:"检查实测起点",taking_control:"接管控制",executing_preaction:"执行预动作",orienting:"腰部转向入口",preaction_completed:"预动作完成",waist_verification_completed:"转腰验证完成",watching_green_belt:"保持观察姿态",observation_stopped:"观察已停止",stopped:"已停止"};
    const waistMeasured = finite(prep?.waist_measured_rad)
      ? `，结束时实测 ${(prep.waist_measured_rad*180/Math.PI).toFixed(1)}°` : "";
    const waistNote = prep?.preaction_mode === "without_waist"
      ? ` · 仅预动作 · 腰部保持起始角${finite(prep.waist_target_rad) ? ` ${(prep.waist_target_rad*180/Math.PI).toFixed(1)}°` : ""}${waistMeasured}`
      : finite(prep?.waist_target_rad) ? ` · 腰部目标 ${(prep.waist_target_rad*180/Math.PI).toFixed(1)}°${waistMeasured}` : "";
    const prepSpeedNote = validPreactionScale(prep?.preaction_speed_scale)
      ? ` · 预动作${preactionScaleText(prep.preaction_speed_scale)}${finite(prep.planned_duration_s) && prep.planned_duration_s >= 0 ? ` · 计划 ${prep.planned_duration_s.toFixed(1)} s` : ""}` : "";
    set("hardware-preaction-status", prep?.stage
      ? `最近真机${prep.motion_scope === "waist_only_current_arms_held" ? "转腰验证" : "预动作"}：${prepLabels[prep.stage] || prep.stage}${finite(prep.elapsed_s) ? ` · ${prep.elapsed_s.toFixed(1)} s` : ""}${waistNote}${prepSpeedNote}${prep.error ? ` · ${prep.error}` : ""}${value.control_released === true ? " · 当前控制已交还" : ""}`
      : "最近真机预动作：尚无执行记录。");
    const blockers = Array.isArray(value.blockers) ? value.blockers : [];
    node("hardware-blockers").replaceChildren(...blockers.filter(item => typeof item === "string").map(item => {
      const row = document.createElement("li");
      row.textContent = blockerLabels[item] || item;
      return row;
    }));
    const protection = value.protection || {}, policy = protection.policy || {};
    const actualPolicy = execution?.policy;
    set("hardware-protection-summary", actualPolicy?.source === "predictive_topdown_executor"
      ? "启动前复核最新目标并检查完整路径。移动方块在高位跟随时，若多帧确认领先预测，可沿带向前修正一次，最多 8 mm。遮挡时继续按当前轨迹运行，关节反馈、手部反馈和一键停止仍然有效。"
      : actualPolicy?.source === "continuous_executor"
      ? `当前连续执行：CAD 余量 ${millimeters(actualPolicy.mesh_clearance_m)}；末段预测时间上限 ${actualPolicy.occlusion_max_horizon_s} s，运动拟合预测半径上限 ${millimeters(actualPolicy.motion_fit_prediction_radius_m)}。目标观测新鲜度 ${actualPolicy.target_observation_max_age_s} s，计时从板端接收开始。拟合半径与仿真几何误差预算的定义不同。`
      : execution?.execution_mode === "legacy_planned" ? "当前使用历史固定腰轨迹入口；不具备连续腰臂跟随与末段遮挡预测。"
      : finite(policy.mesh_clearance_m)
      ? `共享预检参数：路径几何余量须大于 ${millimeters(policy.mesh_clearance_m)}；视觉采集至使用不超过 ${policy.camera_max_age_s} s；末段遮挡预测同时受 ${policy.occlusion_max_horizon_s} s 和 ${millimeters(policy.occlusion_max_error_m)} 约束。真机手臂 / 腰部限速保持 ${policy.hardware_arm_speed_limit_rad_s} / ${policy.hardware_waist_speed_limit_rad_s} rad/s。`
      : "等待保护配置；具体步骤状态见上方真实流程。");
    const debugRequestReceived = value.hardware_debug_request_received === true;
    const executorAuthorizationNote = "已收到本次真机调试请求；执行器尚未接入步骤授权";
    set("hardware-protection-stage", workflow
      ? "第一步先预张手再执行预动作；第二步三帧定位、一次推理、未来路径、启动前复核、锁定轨迹并抬升。步骤进度及故障以本页真实流程为准，第二步内部不新增批准点。"
      : `${debugRequestReceived ? executorAuthorizationNote + "。" : ""}等待真实执行器接入步骤状态。`);
    const stageBlockers = workflow ? [] : [...new Set([
      ...(protection.first_step?.blockers || []).map(reason => `第一步：${debugRequestReceived && reason === protection.first_step?.checks?.authorization?.reason ? executorAuthorizationNote : reason}`),
      ...(protection.second_step?.checks?.visual_tracking?.passed === false
        ? [`第二步：${protection.second_step.checks.visual_tracking.reason}`] : [])
    ])];
    node("hardware-protection-blockers").replaceChildren(...stageBlockers.map(reason => {
      const row = document.createElement("li"); row.textContent = reason; return row;
    }));
    const status = value.camera || {};
    const currentFrame = status.available === true && finite(status.frame_age_s) && status.frame_age_s >= 0 && status.frame_age_s <= 1;
    const cameraLabels = {running: "观察中", stopped: "已停止观察", idle: "未开始观察", warming: "预热中", starting: "启动中", error: "观察异常", unavailable: "不可用"};
    set("hardware-camera-status", `真实相机：${cameraLabels[status.status] || status.status || "状态未知"} · ${finite(status.frame_age_s) ? `画面接收后 ${status.frame_age_s.toFixed(2)} s` : "画面年龄未知"}。第一步完成后自动启用同一相机流和绿色传送带检索。`);
    if (currentFrame) {
      if (!imagePending) {
        imagePending = true;
        camera.src = "/hardware-camera.jpg?t=" + Date.now();
        imageTimeout = setTimeout(() => clearCamera("真实相机图像读取超时，旧画面已隐藏。"), 2500);
      }
    } else clearCamera(status.available === true ? "画面已过期或时间未知，当前不可作为现场观察。" : "当前没有真实相机画面；第一步完成后自动启用观察，也可在视觉页检查相机服务。");
    const belt = value.green_belt;
    node("hardware-green-belt").hidden = !belt || typeof belt !== "object";
    if (belt && typeof belt === "object") {
      const detected = belt.status === "detected" || belt.detected === true || belt.found === true;
      const beltLabels = {ambiguous: "有多个候选，待确认", invalid: "检测暂不可用", unavailable: "检测暂不可用", not_found: "尚未确认"};
      const reasonLabels = {
        plane_search_budget_exhausted: "当前画面含多个绿色平面，尚不能唯一确认带面",
        multiple_green_planes: "当前画面含多个绿色平面，尚不能唯一确认带面",
        insufficient_green_points: "可用绿色深度点不足，请检查观察范围",
        frame_stale: "画面已过期，等待新的相机数据",
        camera_unavailable: "等待真实相机画面"
      };
      const reason = reasonLabels[belt.reason] || (typeof belt.reason === "string" && /[\u4e00-\u9fff]/.test(belt.reason) ? belt.reason.slice(0, 100) : "");
      set("hardware-green-belt", `绿色传送带：${detected ? "图像中已检测" : beltLabels[belt.status] || "尚未确认"}${reason ? ` · ${reason}` : ""}。图像识别不代表工位配准或可抓取。`);
    }
  }

  async function poll() {
    if (!active || pending || document.hidden) return;
    clearTimeout(timer);
    pending = true;
    const controller = new AbortController();
    const deadline = setTimeout(() => controller.abort(), 2500);
    try {
      const [contextResult, heightResult] = await Promise.allSettled([
        fetch("/api/hardware-context", {cache: "no-store", signal: controller.signal}),
        fetch("/api/hardware-grasp-height", {cache: "no-store", signal: controller.signal})
          .then(async response => {
            if (!response.ok) throw new Error(`高度状态 HTTP ${response.status}`);
            const result = await response.json();
            if (!result || typeof result !== "object" || Array.isArray(result)) throw new Error("高度状态格式错误");
            return result.grasp_height || result;
          })
      ]);
      graspHeight = heightResult.status === "fulfilled" ? heightResult.value
        : {...graspHeight, available:false, error:`抓取高度接口暂不可用：${heightResult.reason?.message || "读取失败"}`};
      if (contextResult.status === "rejected") throw contextResult.reason;
      const response = contextResult.value;
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const value = await response.json();
      if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("状态格式错误");
      if (active) render(value);
    } catch (error) {
      if (active) {
        statusAvailable = false;
        renderWorkflow(workflow);
        set("connection", "等待状态连接恢复");
        set("hardware-connection", "等待状态连接恢复");
        clearCamera("状态连接暂不可用，等待新的相机数据。");
        set("hardware-camera-status", `等待现场状态连接恢复：${error.message}。页面未发送停止请求；当前流程以控制器为准。`);
      }
    } finally {
      clearTimeout(deadline);
      pending = false;
      if (active && !document.hidden) timer = setTimeout(poll, 1000);
    }
  }
  document.addEventListener("visibilitychange", () => {
    clearTimeout(timer);
    if (!document.hidden) poll();
  });
  window.addEventListener("pagehide", () => { active = false; clearTimeout(timer); clearTimeout(imageTimeout); });
  poll();
})();
