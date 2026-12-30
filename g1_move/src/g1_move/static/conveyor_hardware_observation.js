"use strict";

(() => {
  if (window.location.pathname.replace(/\/+$/, "") !== "/hardware") return;
  const node = id => document.getElementById(id);
  const finite = value => typeof value === "number" && Number.isFinite(value);
  const point = value => Array.isArray(value) && value.length === 3 && value.every(finite);
  const xyz = value => point(value) ? value.map(v => v.toFixed(3)).join(" / ") + " m" : "待数据";
  const canvas = node("hardware-observation-cloud"), context = canvas.getContext("2d");
  const rgb = node("hardware-observation-rgb"), section = document.querySelector(".hardware-observation");
  const rgbOverlay = node("hardware-observation-rgb-overlay"), rgbContext = rgbOverlay.getContext("2d");
  const coordinateFrame = node("hardware-coordinate-frame");
  coordinateFrame.value = "AGV_link";
  const forecastSelect = node("hardware-forecast-horizon");
  forecastSelect.value = "1";
  const forecastHorizons = [1, 3, 5, 8];
  const selectedHorizon = () => forecastHorizons.includes(Number(forecastSelect.value)) ? Number(forecastSelect.value) : 1;
  const colors = ["#ffca69", "#6cbeef", "#e3a1db", "#8bde9f", "#e59782"];
  let shown = null, shownAt = 0, framePending = false, alive = true, pending = false, observationPollMs = 500;
  let generation = 0, fittedSession = null, telemetry = null, timer, ageTimer, imageTimer;
  let motionPreview = null, previewAt = 0, telemetryAt = 0;
  let editingState = {available: false, busy: true}, roiPending = false, selectingRoi = false;
  let draftRoi = null, draftSource = null, roiDrag = null, roiMessage = "", savedRoi = null, minimumRoiRevision = 0;
  let yaw = 2.25, pitch = .55, zoom = 1, center = [0, 0, 0], radius = .5, drag = null;
  const age = () => shown && finite(shown.receive_age_s) ? shown.receive_age_s + (performance.now() - shownAt) / 1000 : null;
  const current = () => shown?.current === true && finite(age()) && age() >= 0 && age() <= 1;
  const isTargetDetection = () => shown?.observation_kind === "target_detection";
  const cameraXYZ = value => `X = ${value[0].toFixed(3)} m · Y = ${value[1].toFixed(3)} m · Z = ${value[2].toFixed(3)} m`;
  const reasonLabel = value => ({insufficient_depth_points:"有效深度点不足", no_valid_depth:"候选区域没有有效深度", no_yellow_component:"未检测到黄色目标", target_not_found:"未检测到目标", ambiguous_target:"有多个候选，尚未确定目标", stale_observation:"观测已过期",
    insufficient_color_depth:"目标区域的有效深度点不足", insufficient_local_green_depth:"目标周围绿色带面的有效深度点不足",
    local_plane_not_supported:"目标附近尚未确认有效带面", insufficient_raised_color_depth:"目标高于带面的深度点不足",
    color_cluster_too_extended_for_this_object_trial:"目标区域过大，不符合本次方块尺寸", local_green_depth_does_not_support_plane:"周围绿色深度点未形成有效带面",
    no_local_green_support_under_color_cluster:"目标下方未找到绿色带面", multiple_supported_objects:"发现多个同色目标，等待确认唯一目标",
    no_color_component:"画面中未找到目标颜色"})[value] || value || "等待有效深度与目标定位";
  function positions() {
    const key = shown?.geometry?.frame === "torso_link" ? "center_torso_m" : shown?.geometry?.frame === "camera" || shown?.geometry?.frame === "camera_optical_frame" ? "center_camera_m" : null;
    const items = (shown?.localizations || []).filter(item => !isTargetDetection() ||
      (shown.detection?.status === "ready" && item.selected_target === true && item.state === "observed" &&
       item.sample_id === shown.sample_id && point(item.center_camera_m)));
    return items.map(item => ({...item, position: key ? item[key] : null}));
  }
  const sourceIdentity = value => value ? JSON.stringify([value.camera_serial, value.source_session, value.width, value.height]) : null;
  const roiRevision = value => Number.isInteger(value?.recognition_roi?.revision) ? value.recognition_roi.revision : 0;
  const frameEditable = () => editingState.available && !editingState.busy && current() && !rgb.hidden &&
    Number.isInteger(shown?.width) && shown.width > 0 && Number.isInteger(shown?.height) && shown.height > 0 &&
    typeof shown.camera_serial === "string" && shown.camera_serial.length > 0;
  const canEditRoi = () => !roiPending && frameEditable();
  function rgbGeometry() {
    if (!shown || !finite(shown.width) || !finite(shown.height) || shown.width <= 0 || shown.height <= 0) return null;
    const rect = rgb.getBoundingClientRect(), width = Math.max(1, rect.width), height = Math.max(1, rect.height);
    const scale = Math.min(width / shown.width, height / shown.height);
    return {rect, width, height, scale, offsetX: (width - shown.width * scale) / 2, offsetY: (height - shown.height * scale) / 2};
  }
  function coordinateGuide() {
    if (!current() || rgb.hidden) return null;
    const axes = shown.coordinate_axes;
    const requestedBase = coordinateFrame.value === "AGV_link";
    const matrix = requestedBase ? axes?.rotation_camera_from_base : axes?.rotation_camera_from_torso;
    const sameFrame = axes?.available === true && axes.sample_id === shown.sample_id &&
      typeof shown.camera_serial === "string" && axes.camera_serial === shown.camera_serial &&
      axes.projection_frame === "camera_optical_frame" && axes.torso_frame === "torso_link";
    const torso = coordinateFrame.value === "torso_link" && sameFrame && axes.torso_available === true &&
      Array.isArray(matrix) && matrix.length === 3 && matrix.every(point);
    const base = requestedBase && sameFrame && axes.base_frame === "AGV_link" && axes.base_available === true &&
      Array.isArray(matrix) && matrix.length === 3 && matrix.every(point);
    return {torso, base, requestedBase, requestedTorso: coordinateFrame.value === "torso_link",
      rotation: torso || base ? matrix : [[1,0,0],[0,1,0],[0,0,1]],
      calibrationStatus: torso || base ? axes.calibration_status : null};
  }
  function renderCoordinateStatus() {
    const guide = coordinateGuide();
    node("hardware-coordinate-axis-status").textContent = !guide
      ? "等待当前 RGB 图像；方向示意已隐藏。"
      : guide.base
        ? "固定基座方向：+X 远离机器人（跨带宽），+Y 向左（沿带），+Z 向上；与两轴偏置和预测方向一致，不随转腰改变。画面投影已配对同帧腰角；外参仍仅供方向参考。"
      : guide.requestedBase
        ? "固定基座方向暂不可用：等待与画面同帧的腰部反馈；暂不绘制基座轴。"
      : guide.torso
        ? "机身方向示意：X 前、Y 左、Z 上；机身随腰转动，与固定基座的传送带预测方向不同。" +
          (guide.calibrationStatus === "synthetic_demo" ? " 演示方向，不是真机外参。"
            : guide.calibrationStatus === "verified" ? "" : " 外参未核验，仅供方向参考。") +
          " 物体 XYZ 仍使用相机坐标。⊗ 向画面内，⊙ 向画面外。"
        : (guide.requestedTorso ? "机身方向暂不可用，显示相机方向。" : "相机方向示意：") +
          "X 向右、Y 向下、Z 向画面内（⊗）；仅表示方向，不是目标位置投影。";
  }
  function drawCoordinateGuide(geometry) {
    const guide = coordinateGuide();
    if (!guide || (guide.requestedBase && !guide.base)) return;
    const {offsetX, offsetY, scale} = geometry;
    const imageWidth = shown.width*scale, imageHeight = shown.height*scale;
    const sizing = Math.min(1, imageWidth/230, imageHeight/170);
    const panelWidth = 200*sizing;
    const x = offsetX+imageWidth-panelWidth-8*sizing, y = offsetY+8*sizing;
    rgbOverlay.hidden = false;
    rgbContext.save(); rgbContext.translate(x, y); rgbContext.scale(sizing, sizing);
    rgbContext.fillStyle = "rgba(8, 23, 28, .88)"; rgbContext.fillRect(0,0,200,138);
    rgbContext.font = "12px sans-serif"; rgbContext.fillStyle = "#edf6f3";
    rgbContext.fillText(`${guide.base ? "固定基座" : guide.torso ? "机身" : "相机"}坐标 · 方向示意`,8,18);
    const axisColors = ["#ff8278", "#84e9a0", "#79c7ff"], names = ["X","Y","Z"];
    const meanings = guide.base ? ["远","左","上"] : guide.torso ? ["前","左","上"] : ["右","下","内"];
    const origin = [48,70], length = 30;
    for (let i=0;i<3;i++) {
      // Rows are optical X/right, Y/down, Z/depth; columns are guide axes.
      const direction = guide.rotation.map(row => row[i]);
      const dx = direction[0]*length, dy = direction[1]*length;
      const depth = direction[2] > .15 ? " ⊗" : direction[2] < -.15 ? " ⊙" : "";
      rgbContext.strokeStyle = axisColors[i]; rgbContext.fillStyle = axisColors[i];
      rgbContext.lineWidth = 2; rgbContext.setLineDash([]);
      if (Math.hypot(dx,dy) >= 4) {
        const tx = origin[0]+dx, ty = origin[1]+dy, angle = Math.atan2(dy,dx);
        rgbContext.beginPath(); rgbContext.moveTo(...origin); rgbContext.lineTo(tx,ty);
        rgbContext.moveTo(tx-6*Math.cos(angle-.45),ty-6*Math.sin(angle-.45)); rgbContext.lineTo(tx,ty);
        rgbContext.lineTo(tx-6*Math.cos(angle+.45),ty-6*Math.sin(angle+.45)); rgbContext.stroke();
        rgbContext.fillText(names[i],tx+(dx < 0 ? -10 : 4),ty+(dy < 0 ? -4 : 12));
      } else {
        rgbContext.font = "20px sans-serif";
        rgbContext.fillText(direction[2] >= 0 ? "⊗" : "⊙",origin[0]-8,origin[1]+7);
        rgbContext.font = "12px sans-serif";
      }
      rgbContext.fillText(`+${names[i]} ${meanings[i]}${depth}`,102,49+i*22);
    }
    rgbContext.font = "10px sans-serif"; rgbContext.fillStyle = "#c4d9d5";
    rgbContext.fillText("⊗ 画面内   ⊙ 画面外",8,128);
    rgbContext.restore();
  }
  function roiPixel(event, clamp = false) {
    const geometry = rgbGeometry();
    if (!geometry) return null;
    const {rect, scale, offsetX, offsetY} = geometry;
    const x = (event.clientX - rect.left - offsetX) / scale, y = (event.clientY - rect.top - offsetY) / scale;
    if (!clamp && (x < 0 || y < 0 || x > shown.width || y > shown.height)) return null;
    return [Math.max(0, Math.min(shown.width, x)), Math.max(0, Math.min(shown.height, y))];
  }
  function updateDraft(event) {
    const end = roiPixel(event, true);
    if (!roiDrag || !end) return;
    const [x, y] = roiDrag.start;
    const bounds = [Math.floor(Math.min(x, end[0])), Math.floor(Math.min(y, end[1])), Math.ceil(Math.max(x, end[0])), Math.ceil(Math.max(y, end[1]))];
    draftRoi = bounds[2] > bounds[0] && bounds[3] > bounds[1] ? bounds : null;
  }
  function renderRoiControls() {
    if (draftSource && draftSource !== sourceIdentity(shown)) {draftRoi = null; draftSource = null; selectingRoi = false; roiDrag = null;}
    if (!canEditRoi()) {selectingRoi = false; roiDrag = null;}
    const settings = shown?.recognition_roi || savedRoi;
    const locked = !canEditRoi();
    node("hardware-recognition-roi-edit").disabled = locked;
    node("hardware-recognition-roi-edit").textContent = settings?.roi || draftRoi ? "重新框选识别区" : "框选识别区";
    node("hardware-recognition-roi-edit").setAttribute("aria-pressed", String(selectingRoi));
    node("hardware-recognition-roi-save").disabled = locked || !draftRoi || !!roiDrag;
    node("hardware-recognition-roi-clear").disabled = locked || !settings?.roi;
    rgbOverlay.setAttribute("data-editing", String(selectingRoi && !locked));
    const region = settings?.roi ? `当前识别区：(${settings.roi[0]}, ${settings.roi[1]}) — (${settings.roi[2]}, ${settings.roi[3]}) 像素。` : "当前识别范围：全图。";
    const hint = roiPending ? "正在保存识别区…" : editingState.busy ? "执行期间无法修改识别区。"
      : !editingState.available ? "等待执行器状态。" : !frameEditable() ? "等待新鲜的同帧 RGB 后可框选。"
      : selectingRoi ? "在 RGB 画面内拖动框选，虚线为待保存范围。" : draftRoi ? "虚线为待保存范围；点击保存后生效。" : "点击框选后，在 RGB 画面内拖动；蓝色实线为已生效范围。";
    node("hardware-recognition-roi-status").textContent = `${roiMessage ? roiMessage + " " : ""}${region} ${hint}`;
  }
  async function saveRecognitionRoi(roi) {
    if (!canEditRoi() || (roi !== null && (!draftRoi || roiDrag || draftSource !== sourceIdentity(shown)))) return;
    const source = sourceIdentity(shown);
    const body = {roi, image_size: [shown.width, shown.height], camera_serial: shown.camera_serial, source_session: shown.source_session};
    roiPending = true; roiMessage = ""; renderRoiControls(); drawRgb();
    try {
      const bootstrap = await fetch("/api/control-token", {cache: "no-store"});
      if (!bootstrap.ok) throw new Error("无法读取本页控制令牌");
      const {token} = await bootstrap.json();
      if (!frameEditable() || source !== sourceIdentity(shown)) throw new Error("当前图像或执行状态已变化，请重新框选");
      const response = await fetch("/api/hardware-recognition-roi", {method: "POST", cache: "no-store",
        headers: {"Content-Type": "application/json", "X-Control-Token": token}, body: JSON.stringify(body)});
      const result = await response.json();
      if (!response.ok || result.accepted !== true) throw new Error(result.reason || result.error || `HTTP ${response.status}`);
      if (!Number.isInteger(result.recognition_roi?.revision)) throw new Error("识别区保存响应缺少版本，请刷新核验");
      savedRoi = result.recognition_roi; minimumRoiRevision = Math.max(minimumRoiRevision, savedRoi.revision);
      draftRoi = null; draftSource = null; selectingRoi = false; roiDrag = null;
      telemetry = null; motionPreview = null; telemetryAt = 0; previewAt = 0;
      roiMessage = roi === null ? "已恢复全图识别。" : "识别区已保存。";
      clear("识别区已更新，等待按新范围分析的同帧 RGB-D。");
    } catch (error) {roiMessage = `保存失败：${error.message}`;}
    finally {roiPending = false; renderRoiControls(); drawRgb();}
  }
  function drawRgb() {
    const rect = rgb.getBoundingClientRect(), width = Math.max(1, rect.width), height = Math.max(1, rect.height);
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    rgbOverlay.width = Math.round(width * ratio); rgbOverlay.height = Math.round(height * ratio);
    rgbContext.setTransform(ratio, 0, 0, ratio, 0, 0); rgbContext.clearRect(0, 0, width, height);
    rgbOverlay.hidden = true;
    if (!shown || rgb.hidden) return;
    const sourceWidth = shown.width, sourceHeight = shown.height;
    if (!finite(sourceWidth) || !finite(sourceHeight) || sourceWidth <= 0 || sourceHeight <= 0) return;
    // The image uses object-fit: contain; source pixels must include its letterbox offset.
    const {scale, offsetX, offsetY} = rgbGeometry();
    const boundedBox = value => {
      if (!Array.isArray(value) || value.length !== 4 || !value.every(finite)) return null;
      const [x0,y0,x1,y1] = value;
      if (x0 < 0 || y0 < 0 || x1 <= x0 || y1 <= y0 || x1 > sourceWidth || y1 > sourceHeight) return null;
      return [offsetX+x0*scale, offsetY+y0*scale, (x1-x0)*scale, (y1-y0)*scale];
    };
    const settings = shown.recognition_roi;
    const applied = settings?.camera_serial === shown.camera_serial && settings?.image_size?.[0] === sourceWidth && settings?.image_size?.[1] === sourceHeight ? boundedBox(settings.roi) : null;
    if (applied) {
      const [x, y, w, h] = applied, imageWidth = sourceWidth * scale, imageHeight = sourceHeight * scale;
      rgbOverlay.hidden = false;
      rgbContext.fillStyle = "rgba(2, 12, 19, .56)";
      rgbContext.fillRect(offsetX, offsetY, imageWidth, y-offsetY);
      rgbContext.fillRect(offsetX, y+h, imageWidth, offsetY+imageHeight-y-h);
      rgbContext.fillRect(offsetX, y, x-offsetX, h);
      rgbContext.fillRect(x+w, y, offsetX+imageWidth-x-w, h);
      rgbContext.strokeStyle = "#69c9ff"; rgbContext.lineWidth = 2; rgbContext.setLineDash([]); rgbContext.strokeRect(x,y,w,h);
    }
    if (current() && draftRoi) {
      const draft = boundedBox(draftRoi);
      if (draft) {rgbOverlay.hidden = false; rgbContext.strokeStyle = "#a9e2ff"; rgbContext.lineWidth = 2; rgbContext.setLineDash([6,4]); rgbContext.strokeRect(...draft); rgbContext.setLineDash([]);}
    }
    if (selectingRoi && canEditRoi()) rgbOverlay.hidden = false;
    if (!current()) return;
    const mark = (item, accepted) => {
      const box = boundedBox(item.pixel_bounds);
      if (!box || (item.sample_id && item.sample_id !== shown.sample_id)) return;
      const [x,y,w,h] = box, color = accepted ? "#8bde9f" : "#ffba6a";
      rgbOverlay.hidden = false;
      rgbContext.strokeStyle = color; rgbContext.lineWidth = 2;
      rgbContext.setLineDash(accepted ? [] : [6,4]); rgbContext.strokeRect(x,y,w,h); rgbContext.setLineDash([]);
      const lines = accepted ? [`${item.object_class || "已定位目标"} · 相机坐标`, ...item.center_camera_m.map((v,i) => `${["X","Y","Z"][i]} = ${v.toFixed(3)} m`)]
        : ["候选目标 · 待确认", String(reasonLabel(item.reason || shown.detection?.reason || shown.detection?.reason_code))];
      const textWidth = Math.min(width-8, accepted ? 150 : 260), textHeight = lines.length*16+8;
      const left = Math.max(4, Math.min(width-textWidth-4, x));
      const top = Math.max(4, Math.min(height-textHeight-4, y >= textHeight+4 ? y-textHeight-3 : y+h+3));
      rgbContext.fillStyle = "rgba(10, 25, 25, .90)"; rgbContext.fillRect(left,top,textWidth,textHeight);
      rgbContext.font = "12px sans-serif"; rgbContext.fillStyle = color;
      lines.forEach((line,i) => rgbContext.fillText(line,left+5,top+16+i*16,textWidth-10));
    };
    positions().filter(item => point(item.center_camera_m)).forEach(item => mark(item, true));
    if (isTargetDetection()) (shown.candidates || []).filter(item => item.accepted === false || shown.detection?.status !== "ready").forEach(item => mark(item, false));
    drawCoordinateGuide(rgbGeometry());
  }
  function matchedTelemetry() {
    return current() && telemetry && telemetry.source_session === shown.source_session &&
      telemetry.sample_id === shown.sample_id && telemetry.frame_id === shown.geometry?.frame ? telemetry : null;
  }
  function previewEntries() {
    return [[telemetry?.motion_preview, telemetryAt], [motionPreview, previewAt]].filter(([value]) => value && typeof value === "object").map(([value, receivedAt]) => {
      const elapsed = finite(value.receive_age_s) ? value.receive_age_s + (performance.now() - receivedAt) / 1000 : null;
      const identity = typeof value.source_session === "string" && typeof value.sample_id === "string" &&
        Number.isInteger(value.source_seq) && typeof value.frame_id === "string";
      return {value, age: elapsed, fresh: identity && value.current === true && finite(elapsed) && elapsed >= 0 && elapsed <= 1};
    });
  }
  function selectedPreview() {
    const entries = previewEntries();
    return entries.find(entry => entry.fresh) || entries[0] || null;
  }
  function receivedPreview(value, previous, receivedAt) {
    if (!value || typeof value !== "object" || (minimumRoiRevision > 0 && (!Number.isInteger(value.recognition_roi_revision) || value.recognition_roi_revision < minimumRoiRevision))) return null;
    if (previous && value.source_session === previous.source_session && value.sample_id === previous.sample_id &&
        value.frame_id === previous.frame_id && finite(value.receive_age_s) && finite(previous.receive_age_s)) {
      return {...value, receive_age_s: Math.max(value.receive_age_s, previous.receive_age_s + (performance.now() - receivedAt) / 1000)};
    }
    return value;
  }
  function forecastPoint(value) {
    const forecasts = value?.display_predictions;
    if (!forecasts || forecasts.display_only !== true || forecasts.frame_id !== value.frame_id || forecasts.source_seq !== value.source_seq) return null;
    return Array.isArray(forecasts.points) ? forecasts.points.find(item => item.horizon_s === selectedHorizon()) || null : null;
  }
  function matchedForecast() {
    const match = previewEntries().find(({value, fresh}) => fresh && current() && value.source_session === shown.source_session &&
      value.sample_id === shown.sample_id && value.frame_id === shown.geometry?.frame &&
      value.source_seq === (shown.source_seq ?? shown.seq ?? Number(shown.sample_id?.split(":").at(-1))) && forecastPoint(value));
    if (match) return forecastPoint(match.value);
    const matched = matchedTelemetry(), forecasts = matched?.display_predictions;
    if (!forecasts || forecasts.display_only !== true || forecasts.frame_id !== shown?.geometry?.frame) return null;
    // The outer sample/session/frame identity is mandatory. The source sequence must also
    // agree with the executor telemetry; an explicitly mismatched sequence never falls back.
    const sourceSeq = matched.source_seq ?? shown?.source_seq ?? shown?.seq ?? Number(shown?.sample_id?.split(":").at(-1));
    if (!Number.isInteger(sourceSeq) || forecasts.source_seq !== sourceSeq) return null;
    return Array.isArray(forecasts.points) ? forecasts.points.find(item => item.horizon_s === selectedHorizon()) || null : null;
  }
  function validForecast(value) {
    return value?.status === "ok" && point(value.position_m) && finite(value.uncertainty_m) && value.uncertainty_m >= 0;
  }
  function renderForecast() {
    const preview = selectedPreview(), horizon = selectedHorizon();
    const predicted = preview ? (preview.fresh ? forecastPoint(preview.value) : null) : matchedForecast();
    const reasons = {no_fit:"运动拟合尚未就绪", unavailable:"运动拟合尚未就绪", stale:"源帧已过期", stale_source:"源帧已过期", stale_observation:"源帧已过期", uncertain:"预测不确定度过大",
      waiting_motion_direction:"等待视觉确认移动方向", direction_unavailable:"等待视觉确认移动方向", three_valid_locations_required:"等待三次连续定位", insufficient_reliable_observations:"等待更多连续观测", insufficient_observation_span:"等待足够的观测时间", no_reliable_observations:"等待可靠物体定位"};
    const reason = preview && !preview.fresh ? "观测帧已过期或不可用" : preview?.value.direction_status === "waiting" && !Object.hasOwn(preview.value, "manual_direction") ? "等待视觉确认移动方向"
      : reasons[predicted?.reason] || reasons[preview?.value.reason] || reasons[predicted?.status] || "等待同帧、同坐标系的有效运动拟合";
    const source = preview?.fresh ? ` · ${preview.value.sample_id} · ${preview.value.frame_id} · 接收后 ${preview.age.toFixed(2)} s` : "";
    node("hardware-forecast-status").textContent = validForecast(predicted)
      ? `未来 +${horizon} s：${xyz(predicted.position_m)} · 不确定度半径 ${(predicted.uncertainty_m * 1000).toFixed(0)} mm${source} · 仅显示，不改变执行目标。`
      : `未来 +${horizon} s：无可用预测 · ${reason}${source}。仅显示。`;
    const value = preview?.value, fresh = preview?.fresh;
    const unavailable = preview ? "观测已过期或不可用" : "等待连续观测";
    node("hardware-motion-visual-speed").textContent = fresh && finite(value.visual_speed_cm_s) ? `${value.visual_speed_cm_s.toFixed(1)} cm/s` : fresh ? "实测待积累（不影响手填预测）" : unavailable;
    const velocityLabel = {manual:"手动设置", vision:"视觉实测"}[value?.velocity_source] || "来源未知";
    node("hardware-motion-prediction-speed").textContent = fresh && finite(value.prediction_speed_cm_s)
      ? `${value.prediction_speed_cm_s.toFixed(1)} cm/s · ${velocityLabel}` : unavailable;
    const directionNames = {robot_left:"向左（+Y）", robot_right:"向右（−Y）", robot_forward:"远离基座（+X）", robot_backward:"靠近基座（−X）"};
    node("hardware-motion-direction").textContent = !fresh ? unavailable : value.direction_status === "stationary" ? "静止 · 无需移动方向"
      : value.direction_status === "manual" && directionNames[value.manual_direction] && value.direction_reference_frame === "AGV_link" && point(value.direction_vector)
        ? `手填 ${directionNames[value.manual_direction]} · AGV_link；当前 ${value.frame_id} 方向 [${value.direction_vector.map(x => x.toFixed(2)).join(", ")}]`
      : value.direction_status === "observed" && point(value.direction_vector) ? `观测方向 [${value.direction_vector.map(x => x.toFixed(2)).join(", ")}] · ${value.frame_id}` : "等待可靠方向";
    const directionNote = Object.hasOwn(value || {}, "manual_direction") ? `方向由用户指定，以固定基座为准、不随转腰；${fresh && value.direction_status === "manual" && point(value.direction_vector) ? "显示方向已按本帧姿态换算" : "等待本帧姿态与定位"}。` : "方向由观测确定。";
    node("hardware-motion-source").textContent = preview ? `${value.sample_id || "帧号未知"} · ${value.frame_id || "坐标系未知"} · ${finite(preview.age) ? `接收后 ${preview.age.toFixed(2)} s` : "年龄未知"} · ${fresh ? "当前观测" : "已过期或不可用"}。视觉速度与预测采用速度分别显示；${directionNote}`
      : "等待相机观测；速度与预测可在抓取开始前显示。";
  }
  function fit() {
    const geometry = shown?.geometry || {};
    const matched = matchedTelemetry(), predicted = matchedForecast();
    const overlays = [matched?.target_position_m, matched?.tcp_position_m,
      validForecast(predicted) ? predicted.position_m : null];
    const points = [...(geometry.points || []), ...(geometry.clusters || []).flatMap(c => c.points || []), ...overlays].filter(point);
    if (!points.length) return;
    const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
    for (const p of points) for (let i = 0; i < 3; i++) {low[i] = Math.min(low[i], p[i]); high[i] = Math.max(high[i], p[i]);}
    center = low.map((v, i) => (v + high[i]) / 2);
    radius = Math.max(.03, Math.hypot(...high.map((v, i) => v - low[i])) / 2);
    zoom = 1;
  }
  function draw() {
    drawRgb();
    const rect = canvas.getBoundingClientRect(), width = Math.max(1, rect.width), height = Math.max(1, rect.height);
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(width * ratio); canvas.height = Math.round(height * ratio);
    context.setTransform(ratio, 0, 0, ratio, 0, 0); context.clearRect(0, 0, width, height);
    const geometry = shown?.geometry;
    node("hardware-observation-empty").hidden = !!(geometry?.points?.length || geometry?.clusters?.some(c => c.points?.length));
    if (!geometry) return;
    const scale = Math.min(width, height) * .4 / radius * zoom;
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const project = p => {const [x, y, z] = p.map((v, i) => v - center[i]); return [width / 2 + (-sy * x + cy * y) * scale, height / 2 - (-sp * cy * x - sp * sy * y + cp * z) * scale, cp * cy * x + cp * sy * y + sp * z];};
    const dots = [];
    (geometry.points || []).forEach((p, i) => {if (point(p)) dots.push({p: project(p), color: point(geometry.colors?.[i]) ? `rgb(${geometry.colors[i].map(v => Math.round(Math.max(0, Math.min(1, v)) * 255)).join(",")})` : "#a1b2a4", size: 1.7});});
    if (node("hardware-observation-clusters").checked) (geometry.clusters || []).forEach((cluster, i) => (cluster.points || []).forEach(p => {if (point(p)) dots.push({p: project(p), color: colors[i % colors.length], size: 2.2});}));
    dots.sort((a, b) => b.p[2] - a.p[2]);
    for (const dot of dots) {context.fillStyle = dot.color; context.fillRect(dot.p[0], dot.p[1], dot.size, dot.size);}
    const marker = (position, label, color) => {
      if (!point(position)) return;
      const [x, y] = project(position); context.strokeStyle = color; context.lineWidth = 2;
      context.beginPath(); context.moveTo(x - 6, y); context.lineTo(x + 6, y); context.moveTo(x, y - 6); context.lineTo(x, y + 6); context.stroke();
      context.fillStyle = color; context.font = "12px sans-serif"; context.fillText(label, x + 8, y - 8);
    };
    if (current()) positions().forEach((item, i) => marker(item.position, item.track_id || item.id || "观测", colors[i % colors.length]));
    const matched = matchedTelemetry();
    if (matched) {
      marker(matched.target_position_m, "执行目标", "#ffd566");
      marker(matched.predicted_position_m, "执行预测", "#f0bd82");
      marker(matched.tcp_position_m, "TCP", "#5ed6ee");
    }
    const predicted = matchedForecast();
    if (validForecast(predicted)) {
      const [x, y] = project(predicted.position_m);
      context.save(); context.strokeStyle = "#f09af6"; context.lineWidth = 1.5; context.setLineDash([4, 4]);
      context.beginPath(); context.arc(x, y, Math.max(2, predicted.uncertainty_m * scale), 0, 2 * Math.PI); context.stroke();
      if (point(matched?.target_position_m)) {
        const [startX, startY] = project(matched.target_position_m);
        context.beginPath(); context.moveTo(startX, startY); context.lineTo(x, y); context.stroke();
      }
      context.restore();
      marker(predicted.position_m, `+${selectedHorizon()} s · 仅显示`, "#f09af6");
    }
  }
  function renderLabels() {
    renderRoiControls();
    renderCoordinateStatus();
    const fresh = current();
    section.setAttribute("data-stale", String(!!shown && !fresh));
    renderForecast();
    if (!shown) return;
    node("hardware-observation-frame").textContent = `${shown.sample_id} · ${shown.geometry?.frame || "坐标系未知"}`;
    node("hardware-observation-status").textContent = `${fresh ? "当前分析帧" : "历史分析帧 · 等待更新"} · RGB 与点云帧号一致 · 接收后 ${finite(age()) ? age().toFixed(2) + " s" : "未知"}${finite(shown.processing_ms) ? " · 处理 " + shown.processing_ms.toFixed(0) + " ms" : ""}。接收年龄不包含未核验的采集与传输时延。`;
    const items = positions();
    const listed = isTargetDetection() ? items : items.filter(item => point(item.position));
    node("hardware-observation-objects").replaceChildren(...listed.map(item => {
      const label = document.createElement("span");
      label.className = "hardware-target-position";
      label.textContent = isTargetDetection()
        ? `${item.object_class || "目标"} · ${fresh ? cameraXYZ(item.center_camera_m) : "历史帧，当前 XYZ 不可用"} · 相机坐标系（camera_optical_frame）`
        : `${item.track_id || item.id || "观测物体"} · ${fresh && point(item.position) ? xyz(item.position) : "本帧位置不可用"}`;
      return label;
    }));
    const detection = shown.detection;
    const failureStage = {depth:"深度定位", color:"颜色检测", segmentation:"区域分割", frame:"图像采样", calibration:"相机参数"}[detection?.failure_stage] || detection?.failure_stage;
    node("hardware-observation-detection").textContent = !fresh ? "历史帧 · 当前识别框与 XYZ 已隐藏，等待新观测。"
      : isTargetDetection() ? (items.length ? `${items[0].object_class || "当前目标"}定位成功 · RGB 绿色实线框与相机 XYZ 来自同一采样帧。`
        : `目标定位未完成 · ${reasonLabel(detection?.reason || detection?.reason_code)}${failureStage ? ` · 环节：${failureStage}` : ""}。橙色虚线仅表示候选，不提供 XYZ。`)
        : "当前为点云观测；仅显示有有效位置的物体。";
    const matched = matchedTelemetry();
    node("hardware-observation-target").textContent = matched
      ? `执行目标 ${xyz(matched.target_position_m)} · 执行预测 ${xyz(matched.predicted_position_m)} · TCP ${xyz(matched.tcp_position_m)}`
      : "执行目标 / 执行预测 / TCP：等待执行器提供同帧、同坐标系数据。";
    node("hardware-observation-coordinates").textContent = isTargetDetection()
      ? "物体 XYZ 使用相机坐标系（camera_optical_frame）：X 向画面右方、Y 向下、Z 沿相机前方，单位 m。识别框与定位使用同一帧；目标定位不等于抓取已规划成功。"
      : `坐标系：${shown.geometry?.frame || "未知"}。观测分簇不等同于已选抓取目标。${shown.coordinate_warning || ""}`;
  }
  function clear(message) {
    generation++; framePending = false; clearTimeout(imageTimer); shown = null;
    rgb.hidden = true; rgb.removeAttribute("src");
    node("hardware-observation-frame").textContent = "等待真实采样";
    node("hardware-observation-status").textContent = message;
    node("hardware-observation-target").textContent = "执行目标 / 执行预测 / TCP：待数据。";
    node("hardware-observation-detection").textContent = "暂无当前识别帧；等待目标定位。";
    node("hardware-observation-objects").replaceChildren(); renderRoiControls(); renderCoordinateStatus(); renderForecast(); draw();
  }
  function adoptRoiSettings(value) {
    if (!value.recognition_roi) return;
    savedRoi = value.recognition_roi;
    if (roiRevision(value) <= minimumRoiRevision) return;
    minimumRoiRevision = roiRevision(value);
    telemetry = null;
    if (!Number.isInteger(motionPreview?.recognition_roi_revision) || motionPreview.recognition_roi_revision < minimumRoiRevision) motionPreview = null;
  }
  function queue(value, requestedAt) {
    if (value?.available === true && roiRevision(value) < minimumRoiRevision) return;
    if (value?.available !== true || typeof value.sample_id !== "string" || typeof value.source_session !== "string") {clear("现有相机流没有可显示的分析帧；可在视觉页开始观察。"); return;}
    if (shown?.sample_id === value.sample_id && shown?.source_session === value.source_session) {
      const previousAge = finite(shown.receive_age_s) ? shown.receive_age_s + Math.max(0, requestedAt-shownAt)/1000 : null;
      adoptRoiSettings(value);
      shown = {...value, receive_age_s: finite(previousAge) && finite(value.receive_age_s) ? Math.max(previousAge,value.receive_age_s) : value.receive_age_s};
      shownAt = requestedAt; renderLabels(); draw(); return;
    }
    if (framePending) return;
    // The image URL is constructed here from its identity, never accepted as an arbitrary URL.
    const image = new Image(), issued = generation;
    framePending = true;
    image.onload = () => {
      if (!alive || issued !== generation) return;
      clearTimeout(imageTimer); framePending = false;
      adoptRoiSettings(value);
      shown = value; shownAt = requestedAt; rgb.src = image.src; rgb.hidden = false;
      if (fittedSession !== value.source_session) {fit(); fittedSession = value.source_session;}
      renderLabels(); draw();
    };
    image.onerror = () => {if (issued === generation) clear("同帧 RGB 已过期或读取失败，等待下一帧。 ");};
    imageTimer = setTimeout(() => {if (issued === generation) clear("同帧 RGB 读取超时，等待下一帧。");}, 2000);
    image.src = "/hardware-observation.jpg?id=" + encodeURIComponent(value.sample_id);
  }
  async function poll() {
    if (!alive || pending || document.hidden) return;
    pending = true;
    const controller = new AbortController(), timeout = setTimeout(() => controller.abort(), 2000);
    const requestedAt = performance.now(), issued = generation;
    try {
      const response = await fetch("/api/hardware-observation", {cache: "no-store", signal: controller.signal});
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const value = await response.json();
      observationPollMs = value?.observation_kind === "target_detection" ? 200 : 500;
      if (alive && issued === generation) queue(value, requestedAt);
    } catch (error) {if (alive && issued === generation) clear(`真实 RGB-D 观察暂不可用：${error.message}`);}
    finally {clearTimeout(timeout); pending = false; if (alive) timer = setTimeout(poll, observationPollMs);}
  }
  window.G1HardwareObservation = {
    setEditingState(value) {editingState = {available: value?.available === true, busy: value?.busy !== false}; renderRoiControls(); drawRgb();},
    setTelemetry(value) {
      const preview = receivedPreview(value?.motion_preview, telemetry?.motion_preview, telemetryAt);
      telemetry = value && typeof value === "object" ? {...value, motion_preview: preview} : null;
      telemetryAt = performance.now(); renderLabels(); draw();
    },
    setMotionPreview(value) {motionPreview = receivedPreview(value, motionPreview, previewAt); previewAt = performance.now(); renderLabels(); draw();}
  };
  node("hardware-recognition-roi-edit").addEventListener("click", () => {
    if (!canEditRoi()) return;
    selectingRoi = true; draftRoi = null; roiDrag = null; draftSource = sourceIdentity(shown); roiMessage = "";
    renderRoiControls(); drawRgb();
  });
  node("hardware-recognition-roi-save").addEventListener("click", () => {
    if (!node("hardware-recognition-roi-save").disabled && draftRoi) return saveRecognitionRoi(draftRoi);
  });
  node("hardware-recognition-roi-clear").addEventListener("click", () => {
    if (!node("hardware-recognition-roi-clear").disabled) return saveRecognitionRoi(null);
  });
  rgbOverlay.addEventListener("pointerdown", event => {
    if (!canEditRoi() || !selectingRoi || (event.button !== undefined && event.button !== 0)) return;
    const start = roiPixel(event); if (!start) return;
    event.preventDefault(); roiDrag = {start, pointerId: event.pointerId}; draftRoi = null;
    rgbOverlay.setPointerCapture(event.pointerId); renderRoiControls(); drawRgb();
  });
  rgbOverlay.addEventListener("pointermove", event => {
    if (!roiDrag || roiDrag.pointerId !== event.pointerId || !canEditRoi()) return;
    updateDraft(event); renderRoiControls(); drawRgb();
  });
  rgbOverlay.addEventListener("pointerup", event => {
    if (!roiDrag || roiDrag.pointerId !== event.pointerId) return;
    if (canEditRoi()) updateDraft(event); else draftRoi = null;
    roiDrag = null; selectingRoi = false; rgbOverlay.releasePointerCapture(event.pointerId); renderRoiControls(); drawRgb();
  });
  for (const type of ["pointercancel", "lostpointercapture"]) rgbOverlay.addEventListener(type, () => {
    if (!roiDrag) return;
    roiDrag = null; draftRoi = null; selectingRoi = false; renderRoiControls(); drawRgb();
  });
  forecastSelect.addEventListener("change", () => {renderForecast(); fit(); draw();});
  coordinateFrame.addEventListener("change", () => {renderCoordinateStatus(); drawRgb();});
  node("hardware-observation-fit").addEventListener("click", () => {fit(); draw();});
  node("hardware-observation-clusters").addEventListener("change", draw);
  canvas.addEventListener("pointerdown", event => {drag = [event.clientX, event.clientY]; canvas.setPointerCapture(event.pointerId);});
  canvas.addEventListener("pointermove", event => {if (!drag) return; yaw += (event.clientX - drag[0]) * .008; pitch = Math.max(-1.45, Math.min(1.45, pitch + (event.clientY - drag[1]) * .008)); drag = [event.clientX, event.clientY]; draw();});
  for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) canvas.addEventListener(type, () => {drag = null;});
  canvas.addEventListener("wheel", event => {event.preventDefault(); zoom = Math.max(.25, Math.min(12, zoom * Math.exp(-event.deltaY * .001))); draw();}, {passive: false});
  canvas.addEventListener("keydown", event => {if (event.key === "Home") {event.preventDefault(); fit(); draw();}});
  window.addEventListener("resize", draw);
  if (typeof ResizeObserver === "function") new ResizeObserver(drawRgb).observe(rgb);
  document.addEventListener("visibilitychange", () => {if (!document.hidden) {clearTimeout(timer); poll();}});
  window.addEventListener("pagehide", () => {alive = false; generation++; clearTimeout(timer); clearTimeout(ageTimer); clearTimeout(imageTimer);});
  function updateAge() {if (!alive) return; if (!document.hidden) {renderLabels(); draw();} ageTimer = setTimeout(updateAge, 250);}
  poll(); updateAge();
})();
