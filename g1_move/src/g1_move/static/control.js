(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const clientId = globalThis.crypto?.randomUUID?.() || `page-${Date.now()}-${Math.random().toString(36).slice(2)}`;
  const groupLabels = {body: '身体', left: '左臂', right: '右臂'};
  let token = null, axes = [], state = null, selected = null, group = 'body', speed = 0.5;
  let connected = false, lease = null, epoch = null, seq = 0, generation = 0;
  let queue = Promise.resolve(), enablePending = false, stopping = false, stopRequest = 0;
  let active = null, intentVersion = 0, movementPending = false, heartbeatPending = false;
  let localReason = '', frameAt = 0, frameCount = 0, frameWindow = performance.now();
  let camera = {azimuth: 135, elevation: -14, distance: 2.65}, defaultCamera = {...camera};
  let cameraDirty = false, cameraPending = false, cameraDrag = null;
  let sessionMode = null, hardwarePending = null, hardwareAwaiting = null, hardwareRequestVersion = 0;
  let precisionBeginPending = false, precisionBeginGeneration = null;
  let precisionPreparePending = false, precisionPrepareGeneration = null;
  let precisionHoldPending = false, precisionHoldGeneration = null;
  let precisionRestorePending = false, precisionRestoreGeneration = null;
  const axisRows = new Map();

  function isHardware() { return sessionMode === 'hardware'; }
  function hardwareBusy() { return Boolean(hardwarePending || state?.operation); }
  function precisionActive() { return isHardware() && state?.precision_experiment?.active === true; }
  function precisionLocked() { return precisionPreparePending || state?.precision_runtime?.preparing === true || precisionRestorePending || precisionHoldPending || precisionBeginPending || precisionActive() || (isHardware() && state?.precision_experiment?.requires_recovery === true); }
  function precisionNeedsStop() { return (precisionPreparePending && precisionPrepareGeneration === generation) || (precisionRestorePending && precisionRestoreGeneration === generation) || (precisionHoldPending && precisionHoldGeneration === generation) || precisionActive() || (precisionBeginPending && precisionBeginGeneration === generation); }
  function upperProfile(profile) {
    return profile?.strategy_kind === 'upper' && profile.allow_tracking === true && profile.allow_restore === false;
  }
  function precisionPrepared() {
    const runtime = state?.precision_runtime;
    return runtime?.prepared === true && runtime.epoch === state?.epoch &&
      runtime.profile_id === state?.precision_profile?.profile_id && state?.backend_state === 'ARMED';
  }
  function precisionProfile() {
    const profile = isHardware() ? state?.precision_profile : null;
    if (!profile || typeof profile.profile_id !== 'string' || !profile.profile_id) return null;
    if (upperProfile(profile)) return profile;
    if (profile.allow_restore !== false && !restoreProfile(profile)) return null;
    for (const [key, value] of Object.entries({delta_tau_nm: .5, ff_rate_nm_s: .2, q_reference_delta_rad: -.0125})) {
      if (!Number.isFinite(profile[key]) || Math.abs(profile[key] - value) > 1e-12) return null;
    }
    return profile;
  }
  function restoreProfile(profile) {
    const expected = {delta_tau_nm:.5, ff_rate_nm_s:.2, q_reference_delta_rad:-.0125,
      restore_delta_rad:.0125, restore_q_rate_rad_s:.005, restore_ideal_torque_rate_nm_s:.2,
      restore_phase_deadline_s:6, restored_hold_s:20, max_total_duration_s:50};
    return profile?.allow_restore === true && profile.stage_plan === 'manual_A_then_B' &&
      Object.entries(expected).every(([k,v]) => Number.isFinite(profile[k]) && Math.abs(profile[k]-v) <= 1e-12);
  }
  function canPrepareRestore() {
    const exp = state?.precision_experiment, profile = precisionProfile(), upper = upperProfile(profile);
    return Boolean((upper || restoreProfile(profile)) && connected && freshFrame() && !document.hidden &&
      state?.backend_state === 'ARMED' && state?.feedback_fresh === true &&
      exp?.active === true && exp.requires_recovery !== true && exp.phase === (upper ? 'ready_to_track' : 'ready_to_restore') &&
      typeof exp.run_id === 'string' && exp.run_id && !precisionRestorePending && !precisionBeginPending &&
      !precisionPreparePending && !precisionHoldPending && !hardwareBusy() && !enablePending && !stopping && !lease && !active &&
      !state?.owner && !state?.lease && state?.status === 'locked');
  }
  function canPreparePrecision() {
    return Boolean(upperProfile(precisionProfile()) && precisionProfile().consumed !== true &&
      !precisionPrepared() && connected && freshFrame() && !document.hidden &&
      state?.backend_state === 'ARMED' && state?.feedback_fresh === true && !precisionLocked() &&
      !hardwareBusy() && !enablePending && !stopping && !lease && !active &&
      !state?.owner && !state?.lease && state?.status === 'locked');
  }
  function canRestorePrecision() { return canPrepareRestore() && $('precisionReady').checked; }
  function canBeginPrecision() {
    return Boolean(precisionProfile() && precisionProfile().consumed !== true && connected && freshFrame() && !document.hidden &&
      (!upperProfile(precisionProfile()) || precisionPrepared()) &&
      state?.backend_state === 'ARMED' && state?.feedback_fresh === true &&
      state?.precision_experiment?.entry?.qualified === true && !precisionLocked() &&
      !hardwareBusy() && !enablePending && !stopping && !lease && !active &&
      !state?.owner && !state?.lease && state?.status === 'locked' && $('precisionReady').checked);
  }
  function precisionFailureText(reason) {
    const text = typeof reason === 'string' ? reason : '';
    if (text.includes('pending experiment computation expired')) return '计算或等待提交超过 50 毫秒，或时钟回退，已锁定更新。';
    if (text.includes('refreshed update interval exceeds experiment bound')) return '提交前复核发现更新间隔超出试验允许上限，已锁定后续更新。';
    if (text.includes('update interval exceeds experiment bound')) return '更新间隔超出试验允许上限，已锁定后续更新。';
    if (text.includes('update interval exceeds limit') || text.includes('upper final commit interval exceeds limit')) {
      const dt = text.match(/\bdt_s=([0-9.]+)/);
      const limit = text.match(/\bmax_dt_s=([0-9.]+)/);
      const measured = dt && limit ? `本次 ${(Number(dt[1]) * 1000).toFixed(1)} 毫秒，上限 ${(Number(limit[1]) * 1000).toFixed(0)} 毫秒。` : '';
      return `板端精度更新间隔超时，已锁定后续更新。${measured}`;
    }
    if (text.includes('experiment phase deadline exceeded')) return '本次试验阶段超时，已锁定后续更新。';
    if (text.includes('experiment total') || text.includes('non-monotonic')) return '试验总时限或时钟连续性检查未通过，已锁定后续更新。';
    return '试验已中断并锁定更新；具体原因保存在运行记录中。';
  }
  function precisionEntryText() {
    const entry = state?.precision_experiment?.entry;
    const kind = entry?.entry_kind || precisionProfile()?.entry_kind;
    const label = name => axes.find(axis => axis.name === name)?.label || name;
    const duration = Number.isFinite(entry?.raw_command_overlap_s) ? entry.raw_command_overlap_s.toFixed(2) : '—';
    const required = Number.isFinite(entry?.required_duration_s) ? entry.required_duration_s.toFixed(1) : '3.0';
    if (kind === 'strict_raw_static') {
      const raw = entry?.raw_static, reasons = raw?.current_reasons?.length ? raw.current_reasons : raw?.last_reset_reasons || [];
      const detail = reasons.map(reason => reason.startsWith('raw_dq_exceeded_') ?
        `${label(reason.slice('raw_dq_exceeded_'.length))}原始速度越界` :
        reason === 'raw_receive_gap' ? '原始反馈间隔过大' : reason).join('、');
      return `尚未准入：全16轴原始速度须连续${required}秒不超过0.03 rad/s；合格重叠${duration}秒。` +
        (detail ? `当前或最近中断：${detail}。` : '等待完整原始状态窗口。');
    }
    if (kind === 'bounded_support_transfer') {
      const blockers = Object.entries(entry?.blocked_joints || {}).slice(0, 3).map(([name, item]) => {
        const details = [];
        if (item.reasons?.includes('encoder_position_span_exceeds_budget')) {
          details.push(`角度跨度${item.q_span_rad.toFixed(5)}>${entry.q_span_budget_rad.toFixed(5)} rad`);
        }
        if (item.reasons?.includes('raw_speed_peak_exceeds_declared_limit')) {
          details.push(`速度峰值${item.raw_dq_peak_abs_rad_s.toFixed(4)}>${item.raw_speed_limit_rad_s.toFixed(3)} rad/s`);
        }
        return details.length ? `${label(name)}：${details.join('，')}` : '';
      }).filter(Boolean);
      const reasons = entry?.diagnostic_reasons || [];
      return `尚未准入：指令不变与原始保持窗口${duration}/${required}秒。` +
        (blockers.length ? `未通过：${blockers.join('；')}。` :
          reasons.length ? `原始反馈窗口未通过：${reasons.join('；')}。` :
          '还需完整窗口内各轴角度跨度及速度峰值通过检查。');
    }
    return `尚未满足板端准入：${entry?.reason || '等待完整原始状态与保持指令记录'}。`;
  }
  function renderPrecision() {
    const profile = precisionProfile(), experiment = state?.precision_experiment, upper = upperProfile(profile);
    $('precisionPanel').hidden = !profile && !precisionLocked();
    $('precisionReady').disabled = !canPrepareRestore() && (precisionLocked() || profile?.consumed === true || hardwareBusy() || state?.backend_state !== 'ARMED');
    $('precisionHold').disabled = !profile || profile.consumed === true || !usable() || Boolean(active) || state?.status !== 'ready';
    $('precisionBegin').disabled = !canBeginPrecision();
    $('precisionPrepare').hidden = $('precisionRuntimeStatus').hidden = !upper;
    $('precisionPrepare').disabled = !canPreparePrecision();
    $('precisionPrepare').textContent = precisionPreparePending || state?.precision_runtime?.preparing ? '正在准备重力进程…' : precisionPrepared() ? '重力进程已就绪' : '准备重力进程';
    $('precisionLegacyParameters').hidden = $('precisionLegacyLimits').hidden = upper;
    $('precisionUpperParameters').hidden = !upper;
    $('precisionRestore').hidden = !(upper || restoreProfile(profile));
    $('precisionRestoreInfo').hidden = upper || !restoreProfile(profile);
    $('precisionRestore').disabled = !canRestorePrecision();
    $('precisionRestore').textContent = precisionRestorePending ? '正在请求恢复目标…' : upper ? '恢复原目标 · 开始跟踪' : '开始 B · 恢复原位置参考';
    $('precisionBegin').textContent = precisionBeginPending ? '正在请求开始…' : upper ? '开始承重接入' : '开始一次承重切换 A';
    $('precisionDescription').textContent = profile?.description || '本次仅左肩承重切换；由你手动开始。';
    $('precisionUseStatus').hidden = profile?.consumed !== true && profile?.repeatable !== true;
    $('precisionUseStatus').textContent = profile?.repeatable === true ? '本会话可重复已开放的手动试验；每轮先释放并重新 ARM。' : profile?.consumed === true ? '本次单次试验已使用。' : '';
    const phase = experiment?.phase;
    const commits = Number.isInteger(experiment?.compensation_updates) ? experiment.compensation_updates : null;
    const syncs = Number.isInteger(experiment?.hold_sync_commits) ? experiment.hold_sync_commits : null;
    const completedEvent = typeof experiment?.run_id === 'string' && experiment.run_id &&
      Array.isArray(experiment?.events) && experiment.events.some(event => event?.run_id === experiment.run_id && event.event === 'ready_to_restore');
    const commandComplete = commits > 0 && (['ready_to_restore', 'restoring', 'restored'].includes(phase) || completedEvent);
    const runEvent = name => Boolean(experiment?.run_id && Array.isArray(experiment.events) &&
      experiment.events.some(e => e?.run_id === experiment.run_id && e.event === name));
    const bComplete = commandComplete && (phase === 'restored' || runEvent('restored'));
    const bStarted = ['restoring', 'restored'].includes(phase) || runEvent('explicit_restore');
    $('precisionProgress').textContent =
      `保持同步：${syncs === null ? '待确认' : syncs === 1 ? '已完成' : '等待同步'} · 补偿更新：${commits === null ? '待确认' : commits + ' 次'}`;
    $('precisionOutcomeReason').hidden = experiment?.requires_recovery !== true;
    $('precisionOutcomeReason').textContent = experiment?.requires_recovery ? `原因：${precisionFailureText(experiment?.reason)}` : '';
    if (upper) {
      const runtime = state?.precision_runtime;
      $('precisionRuntimeStatus').textContent = precisionPreparePending || runtime?.preparing ? '正在加载板端重力模型；准备完成不会自动开始试验。' :
        precisionPrepared() ? `重力进程就绪${Number.isFinite(runtime.startup_ms) ? ` · 启动 ${Math.round(runtime.startup_ms)} ms` : ''}；等待手动开始。` :
        runtime?.error ? `重力进程未就绪：${runtime.error}` : '本轮重力进程尚未准备；停止或释放后需重新准备。';
      $('precisionStatus').textContent = experiment?.requires_recovery ? '本轮已锁定更新；请核对保持与释放状态。' :
        precisionRestorePending ? '恢复目标请求处理中；完成情况以板端阶段为准。' :
        precisionBeginPending ? '承重接入请求处理中；一键停止始终有效。' :
        precisionActive() && phase === 'holding' ? '目标跟踪已进入保持阶段；实际精度以测量记录验收。' :
        precisionActive() && phase === 'tracking' ? '正在恢复原目标；使用随完整姿态计算的重力前馈，请保持本页可见。' :
        canPrepareRestore() ? '承重接入已完成；重新确认现场条件后，可手动恢复原目标。' :
        precisionActive() && phase === 'support_transfer' ? syncs === 0 ? '正在同步当前保持指令。' : '正在平滑接入重力前馈；尚未恢复原目标。' :
        precisionActive() ? '等待板端试验阶段。' :
        state?.backend_state !== 'ARMED' ? '先手动 ARM，再准备重力进程。' :
        !precisionPrepared() ? '先准备重力进程；这一步不会改变关节命令。' :
        experiment?.entry?.qualified !== true ? precisionEntryText() :
        '确认现场条件后，可手动开始承重接入。';
      return;
    }
    $('precisionStatus').textContent = precisionRestorePending ? 'B 请求处理中；完成情况以板端阶段为准。' :
      bComplete ? 'B 位置参考恢复完成 · 精度效果待记录分析；请核对保持和释放状态。' :
      experiment?.requires_recovery && bStarted ? 'B 未完成 · 已锁定更新，请核对保持和释放状态。' :
      precisionActive() && phase === 'restoring' ? 'B 正在恢复位置参考 · 前馈保持 0.5 Nm，请保持本页可见。' :
      canPrepareRestore() ? 'A 指令切换已完成 · 重新确认现场条件后，可手动开始 B。' :
      precisionBeginPending ? 'A 未完成 · 开始请求处理中；一键停止始终有效。' :
      experiment?.requires_recovery ? commandComplete ? 'A 指令切换已完成，当前已锁定更新；请分别核对保持和释放状态。' : 'A 未完成 · 试验已锁定；请核对保持状态，不能继续点动或复位。' :
      commandComplete && precisionActive() ? 'A 指令切换已完成 · 仅保持当前承重，不进入下一阶段；实体效果仍待验证。' :
      precisionActive() ? syncs === null || commits === null ? '正在等待板端进度。' :
      syncs === 0 ? 'A 未完成 · 正在同步当前保持指令。' :
      commits === 0 ? '保持已同步 · 等待首次补偿更新。' :
      'A 未完成 · 补偿更新中；保持本页可见，可随时一键停止。' :
      !profile ? '未提供已审阅的试验参数，不能开始。' :
      profile.consumed === true ? '本次试验已用，不能再次开始；请保留记录并等待后续安排。' :
      state?.backend_state !== 'ARMED' ? '先由你手动接管；接管后仍需单独确认并开始。' :
      experiment?.entry?.qualified !== true ? precisionEntryText() :
      '板端准入已满足；确认现场条件后，可手动开始一次 A。';
  }
  function hardwareReady() {
    return !isHardware() || (state?.backend_state === 'ARMED' && state.feedback_fresh === true && state.hardware_ready === true && !hardwareBusy());
  }
  function setMode(mode, hardwareEnabled) {
    if (!['simulation', 'hardware'].includes(mode) || hardwareEnabled !== (mode === 'hardware') || (sessionMode && mode !== sessionMode)) throw new Error('控制入口模式不一致，请关闭页面并检查服务。');
    sessionMode = mode;
    const hardware = isHardware();
    document.body.classList.toggle('hardware-mode', hardware);
    document.title = hardware ? 'G1 Move · 真机实时控制' : 'G1 Move · 实时模型控制台';
    $('consoleTitle').textContent = hardware ? '真机实时控制台' : '实时模型控制台';
    $('modeBadge').textContent = hardware ? '真机控制' : '仿真模式';
    $('modeBadge').className = `badge ${hardware ? 'hardware' : 'simulation'}`;
    $('hardwarePanel').hidden = $('backendBadge').hidden = $('commandedRow').hidden = !hardware;
    $('positionSource').textContent = hardware ? '实测关节位置' : '模型当前位置';
    $('viewerTitle').textContent = hardware ? '机器人实测姿态 · 模型显示' : 'MuJoCo 机器人模型';
    $('viewLabel').textContent = hardware ? '实测关节驱动模型' : '运动学预览';
    $('fixedParts').textContent = hardware ? '升降未接入 · 手部仅展示' : '底盘固定 · 手部仅展示';
    $('homeTitle').textContent = hardware ? '回到本次接管姿态' : '回到仿真初始姿态';
    $('homeNote').textContent = hardware ? '仅返回本次 ARM 接管姿态；松开立即中断。' : '限速返回参考姿态；松开立即中断。';
    $('boundaryText').textContent = hardware
      ? '本页连接真实机器人，仅供低速、小范围联调，无自动避碰。升降尚未接入，画面高度为固定参考；手部仅展示。停止、保持目标与释放控制分别确认，软件停止不能替代实体急停。'
      : '仅控制屏幕中的模型，未连接真机。当前为运动学联调，不代表避碰或动力学验证；升降采用模型映射。软件停止不能替代实体急停。';
  }
  function freshFrame() {
    return frameAt > 0 && performance.now() - frameAt < 650 && state?.render?.available !== false && !state?.render?.error && (state?.render?.age_s == null || state.render.age_s < .6);
  }
  function owned() {
    return Boolean(lease && state?.owner === clientId && state?.epoch === epoch && state?.status !== 'locked');
  }
  function usable() {
    return connected && owned() && !precisionLocked() && !stopping && freshFrame() && !document.hidden && hardwareReady();
  }
  function valueParts(axis, value) {
    if (!axis || !Number.isFinite(value)) return ['—', ''];
    return axis.unit === 'm' ? [(value * 1000).toFixed(1), 'mm'] : [(value * 180 / Math.PI).toFixed(1), '°'];
  }
  function formatted(axis, value) {
    const [number, unit] = valueParts(axis, value);
    return `${number}${unit === 'mm' ? ' ' : ''}${unit}`;
  }
  function currentAxis() { return axes.find((axis) => axis.name === selected); }
  function renderFault() {
    const fault = isHardware() ? state?.last_fault : null, box = $('faultDetail');
    box.hidden = !fault;
    if (!fault) { box.textContent = ''; return; }
    const axis = axes.find(item => item.name === fault.joint) || {unit: 'rad', label: fault.joint || '控制保护'};
    const details = ['上次保护触发', axis.label];
    if (fault.captured_at_utc) {
      const time = new Date(fault.captured_at_utc);
      if (!Number.isNaN(time.getTime())) details.push(time.toLocaleString('zh-CN', {hour12: false}));
    }
    if (fault.kind === 'tracking_error') {
      details.push(`当时目标 ${formatted(axis, fault.commanded_q_rad)}，实测 ${formatted(axis, fault.q_rad)}，误差 ${formatted(axis, fault.error_rad)}（阈值 ${formatted(axis, fault.threshold_rad)}）`);
    } else details.push(fault.reason || '控制保护已触发');
    const persistence = fault.persistence?.status;
    details.push(persistence === 'saved' ? '触发记录已保存' : persistence === 'pending' ? '触发记录正在保存' : persistence === 'error' ? '触发记录保存失败；当前仅保留内存记录' : '当前仅保留内存记录');
    details.push('这是触发时的记录，后续收敛或释放不会覆盖。当前是否停稳请看上方状态。');
    box.textContent = details.join(' · ');
  }
  function refreshAxes(nextAxes) {
    if (!Array.isArray(nextAxes) || !nextAxes.length) throw new Error('控制轴配置不可用');
    const fields = ['name', 'label', 'group', 'unit', 'min', 'max', 'velocity', 'home'];
    const changed = axes.length !== nextAxes.length || axes.some((axis, index) => fields.some((field) => axis[field] !== nextAxes[index]?.[field]));
    if (!changed) return;
    if (active) releaseMovement();
    axes = nextAxes;
    if (!axes.some((axis) => axis.name === selected && axis.group === group)) selected = axes.find((axis) => axis.group === group)?.name || null;
    $('axisCount').textContent = `${axes.length} 个控制轴`;
    buildAxes();
  }

  function buildAxes() {
    axisRows.clear();
    $('axisList').replaceChildren();
    for (const axis of axes.filter((item) => item.group === group)) {
      const row = document.createElement('button');
      row.className = 'axis-row';
      row.dataset.axis = axis.name;
      row.setAttribute('aria-pressed', String(axis.name === selected));
      const dot = document.createElement('span'); dot.className = 'axis-dot';
      const label = document.createElement('span'); label.className = 'axis-label'; label.textContent = axis.label;
      const value = document.createElement('span'); value.className = 'axis-value';
      row.append(dot, label, value);
      row.addEventListener('click', () => { releaseMovement(); selected = axis.name; render(); });
      $('axisList').append(row);
      axisRows.set(axis.name, {row, value});
    }
  }

  function render() {
    const mine = owned(), canMove = usable(), another = state?.owner && !mine;
    const hardware = isHardware(), feedbackFresh = connected && state?.feedback_fresh === true;
    const jogAxis = active?.action === 'jog' ? axes.find(axis => axis.name === active.axis) : null;
    const jogTarget = (hardware ? state?.commanded_positions : state?.positions)?.[jogAxis?.name];
    const atJogBoundary = mine && jogAxis && Number.isFinite(jogTarget) &&
      (active.direction > 0 ? jogTarget >= jogAxis.max - 1e-6 : jogTarget <= jogAxis.min + 1e-6);
    $('connectionBadge').className = `connection ${connected && (!hardware || feedbackFresh) ? 'online' : 'offline'}`;
    $('connectionBadge').replaceChildren();
    $('connectionBadge').append(document.createElement('i'), document.createTextNode(!connected ? '连接中断' : hardware ? feedbackFresh ? '机器人反馈新鲜' : '机器人反馈失效' : '本地服务已连接'));
    $('enableButton').disabled = !connected || !freshFrame() || mine || Boolean(another) || stopping || enablePending || precisionLocked() || document.hidden || !hardwareReady();
    $('enableButton').classList.toggle('enabled', mine);
    $('enableButton').textContent = enablePending ? '正在启用…' : mine ? hardware ? '真机点动已启用' : '仿真控制已启用' : another ? '其他窗口正在控制' : hardware ? '启用真机点动' : '启用仿真控制';
    $('jogMinus').disabled = $('jogPlus').disabled = !canMove || !selected;
    $('homeButton').disabled = !canMove;
    $('homeGroup').disabled = Boolean(active) || precisionLocked();
    $('jogMinus').classList.toggle('holding', active?.action === 'jog' && active.direction === -1);
    $('jogPlus').classList.toggle('holding', active?.action === 'jog' && active.direction === 1);
    $('homeButton').classList.toggle('holding', active?.action === 'home');
    const moving = mine && ['jogging', 'homing'].includes(state?.status);
    const badge = $('motionBadge');
    badge.className = `motion-badge ${moving ? 'moving' : mine ? 'ready' : 'locked'}`;
    badge.textContent = stopping ? '正在停止' : atJogBoundary ? '目标到边界' : moving ? state.status === 'homing' ? '限速复位中' : '点动中' : mine ? '控制已启用' : another ? '其他窗口控制中' : '已锁定';
    $('statusTitle').textContent = !connected ? '连接中断' : stopping ? '停止并锁定输入' : hardware && hardwareBusy() ? (hardwarePending || state.operation) === 'arm' ? '正在接管真机' : '正在释放控制' : enablePending ? '正在启用' : atJogBoundary ? '已到当前行程边界' : moving ? state.status === 'homing' ? hardware ? '返回接管姿态' : '返回初始姿态' : '按住点动中' : mine ? '可以操作' : another ? '控制权已被占用' : hardware ? state?.backend_state === 'DISARMED' ? '未接管 · 点动锁定' : '点动已锁定' : '已停止 · 待启用';
    $('statusDetail').textContent = atJogBoundary ? '目标已到当前行程边界；松开后可向相反方向点动。' : localReason || (another ? '另一个窗口持有控制权；本页仍可一键停止。' : state?.reason) || '点击启用后，按住按钮或方向键操作。';
    renderFault();
    renderPrecision();
    $('footerMessage').textContent = localReason || (hardware ? '失焦或失联会停止点动并保持目标；控制权是否释放以板端状态为准。' : '页面失焦、连接中断或输入超时后，控制会停止并锁定。');
    document.querySelector('footer').classList.toggle('error', !connected);
    for (const axis of axes) {
      const entry = axisRows.get(axis.name);
      if (entry) {
        entry.value.textContent = formatted(axis, state?.positions?.[axis.name]);
        entry.row.classList.toggle('selected', axis.name === selected);
        entry.row.setAttribute('aria-pressed', String(axis.name === selected));
      }
    }
    const axis = currentAxis(), value = state?.positions?.[selected];
    $('selectedName').textContent = axis?.label || '—';
    const [number, unit] = valueParts(axis, value);
    $('selectedValue').textContent = number;
    const unitNode = document.createElement('small'); unitNode.textContent = unit;
    $('selectedValue').append(unitNode);
    $('commandedValue').textContent = formatted(axis, state?.commanded_positions?.[selected]);
    $('rangeMin').textContent = formatted(axis, axis?.min);
    $('rangeMax').textContent = formatted(axis, axis?.max);
    const fraction = axis && Number.isFinite(value) ? Math.max(0, Math.min(1, (value - axis.min) / (axis.max - axis.min))) : 0;
    $('rangeFill').style.width = $('rangeMarker').style.left = `${fraction * 100}%`;
    const velocity = axis ? formatted(axis, axis.velocity * speed) : '—';
    $('speedDetail').textContent = `${speed === 0.25 ? '慢速' : speed === 0.5 ? '标准' : '快速'}档 · 当前轴 ${velocity}/s`;
    $('homeButton').title = `按住返回${$('homeGroup').value === 'all' ? '身体与双臂' : groupLabels[group]}的${hardware ? '本次接管姿态' : '仿真初始姿态'}`;
    if (hardware) {
      const backend = state?.backend_state || 'UNKNOWN';
      $('backendBadge').textContent = connected ? backend : `${backend} · 待确认`;
      $('backendBadge').className = `backend-badge ${backend === 'ARMED' ? 'armed' : backend === 'RECOVERY_REQUIRED' ? 'recovery' : ''}`;
      $('physicalReady').disabled = hardwareBusy() || backend !== 'DISARMED';
      $('armButton').disabled = !connected || !feedbackFresh || !freshFrame() || backend !== 'DISARMED' || hardwareBusy() || stopping || !$('physicalReady').checked || document.hidden;
      $('armButton').textContent = (hardwarePending || state?.operation) === 'arm' ? '正在接管…' : '接管真机 · ARM';
      // Releasing control stays available during holding/recovery and does not
      // depend on camera freshness or a new physical-ready confirmation.
      $('disarmButton').disabled = !token || hardwarePending === 'disarm' || state?.operation === 'disarm' || (backend === 'DISARMED' && state?.control_released === true);
      $('disarmButton').textContent = (hardwarePending || state?.operation) === 'disarm' ? '正在释放…' : '释放控制 · DISARM';
      const known = connected;
      $('holdingState').textContent = !known || typeof state?.holding !== 'boolean' ? '状态未知' : state.holding ? '正在保持目标' : '未报告保持';
      $('releaseState').textContent = !known || typeof state?.control_released !== 'boolean' ? '状态未知' : state.control_released ? '已释放控制' : '尚未释放控制';
      $('measuredStopped').textContent = !feedbackFresh || typeof state?.measured_stopped !== 'boolean' ? '未知 · 反馈不足' : state.measured_stopped ? '实测已稳定停止' : '尚未确认静止';
      $('feedbackState').textContent = feedbackFresh ? Number.isFinite(state.lowstate_age) ? `新鲜 · ${Math.round(state.lowstate_age * 1000)} ms` : '反馈新鲜' : '反馈失效 / 未知';
      $('holdingState').classList.toggle('unknown', !known || state?.holding !== true);
      $('releaseState').classList.toggle('unknown', !known || state?.control_released !== true);
      $('measuredStopped').classList.toggle('unknown', !feedbackFresh || state?.measured_stopped !== true);
      $('feedbackState').classList.toggle('unknown', !feedbackFresh);
      $('hardwareOperation').textContent = hardwareBusy() ? (hardwarePending || state.operation) === 'arm' ? '接管请求处理中；仍可一键停止，结果由板端反馈确认。' : '释放请求处理中；尚不能视为控制权已经释放。' : backend === 'RECOVERY_REQUIRED' ? '需要恢复：先明确释放控制，再核对现场重新接管。' : '接管后仍需单独启用点动；一键停止不会释放承重控制。';
    }
  }

  function clearInput() {
    active = null;
    intentVersion += 1;
  }
  function dropLease(reason) {
    generation += 1;
    lease = epoch = null;
    movementPending = heartbeatPending = false;
    queue = Promise.resolve();
    clearInput();
    localReason = reason || '';
  }
  function acceptState(next) {
    if (!next || !sessionMode || next.mode !== sessionMode || next.hardware_enabled !== isHardware()) throw new Error('服务端控制模式发生变化，已拒绝状态；请检查入口并重新打开页面。');
    if (state && next.epoch < state.epoch) return;
    if (isHardware() && state && next.epoch === state.epoch &&
        Number.isFinite(next.sample_monotonic) && Number.isFinite(state.sample_monotonic) &&
        next.sample_monotonic < state.sample_monotonic) return;
    state = next;
    if (hardwareAwaiting && !next.operation) {
      hardwareAwaiting = null;
      localReason = next.reason || '板端操作已返回，请核对保持、释放和实测停止状态。';
    }
    if (next.axes) refreshAxes(next.axes);
    if (lease && (next.owner !== clientId || next.epoch !== epoch || next.status === 'locked')) {
      dropLease(next.reason || '控制权已失效，请重新启用。');
    } else if (lease && isHardware() && !hardwareReady()) {
      stop('真机反馈或控制状态不满足点动条件，已停止输入并请求保持。');
    }
    render();
  }

  async function request(path, payload, timeout = 800, keepalive = false) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeout);
    try {
      const response = await fetch(path, {
        method: payload === undefined ? 'GET' : 'POST', cache: 'no-store', signal: controller.signal,
        ...(payload === undefined ? {} : {headers: {'Content-Type': 'application/json', 'X-Control-Token': token}, body: JSON.stringify(payload), keepalive}),
      });
      const result = await response.json();
      if (!response.ok) {
        const error = new Error(result.error || result.message || `请求失败 (${response.status})`);
        error.status = response.status;
        error.state = result.state;
        throw error;
      }
      return result;
    } finally { clearTimeout(timer); }
  }

  // Repeated movement and idle heartbeat share a serial queue. A new press,
  // release or stop invalidates old replies and bypasses that queue.
  async function sendCommand(payload, expectedGeneration) {
    try {
      const next = await request('/api/command', payload);
      if (expectedGeneration !== generation) return;
      connected = true;
      acceptState(next);
    } catch (error) {
      if (expectedGeneration !== generation) return;
      if (error.state) {
        try { acceptState(error.state); } catch (_) {}
        // A rejected old lease may report a new operator. Its state is evidence
        // to drop local input, never authorization to stop that new operator.
        if (expectedGeneration !== generation || !owned()) return;
      }
      stop(`操作已中断：${error.message}`);
    }
  }
  function enqueue(action, details = {}, motionVersion = null) {
    const expectedGeneration = generation;
    const queued = queue.then(async () => {
      if (expectedGeneration !== generation || !lease || stopping) return;
      if (motionVersion !== null && (!active || motionVersion !== intentVersion)) return;
      const payload = {action, client_id: clientId, lease, epoch, seq: ++seq, ...details};
      await sendCommand(payload, expectedGeneration);
    });
    queue = queued.catch(() => {});
    return queued;
  }
  function urgentHalt() {
    // Do not wait for a delayed motion response before releasing its intent.
    // The higher sequence also rejects older requests arriving after this halt.
    const expectedGeneration = ++generation;
    movementPending = heartbeatPending = false;
    const payload = {action: 'halt', client_id: clientId, lease, epoch, seq: ++seq};
    const halted = sendCommand(payload, expectedGeneration);
    // New input waits for this halt, not for the abandoned movement queue.
    queue = halted.catch(() => {});
  }

  async function stop(reason = null, keepalive = false) {
    reason = reason || (isHardware() ? '点动已锁定；请分别确认目标保持、实测停止和控制权释放。' : '已停止并锁定；点击启用后才能继续。');
    if (isHardware()) {
      reason = reason.replaceAll('已停止并锁定', '已停止输入并锁定').replaceAll('控制已停止', '点动输入已停止');
      $('physicalReady').checked = false;
      $('precisionReady').checked = false;
    }
    dropLease(reason);
    const thisStop = ++stopRequest;
    stopping = true;
    render();
    if (!token) { stopping = false; render(); return; }
    try {
      const next = await request('/api/command', {action: 'stop'}, 900, keepalive);
      if (thisStop !== stopRequest) return;
      connected = true;
      acceptState(next);
    } catch (_) {
      if (thisStop !== stopRequest) return;
      connected = false;
      localReason = isHardware() ? '连接中断，本页已停止发送输入；真机保持、停止和释放状态均待确认。' : '连接中断，本页已停止发送运动输入；服务端会在超时后锁定。';
    } finally {
      if (thisStop === stopRequest) { stopping = false; render(); }
    }
  }

  async function enable() {
    if (!connected || !freshFrame() || state?.owner || enablePending || precisionLocked() || stopping || document.hidden || !hardwareReady()) return;
    const expectedGeneration = ++generation;
    enablePending = true;
    localReason = '';
    render();
    try {
      const next = await request('/api/command', {action: 'enable', client_id: clientId, epoch: state.epoch});
      if (expectedGeneration !== generation || document.hidden) {
        // A late enable reply can never restore local input after blur/stop.
        await stop('启用过程中页面状态改变，已停止并锁定。');
        return;
      }
      if (next.owner !== clientId || !next.lease || next.status === 'locked') throw new Error('未获得控制权');
      lease = next.lease; epoch = next.epoch; seq = 0;
      acceptState(next);
    } catch (error) {
      if (expectedGeneration === generation) {
        if (error.status && error.status < 500) {
          // A confirmed rejection does not authorize stopping another owner.
          dropLease(`无法启用：${error.message}`);
          if (error.state) acceptState(error.state);
        } else await stop(`无法启用：${error.message}`);
      }
    } finally { enablePending = false; render(); }
  }

  async function preparePrecision() {
    if (!canPreparePrecision()) return;
    const payload = {epoch:state.epoch, reviewed_profile_id:precisionProfile().profile_id};
    dropLease('正在准备板端重力进程；准备完成后仍需手动开始承重接入。');
    const expectedGeneration = generation;
    const current = () => expectedGeneration === generation && state?.epoch === payload.epoch;
    precisionPreparePending = true;
    precisionPrepareGeneration = expectedGeneration;
    $('precisionReady').checked = false;
    render();
    try {
      const next = await request('/api/precision/prepare', payload, 15000);
      if (!current()) return;
      if (document.hidden) { await stop('准备期间离开页面，本轮准备失效。'); return; }
      connected = true;
      acceptState(next);
      if (current()) localReason = precisionPrepared() ? '重力进程已就绪；确认现场后手动开始承重接入。' : '准备请求已返回，就绪情况以板端状态为准。';
    } catch (error) {
      if (!current()) return;
      if (error.state) { try { acceptState(error.state); } catch (_) {} }
      if (current()) localReason = `重力进程准备未确认：${error.message}。不会自动重试。`;
    } finally {
      if (precisionPrepareGeneration === expectedGeneration) {
        precisionPreparePending = false;
        precisionPrepareGeneration = null;
      }
      render();
    }
  }

  async function beginPrecision() {
    if (!canBeginPrecision()) return;
    const profile = precisionProfile();
    dropLease('正在请求承重接入；预期保持原位，完成后仅保持。');
    precisionBeginPending = true;
    const expectedGeneration = generation;
    precisionBeginGeneration = expectedGeneration;
    $('precisionReady').checked = false;
    render();
    try {
      const next = await request('/api/precision/begin', {
        epoch: state.epoch, reviewed_profile_id: profile.profile_id, physical_ready: true,
      }, 1800);
      if (expectedGeneration !== generation || document.hidden) {
        await stop('试验开始期间页面或输入状态改变，已请求停止；不会自动恢复。');
        return;
      }
      connected = true;
      acceptState(next);
      localReason = '开始请求已接受；同步、补偿进度和完成结果请看试验状态。';
    } catch (error) {
      if (expectedGeneration === generation) {
        if (error.status && error.status < 500) {
          if (error.state) { try { acceptState(error.state); } catch (_) {} }
          localReason = `试验未开始：${error.message}。不会自动重试。`;
        } else await stop('试验开始结果尚未确认，已请求停止；不会自动重试。');
      }
    } finally {
      precisionBeginPending = false;
      precisionBeginGeneration = null;
      render();
    }
  }

  async function restorePrecision() {
    if (!canRestorePrecision()) return;
    const tracking = upperProfile(precisionProfile());
    const payload = {epoch:state.epoch, run_id:state.precision_experiment.run_id,
      reviewed_profile_id:precisionProfile().profile_id, physical_ready:true};
    dropLease('正在请求 B；保留前馈，缓慢恢复原位置参考。');
    const expectedGeneration = generation;
    const current = () => expectedGeneration === generation && state?.epoch === payload.epoch &&
      state?.precision_experiment?.run_id === payload.run_id;
    precisionRestorePending = true;
    precisionRestoreGeneration = expectedGeneration;
    $('precisionReady').checked = false;
    render();
    try {
      const next = await request(tracking ? '/api/precision/tracking' : '/api/precision/restore', payload, 1800);
      if (!current()) return;
      if (document.hidden) { await stop('B 请求期间离开页面，停止本轮更新。'); return; }
      connected = true;
      acceptState(next);
      if (current()) localReason = '恢复目标请求已返回；是否完成以板端阶段为准。';
    } catch (error) {
      if (!current()) return;
      if (error.state) { try { acceptState(error.state); } catch (_) {} }
      if (!current()) return;
      if (error.status && error.status < 500)
        localReason = `B 未确认开始：${error.message}。不会自动重试。`;
      else await stop('B 请求结果未确认，停止本轮更新；不会自动重试。');
    } finally {
      if (precisionRestoreGeneration === expectedGeneration) {
        precisionRestorePending = false;
        precisionRestoreGeneration = null;
      }
      render();
    }
  }

  async function armHardware() {
    if (!isHardware() || $('armButton').disabled || !$('physicalReady').checked) return;
    dropLease('正在请求接管真机；接管完成后仍需单独启用点动。');
    hardwarePending = 'arm';
    const requestVersion = ++hardwareRequestVersion;
    $('physicalReady').checked = false;
    const expectedGeneration = generation;
    render();
    try {
      const next = await request('/api/arm', {epoch: state.epoch, physical_ready: true}, 1800);
      connected = true;
      if (requestVersion === hardwareRequestVersion) hardwareAwaiting = next.operation === 'arm' ? 'arm' : null;
      acceptState(next);
      if (expectedGeneration === generation) localReason = next.reason || '接管请求已提交，等待板端确认；点动仍锁定。';
    } catch (error) {
      if (error.state) { try { acceptState(error.state); } catch (_) {} }
      if (expectedGeneration === generation) {
        if (error.status && error.status < 500) localReason = `接管被拒绝：${error.message}`;
        else await stop('接管结果尚未确认，已请求停止输入；请核对板端保持与释放状态。');
      }
    } finally { if (requestVersion === hardwareRequestVersion) hardwarePending = null; render(); }
  }

  async function disarmHardware() {
    if (!isHardware() || $('disarmButton').disabled) return;
    const needsStop = Boolean(lease || active || enablePending || state?.owner || state?.operation === 'arm' || hardwarePending === 'arm' || precisionActive() || precisionPreparePending || precisionBeginPending || precisionRestorePending || ['jogging', 'homing'].includes(state?.status));
    dropLease('正在申请释放控制；最终结果以板端反馈为准。');
    hardwarePending = 'disarm';
    const requestVersion = ++hardwareRequestVersion;
    $('physicalReady').checked = false;
    render();
    try {
      if (needsStop) await stop('先停止点动输入，再请求释放控制。');
      const next = await request('/api/disarm', {epoch: state.epoch}, 1800);
      connected = true;
      if (requestVersion === hardwareRequestVersion) hardwareAwaiting = next.operation === 'disarm' ? 'disarm' : null;
      acceptState(next);
      localReason = next.reason || '释放请求已提交；等待控制权释放确认。';
    } catch (error) {
      if (error.state) { try { acceptState(error.state); } catch (_) {} }
      localReason = `尚未确认释放控制：${error.message}。请核对板端状态。`;
    } finally { if (requestVersion === hardwareRequestVersion) hardwarePending = null; render(); }
  }

  function repeatMovement() {
    if (!active || movementPending) return;
    if (!usable()) { stop('画面或连接状态异常，已停止并锁定。'); return; }
    const {action, source, ...details} = active;
    const expectedGeneration = generation;
    movementPending = true;
    enqueue(action, {...details, speed_scale: speed}, intentVersion).finally(() => {
      if (expectedGeneration === generation) movementPending = false;
    });
  }
  function startMovement(action, details, source) {
    if (!usable() || active) return;
    // A fresh human intent must not wait for an idle heartbeat reply. Its higher
    // sequence rejects older arrivals; the generation ignores their late errors.
    generation += 1;
    movementPending = heartbeatPending = false;
    queue = Promise.resolve();
    active = {action, ...details, source};
    intentVersion += 1;
    localReason = '';
    repeatMovement();
    render();
  }
  function releaseMovement(source = null) {
    if (!active || (source !== null && active.source !== source)) return;
    clearInput();
    if (owned()) urgentHalt();
    render();
  }
  function bindHold(button, createMotion) {
    button.addEventListener('pointerdown', (event) => {
      if (event.button !== 0 || button.disabled || active) return;
      event.preventDefault();
      button.setPointerCapture(event.pointerId);
      const motion = createMotion();
      startMovement(motion.action, motion.details, `pointer:${event.pointerId}`);
    });
    for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) {
      button.addEventListener(type, (event) => releaseMovement(`pointer:${event.pointerId}`));
    }
    button.addEventListener('contextmenu', (event) => event.preventDefault());
  }

  $('enableButton').addEventListener('click', enable);
  $('stopButton').addEventListener('click', () => stop());
  $('physicalReady').addEventListener('change', render);
  $('precisionReady').addEventListener('change', render);
  $('precisionHold').addEventListener('click', async () => {
    if ($('precisionHold').disabled) return;
    precisionHoldPending = true;
    precisionHoldGeneration = generation;
    $('precisionReady').checked = false;
    render();
    try { await enqueue('precision_hold'); }
    finally { precisionHoldPending = false; precisionHoldGeneration = null; render(); }
  });
  $('precisionPrepare').addEventListener('click', preparePrecision);
  $('precisionBegin').addEventListener('click', beginPrecision);
  $('precisionRestore').addEventListener('click', restorePrecision);
  $('armButton').addEventListener('click', armHardware);
  $('disarmButton').addEventListener('click', disarmHardware);
  bindHold($('jogMinus'), () => ({action: 'jog', details: {axis: selected, direction: -1}}));
  bindHold($('jogPlus'), () => ({action: 'jog', details: {axis: selected, direction: 1}}));
  bindHold($('homeButton'), () => ({action: 'home', details: {group: $('homeGroup').value === 'all' ? 'all' : group}}));
  document.querySelectorAll('[data-group]').forEach((button) => button.addEventListener('click', () => {
    releaseMovement(); group = button.dataset.group;
    selected = axes.find((axis) => axis.group === group)?.name || null;
    document.querySelectorAll('[data-group]').forEach((item) => { item.classList.toggle('active', item === button); item.setAttribute('aria-pressed', String(item === button)); });
    buildAxes(); render();
  }));
  document.querySelectorAll('[data-speed]').forEach((button) => button.addEventListener('click', () => {
    releaseMovement(); speed = Number(button.dataset.speed);
    document.querySelectorAll('[data-speed]').forEach((item) => { item.classList.toggle('active', item === button); item.setAttribute('aria-pressed', String(item === button)); });
    render();
  }));
  function editing(event) { return Boolean(event.target.closest('input,textarea,select,[contenteditable="true"]')); }
  document.addEventListener('keydown', (event) => {
    if (event.code === 'Escape' || (event.code === 'Space' && !editing(event))) {
      event.preventDefault(); if (!event.repeat) stop(); return;
    }
    if (editing(event) || event.altKey || event.ctrlKey || event.metaKey) return;
    const direction = {ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1}[event.code];
    if (!direction) return;
    event.preventDefault();
    if (!event.repeat) startMovement('jog', {axis: selected, direction}, `key:${event.code}`);
  });
  document.addEventListener('keyup', (event) => releaseMovement(`key:${event.code}`));
  function stopOnDeparture(reason, keepalive = false) {
    if (lease || active || enablePending || precisionNeedsStop() || hardwarePending === 'arm' || hardwareAwaiting === 'arm') stop(reason, keepalive);
    else { clearInput(); render(); }
  }
  window.addEventListener('blur', () => stopOnDeparture('页面已失焦，控制已停止；返回后请重新启用。'));
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) stopOnDeparture('页面已隐藏，控制已停止；返回后请重新启用。', true);
    else render();
  });
  window.addEventListener('pagehide', () => stopOnDeparture('页面已关闭，控制已停止。', true));
  window.addEventListener('offline', () => { connected = false; stopOnDeparture('网络已断开，已请求停止；机器人状态待确认。', true); });

  const surface = $('viewSurface');
  surface.addEventListener('pointerdown', (event) => {
    if (event.button !== 0 || event.target.closest('button')) return;
    releaseMovement();
    cameraDrag = {id: event.pointerId, x: event.clientX, y: event.clientY, ...camera};
    surface.setPointerCapture(event.pointerId); surface.classList.add('dragging');
  });
  surface.addEventListener('pointermove', (event) => {
    if (!cameraDrag || cameraDrag.id !== event.pointerId) return;
    camera.azimuth = ((cameraDrag.azimuth - (event.clientX - cameraDrag.x) * .35 + 540) % 360 + 360) % 360 - 180;
    camera.elevation = Math.max(-80, Math.min(15, cameraDrag.elevation - (event.clientY - cameraDrag.y) * .25));
    cameraDirty = true;
  });
  for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) surface.addEventListener(type, () => { cameraDrag = null; surface.classList.remove('dragging'); });
  surface.addEventListener('wheel', (event) => { event.preventDefault(); camera.distance = Math.max(1, Math.min(5, camera.distance * Math.exp(event.deltaY * .001))); cameraDirty = true; }, {passive: false});
  $('resetCamera').addEventListener('click', () => { camera = {...defaultCamera}; cameraDirty = true; });
  async function updateCamera() {
    if (!cameraDirty || cameraPending || !token) return;
    cameraDirty = false; cameraPending = true;
    try { await request('/api/camera', camera); }
    catch (_) { if (owned() || precisionNeedsStop()) stop('视角更新失败，已暂停控制。'); }
    finally { cameraPending = false; }
  }

  const frame = $('frame');
  function nextFrame(delay = isHardware() ? 33 : 50) {
    setTimeout(() => {
      if (document.hidden) { nextFrame(250); return; }
      frame.src = `/frame.jpg?t=${Date.now()}`;
    }, delay);
  }
  frame.addEventListener('load', () => {
    frameAt = performance.now(); frameCount += 1;
    $('framePlaceholder').hidden = true;
    if (frameAt - frameWindow >= 1000) {
      $('frameRate').textContent = `${Math.round(frameCount * 1000 / (frameAt - frameWindow))} 帧 / 秒`;
      frameWindow = frameAt; frameCount = 0;
    }
    render(); nextFrame();
  });
  frame.addEventListener('error', () => {
    $('frameRate').textContent = '画面暂不可用';
    if (owned() || precisionNeedsStop() || hardwarePending === 'arm' || hardwareAwaiting === 'arm') stop('机器人画面中断，已停止并锁定。');
    nextFrame(350);
  });
  let polling = false;
  async function pollState() {
    if (polling || !token || document.hidden) return;
    polling = true;
    try {
      const next = await request('/api/state');
      const recovering = !connected;
      connected = true; acceptState(next);
      if (recovering) {
        localReason = isHardware() ? '状态读取已恢复；点动仍需手动启用，保持与释放状态请见板端反馈。' : '连接已恢复，控制仍需手动启用。';
        render();
      }
    }
    catch (error) {
      connected = false;
      if (lease || enablePending || precisionNeedsStop() || hardwarePending === 'arm' || hardwareAwaiting === 'arm') stop(`连接异常：${error.message}`);
      else { localReason = '本地服务暂不可用，请检查控制台进程。连接恢复后仍需手动启用。'; render(); }
    } finally { polling = false; }
  }
  setInterval(repeatMovement, 50);
  setInterval(() => {
    if (precisionNeedsStop() && !stopping && (!connected || !freshFrame() || state?.feedback_fresh !== true)) {
      stop('试验画面或反馈中断，已请求停止；不会自动恢复。');
      return;
    }
    if (!owned() || stopping || heartbeatPending || active || movementPending || document.hidden) return;
    if (!hardwareReady()) { stop('真机反馈或控制状态异常，已停止点动输入。'); return; }
    if (!freshFrame()) { stop('画面更新超时，已停止并锁定。'); return; }
    const expectedGeneration = generation;
    heartbeatPending = true;
    enqueue('heartbeat').finally(() => {
      if (expectedGeneration === generation) heartbeatPending = false;
    });
  }, 200);
  setTimeout(function scheduleStatePoll() {
    pollState();
    setTimeout(scheduleStatePoll, isHardware() ? 50 : 100);
  }, 100);
  setInterval(updateCamera, 80);
  async function bootstrap() {
    try {
      const result = await request('/api/bootstrap', undefined, 5000);
      setMode(result.state?.mode, result.state?.hardware_enabled);
      token = result.token;
      refreshAxes(result.state?.axes || result.axes);
      camera = {...camera, ...(result.model?.default_camera || result.model?.camera || {})};
      defaultCamera = {...camera};
      connected = true;
      buildAxes(); acceptState(result.state); nextFrame(0);
    } catch (error) {
      connected = false; localReason = `无法载入控制台：${error.message}`; render();
      $('framePlaceholder').querySelector('strong').textContent = '本地模型服务暂不可用';
      $('framePlaceholder').querySelector('span').textContent = '请确认仿真控制台已启动，然后刷新页面。';
    }
  }
  bootstrap();
})();
