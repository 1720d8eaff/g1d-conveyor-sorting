(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const state = { snapshot: null, csrf: '', selectedId: null, nextId: null, loading: false, connected: false, formStage: null, operationStage: null, operationsSignature: '', listSignature: '', experimentsSignature: '', drafts: new Map(), actionResults: new Map(), busyActions: new Set(), recordBusy: false, sessionBusy: false, requestId: null, inspectorExperiment: null };
  const stageNames = { complete: '已通过', ready: '可开始', blocked: '待前置条件', failed: '需要排查', in_progress: '进行中', stale: '需重新确认' };
  const resultNames = { passed: '已通过', recorded: '已保存', complete: '已完成', completed: '已完成', success: '已完成', failed: '失败', error: '异常', fault: '故障', blocked: '受阻', warning: '需关注', in_progress: '进行中', running: '运行中', pending: '待检查', unknown: '未知', stale: '已失效', cancelled: '已取消', needs_review: '需要复核', checked: '检查完成', compared: '试算完成', completed_offline: '离线完成', insufficient_evidence: '证据不足', completed_simulated: '合成演练完成', failed_simulated: '合成演练失败', failure_latched: '故障已锁存', waiting_for_observation: '等待观测', waiting_for_stop: '停稳尚未确认', stopped_reobserve_required: '需要重新观测', replan_required: '需要重新规划', monitoring: '监测回放中' };
  const scopeNames = { offline: '离线证据', onsite: '现场证据', live: '现场日志', hardware: '硬件日志', configuration: '配置检查', configuration_analysis: '配置分析', unverified: '未验证', operator_attested: '现场人工确认', historical: '历史记录', historical_hardware: '历史真机记录', history: '历史记录', synthetic: '合成数据', replay: '回放证据', simulation: '仿真证据', simulated: '仿真证据', unknown: '来源未确认' };
  const blockerLabels = {
    offline_only: '当前仅有离线结果',
    physical_tcp_unverified: '真实 TCP 尚未核验',
    independent_physical_validation_required: '仍需独立现场验证',
    camera_transform_unverified: '相机坐标变换尚未核验',
    contains_synthetic_evidence: '包含合成示例数据',
    physical_aperture_contact_unverified: '真实开度与接触关系尚未核验',
    geometry_unverified: '碰撞几何尚未核验',
    static_source_posture_only: '几何仅对应静态源姿态',
    articulation_incomplete: '关节运动模型尚不完整',
    tcp_mesh_registration_unverified: 'TCP 与网格配准尚未核验',
    scene_coverage_unverified: '场景几何覆盖范围尚未核验',
    hand_proxy_collision: '手部保守碰撞模型检测到碰撞'
  };
  const readableBlocker = value => typeof value === 'string' && blockerLabels[value] ? `${blockerLabels[value]}（${value}）` : value;
  const list = value => Array.isArray(value) ? value : value == null || value === '' ? [] : [value];
  const textValue = value => value == null ? '' : typeof value === 'string' ? value : JSON.stringify(value, null, 2);
  const el = (tag, className = '', text = '') => { const node = document.createElement(tag); if (className) node.className = className; node.textContent = text; return node; };
  const empty = (title, description = '') => { const node = el('div', 'empty-state compact'); node.append(el('strong', '', title)); if (description) node.append(el('p', '', description)); return node; };
  const stageById = id => state.snapshot?.stages?.find(stage => stage.id === id);
  const scopeName = value => scopeNames[value] || textValue(value) || '来源未确认';
  const isOffline = stage => stage?.phase === 'offline';
  const statusClass = value => /^[a-z_]+$/.test(value || '') ? value : 'neutral';
  const statusChip = (status, labels = resultNames) => el('span', `status-chip ${statusClass(status)}`, labels[status] || status || '未知');
  const fmtDate = value => { if (!value) return '时间未记录'; const date = new Date(value); return Number.isNaN(date.getTime()) ? textValue(value) : date.toLocaleString('zh-CN', { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false }); };
  const token = () => globalThis.crypto?.randomUUID?.() || 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, char => { const n = Math.floor(Math.random() * 16); return (char === 'x' ? n : (n & 3) | 8).toString(16); });
  const artifactPath = evidence => evidence.path || evidence.source_path || '';
  const sourcePath = experiment => experiment.source_path || experiment.path || '';

  async function api(path, options = {}) {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), options.timeout || 15000);
    const headers = { Accept: 'application/json' };
    if (options.body !== undefined && new TextEncoder().encode(JSON.stringify(options.body)).length > 2_097_152) { clearTimeout(timeout); throw new Error('请求内容超过 2 MB，请精简或选择更小的 JSON 报告。'); }
    if (options.body !== undefined) { headers['Content-Type'] = 'application/json'; headers['X-CSRF-Token'] = state.csrf; }
    try {
      const response = await fetch(path, { method: options.method || 'GET', headers, body: options.body === undefined ? undefined : JSON.stringify(options.body), signal: controller.signal, credentials: 'same-origin', cache: 'no-store' });
      let body;
      try { body = await response.json(); } catch { throw new Error(`服务返回了无法读取的内容（HTTP ${response.status}）`); }
      if (!response.ok) throw new Error(textValue(body.error?.message || body.error || body.message || `请求失败（HTTP ${response.status}）`));
      return body;
    } catch (error) {
      if (error.name === 'AbortError') throw new Error('本地服务响应超时，请检查服务是否仍在运行。');
      if (error instanceof TypeError) throw new Error('暂时无法连接本地部署服务。');
      throw error;
    } finally { clearTimeout(timeout); }
  }

  async function refresh(manual = false) {
    if (state.loading) return;
    state.loading = true;
    $('refreshButton').disabled = true;
    try {
      const data = await api('/api/deployment');
      const snapshot = data.snapshot || data;
      if (!snapshot || !Array.isArray(snapshot.stages)) throw new Error('部署数据不完整：未找到步骤列表。');
      state.snapshot = snapshot;
      state.csrf = data.csrf_token || snapshot.csrf_token || state.csrf;
      state.connected = true;
      $('connectionAlert').hidden = true;
      $('connectionState').className = 'connection-label connected';
      $('connectionState').replaceChildren(el('i'), document.createTextNode('本地服务已连接'));
      renderSnapshot();
      if (manual) toast('已同步最新配置与实验记录');
    } catch (error) {
      state.connected = false;
      $('connectionState').className = 'connection-label disconnected';
      $('connectionState').replaceChildren(el('i'), document.createTextNode('连接中断'));
      $('connectionAlert').textContent = `${error.message} ${state.snapshot ? '正在保留上次读取的数据；当前状态尚未重新核验，表单内容已保留。' : '尚未获得部署状态。请启动 g1-move deploy 后重试。'}`;
      $('connectionAlert').hidden = false;
      if (!state.snapshot) { $('summaryHeadline').textContent = '尚未获得本地部署数据。'; $('nextHeading').textContent = '先连接本地部署服务'; $('nextDescription').textContent = '服务可用后，这里会根据真实证据显示下一步。'; $('stageList').replaceChildren(empty('尚未连接', '未读取到步骤数据。')); $('experimentList').replaceChildren(empty('实验记录尚未读取', '连接恢复后自动同步。')); }
      updateFormRequirements();
      updateActionAvailability();
    } finally { state.loading = false; $('refreshButton').disabled = false; }
  }

  function renderSnapshot() {
    const snapshot = state.snapshot;
    const summary = snapshot.summary || {};
    const stages = snapshot.stages;
    const total = Number(summary.total ?? stages.length);
    const complete = Number(summary.complete ?? stages.filter(stage => stage.status === 'complete').length);
    $('completeCount').textContent = complete;
    $('totalCount').textContent = total;
    $('overallProgress').setAttribute('aria-valuemax', total);
    $('overallProgress').setAttribute('aria-valuenow', complete);
    $('overallProgress').setAttribute('aria-valuetext', `${total} 个步骤中已通过 ${complete} 个`);
    $('overallProgress').firstElementChild.style.width = `${total > 0 ? Math.min(100, complete / total * 100) : 0}%`;
    const offline = stages.filter(isOffline), onsite = stages.filter(stage => !isOffline(stage));
    $('offlineCount').textContent = `${offline.filter(stage => stage.status === 'complete').length} / ${offline.length}`;
    $('onsiteCount').textContent = `${onsite.filter(stage => stage.status === 'complete').length} / ${onsite.length}`;
    $('remainingCount').textContent = `${summary.remaining ?? total - complete} 个步骤待完成${summary.failed ? ` · ${summary.failed} 个步骤需排查` : ''}`;
    $('updatedAt').textContent = `更新于 ${fmtDate(snapshot.generated_at)}`;
    $('summaryHeadline').textContent = summary.headline || '每个步骤都有明确任务、验收条件和可追溯的证据。';
    const session = snapshot.session;
    $('sessionInfo').textContent = session ? `${session.robot_id} · ${session.station_id}${session.configuration_changed ? ' · 配置已变化，受影响步骤待复核' : ' · 当前现场会话'}` : '未开启现场会话 · 可先完成离线准备';
    $('sessionButtonLabel').textContent = session ? '现场会话' : '开启现场会话';
    state.nextId = summary.next_step_id || null;
    const next = stageById(state.nextId);
    $('nextHeading').textContent = next ? next.title : summary.workflow_complete ? '所有部署步骤已有通过记录' : '核对当前步骤与缺失证据';
    $('nextDescription').textContent = next ? next.next_action || next.description : summary.workflow_complete ? '向导记录完成；实际硬件状态仍以当前现场核验为准。' : '从部署流程选择步骤，查看前置条件与待办任务。';
    $('nextButton').disabled = !next;
    if (!stageById(state.selectedId)) state.selectedId = next?.id || stages[0]?.id || null;
    renderStageList();
    renderStageDetail();
    renderExperiments();
    renderScanErrors();
    updateActionAvailability();
  }

  function renderStageList() {
    const signature = JSON.stringify([state.selectedId, state.snapshot.stages.map(stage => [stage.id, stage.title, stage.status, stage.phase, stage.dependencies])]);
    if (signature === state.listSignature) return;
    state.listSignature = signature;
    const fragment = document.createDocumentFragment();
    state.snapshot.stages.forEach((stage, index) => {
      const button = el('button', `stage-button ${statusClass(stage.status)}${state.selectedId === stage.id ? ' active' : ''}`);
      button.type = 'button'; button.dataset.stageId = stage.id;
      button.setAttribute('aria-current', state.selectedId === stage.id ? 'step' : 'false');
      button.setAttribute('aria-label', `第 ${index + 1} 步 ${stage.title}，${stageNames[stage.status] || '状态未知'}`);
      const number = el('span', 'stage-number', stage.status === 'complete' ? '✓' : stage.status === 'failed' ? '!' : String(index + 1).padStart(2, '0'));
      number.setAttribute('aria-hidden', 'true');
      const content = el('span', 'stage-button-content');
      content.append(el('span', 'stage-button-title', stage.title));
      const meta = el('span', 'stage-button-meta');
      meta.append(el('span', 'stage-mini-status', stageNames[stage.status] || '状态未知'), el('span', '', '·'), el('span', '', isOffline(stage) ? '离线软件' : '现场验收'));
      content.append(meta); button.append(number, content);
      if (stage.id === state.selectedId) button.append(el('span', 'stage-arrow', '›'));
      fragment.append(button);
    });
    $('stageList').replaceChildren(fragment);
  }

  function selectStage(id, focus = false) {
    if (!stageById(id)) return;
    saveDraft();
    state.selectedId = id;
    renderStageList();
    renderStageDetail();
    if (focus) { $('stageDetail').scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'start' }); $('stageDetail').focus({ preventScroll: true }); }
  }

  function renderStageDetail() {
    const stage = stageById(state.selectedId);
    if (!stage) return;
    const index = state.snapshot.stages.indexOf(stage) + 1;
    $('stageEyebrow').textContent = `STEP ${String(index).padStart(2, '0')} / ${isOffline(stage) ? 'OFFLINE · 离线软件' : 'ONSITE · 现场验收'}`;
    $('stageTitle').textContent = stage.title;
    $('stageDescription').textContent = stage.description || '';
    $('stageStatus').className = `status-chip ${statusClass(stage.status)}`;
    $('stageStatus').textContent = stageNames[stage.status] || stage.status || '未知';
    $('stageNextAction').textContent = stage.next_action || '逐项核对该步骤条件，保存可追溯的操作记录。';
    const deps = list(stage.dependencies);
    $('dependencies').replaceChildren(el('span', '', deps.length ? '前置步骤' : '起始步骤 · 无前置依赖'));
    deps.forEach(id => { const dep = stageById(typeof id === 'object' ? id.id : id); const button = el('button', `dependency-button${dep?.status === 'complete' ? '' : ' missing'}`, `${dep?.status === 'complete' ? '✓' : '○'} ${dep?.title || textValue(id)}`); button.type = 'button'; button.dataset.stageId = dep?.id || id; $('dependencies').append(button); });
    const blockers = list(stage.blockers);
    $('blockerSection').hidden = !blockers.length;
    $('blockers').replaceChildren(...blockers.map(item => el('li', '', textValue(item))));
    const checks = list(stage.checks);
    $('checkCount').textContent = `${checks.filter(check => check.passed === true || check.status === 'passed').length} / ${checks.length} 已满足`;
    $('checks').replaceChildren(...checks.map(check => {
      const passed = check.passed === true || check.status === 'passed';
      const failed = check.passed === false || ['blocked', 'failed'].includes(check.status);
      const row = el('div', `check-row ${passed ? 'passed' : failed ? 'blocked' : 'missing'}`);
      row.append(el('span', 'check-icon', passed ? '✓' : failed ? '!' : '○'));
      const body = el('div'); body.append(el('strong', '', check.label || check.id || '检查项')); if (check.detail) body.append(el('p', '', textValue(check.detail))); row.append(body, el('span', 'check-label', passed ? '已满足' : failed ? '待解决' : '待核验')); return row;
    }));
    if (!checks.length) $('checks').replaceChildren(empty('暂无自动检查结果', '请对照下方现场确认条件与该步骤任务。'));
    const evidence = list(stage.evidence);
    $('evidenceList').replaceChildren(...evidence.map(item => {
      const row = el('div', 'evidence-row'), body = el('div', 'evidence-body');
      row.append(el('span', 'evidence-icon', '▤'));
      body.append(el('strong', '', item.label || artifactPath(item) || '现场记录'));
      body.append(el('p', '', `${scopeName(item.scope || item.provenance)}${item.timestamp ? ` · ${fmtDate(item.timestamp)}` : ''}${item.note ? ` · ${textValue(item.note)}` : ''}`));
      row.append(body);
      if (artifactPath(item)) { const button = el('button', 'button secondary small', '查看原文'); button.type = 'button'; button.addEventListener('click', () => openArtifact(artifactPath(item))); row.append(button); }
      return row;
    }));
    if (!evidence.length) $('evidenceList').replaceChildren(empty('该步骤尚无可用证据', '运行该步骤工具，或登记真实现场结果与对应文件。'));
    renderOperations(stage);
    if (state.formStage !== stage.id) loadRecordForm(stage);
    updateFormRequirements();
  }

  function renderOperations(stage) {
    const operations = list(stage.operations);
    const signature = JSON.stringify([stage.id, operations]);
    if (signature !== state.operationsSignature) {
      state.operationsSignature = signature; state.operationStage = stage.id;
      $('operations').replaceChildren();
      if (!operations.length) $('operations').append(empty('按该步骤说明完成现场操作', '当前步骤未提供自动工具；对照检查项完成后，登记实际结果。'));
      operations.forEach(operation => {
        const card = el('div', 'operation-card');
        const heading = el('div', 'operation-head'), copy = el('div');
        copy.append(el('h4', '', operation.label || operation.id), el('p', '', operation.description || ''));
        heading.append(copy); card.append(heading);
        if (operation.url) { const link = el('a', 'button secondary small', operation.label || '打开工具'); try { const url = new URL(operation.url, location.href); if (['http:', 'https:'].includes(url.protocol) && ['127.0.0.1', 'localhost', '[::1]'].includes(url.hostname)) { link.href = url.href; link.target = '_blank'; link.rel = 'noopener'; card.append(link); } } catch {} $('operations').append(card); return; }
        const form = el('form', 'operation-form');
        form.dataset.actionId = operation.id; form.dataset.stageId = stage.id;
        let pathInput = null;
        if (operation.accepts_input) {
          const label = el('label', '', operation.input_label || '输入报告路径');
          pathInput = document.createElement('input'); pathInput.type = 'text'; pathInput.name = 'input_path'; pathInput.value = operation.default_input || ''; pathInput.placeholder = operation.input_placeholder || 'runs/…/报告.json'; pathInput.spellcheck = false; pathInput.maxLength = 1024; pathInput.required = Boolean(operation.input_required); label.append(pathInput); form.append(label);
          if (operation.input_kind !== 'snapshot_directory') {
          const importButton = el('button', 'button secondary small', '导入 JSON'); importButton.type = 'button';
          const fileInput = document.createElement('input'); fileInput.type = 'file'; fileInput.accept = '.json,application/json'; fileInput.hidden = true; fileInput.setAttribute('aria-label', '选择要导入的 JSON 文件');
          importButton.addEventListener('click', () => fileInput.click());
          fileInput.addEventListener('change', async () => { const file = fileInput.files[0]; if (!file) return; importButton.disabled = true; importButton.textContent = '正在导入…'; try { if (file.size > 2 * 1024 * 1024) throw new Error('文件超过 2 MB，请选择更小的结构化 JSON 报告。'); const content = JSON.parse(await file.text()); const imported = await api('/api/deployment/import', { method: 'POST', body: { filename: file.name, content } }); if (!imported.path) throw new Error('导入结果未返回文件路径。'); pathInput.value = imported.path; toast('JSON 已导入，路径已填入该步骤工具'); } catch (error) { toast(`导入失败：${error.message}`, true); } finally { importButton.disabled = false; importButton.textContent = '导入 JSON'; fileInput.value = ''; } });
          form.append(importButton, fileInput);
          }
        }
        const run = el('button', 'button primary small action-button', operation.button_label || '运行该步骤工具 →'); run.type = 'submit'; run.dataset.actionId = operation.id; run.dataset.idleLabel = run.textContent; form.append(run);
        const parameters = list(operation.parameters);
        if (parameters.length) {
          const fields = el('div', 'operation-parameters');
          parameters.forEach(parameter => { const label = el('label', '', `${parameter.label || parameter.id}${parameter.unit ? ` · ${parameter.unit}` : ''}`); const input = document.createElement('input'); input.name = parameter.id; input.dataset.parameter = parameter.id; input.type = ['number', 'boolean'].includes(parameter.type) ? parameter.type === 'boolean' ? 'checkbox' : 'number' : 'text'; if (parameter.type === 'boolean') input.checked = Boolean(parameter.default); else input.value = parameter.default ?? ''; if (parameter.required) input.required = true; ['min', 'max', 'step'].forEach(key => { if (parameter[key] != null) input[key] = parameter[key]; }); if (input.type === 'number' && parameter.step == null) input.step = 'any'; label.append(input); fields.append(label); });
          card.append(fields);
          form.addEventListener('submit', event => { event.preventDefault(); if (!fields.querySelector(':invalid')) runAction(operation, stage.id, form, fields); else fields.querySelector(':invalid').reportValidity(); });
        } else form.addEventListener('submit', event => { event.preventDefault(); runAction(operation, stage.id, form, null); });
        card.append(form); $('operations').append(card);
      });
    }
    renderActionResults(stage.id);
  }

  function updateActionAvailability() {
    document.querySelectorAll('.action-button').forEach(button => { const busy = state.busyActions.has(button.dataset.actionId); button.disabled = busy || !state.connected || !state.csrf; button.textContent = busy ? '正在运行…' : button.dataset.idleLabel; });
  }

  async function runAction(operation, stageId, form, parametersContainer) {
    if (state.busyActions.has(operation.id)) return;
    if (!state.connected || !state.csrf) { toast('请先恢复本地服务连接。', true); return; }
    const parameters = {};
    parametersContainer?.querySelectorAll('[data-parameter]').forEach(input => { if (input.type === 'checkbox') parameters[input.name] = input.checked; else if (input.type === 'number' && input.value !== '') parameters[input.name] = Number(input.value); else if (input.value !== '') parameters[input.name] = input.value; });
    const inputPath = form.elements.input_path?.value.trim() || '';
    state.busyActions.add(operation.id); updateActionAvailability();
    try {
      const response = await api('/api/deployment/action', { method: 'POST', body: { action_id: operation.id, stage_id: stageId, ...(inputPath ? { input_path: inputPath } : {}), ...(Object.keys(parameters).length ? { parameters } : {}) }, timeout: 60000 });
      state.actionResults.set(stageId, { label: operation.label, response });
      if (state.selectedId === stageId) renderActionResults(stageId);
      await refresh();
    } catch (error) {
      state.actionResults.set(stageId, { label: operation.label, error: error.message });
      if (state.selectedId === stageId) renderActionResults(stageId);
    } finally { state.busyActions.delete(operation.id); updateActionAvailability(); }
  }

  function renderActionResults(stageId) {
    const result = state.actionResults.get(stageId);
    $('operationFeedback').replaceChildren();
    if (!result) return;
    const response = result.response || {};
    const failed = result.error || ['failed', 'error', 'blocked', 'needs_review', 'insufficient_evidence', 'failed_simulated', 'failure_latched', 'waiting_for_stop', 'stopped_reobserve_required', 'replan_required', 'waiting_for_observation'].includes(response.status);
    const container = el('div', `operation-result${failed ? ' failed' : ''}`);
    container.append(el('h4', '', `${result.label || '该步骤工具'} · ${result.error ? '未完成' : resultNames[response.status] || response.status || '已返回结果'}`));
    const summary = response.result?.summary || response.result?.message || response.result?.headline || response.result?.diagnosis?.title || response.result?.attempt?.error || response.result?.error || response.error || response.message;
    container.append(el('p', '', result.error || textValue(summary) || '工具结果已返回，请展开原文核对检查结论。'));
    container.append(el('p', '', '本次工具结果不代表现场通过，也不会改变机器人保护设置。'));
    if (!result.error) {
      renderReadableActionResult(container, response);
      const details = el('details'); details.append(el('summary', '', '展开本次工具结果'), el('pre', '', JSON.stringify(response.result ?? response, null, 2))); container.append(details);
      const download = el('button', 'button secondary small', response.action_id === 'evidence_template' ? '下载待填写模板 JSON ↓' : '下载工具结果 JSON ↓'); download.type = 'button'; download.addEventListener('click', () => downloadJSON(response.result ?? response, `${response.action_id || 'deployment-result'}.json`)); container.append(download);
      if (response.artifact_path) { const button = el('button', 'button text-button small', '查看保存的原始报告 ↗'); button.type = 'button'; button.addEventListener('click', () => openArtifact(response.artifact_path)); container.append(button); }
    }
    $('operationFeedback').append(container);
  }

  function downloadJSON(value, filename) {
    const url = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2) + '\n'], { type: 'application/json;charset=utf-8' }));
    const link = document.createElement('a'); link.href = url; link.download = filename; document.body.append(link); link.click(); link.remove(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function constraintTable(rows) {
    const wrap = el('div', 'constraint-table-wrap'), table = el('table', 'constraint-table'), head = el('thead'), heading = el('tr');
    ['约束 / 来源', '记录值', '阈值 / 关系', '差值', '判断'].forEach(label => heading.append(el('th', '', label))); head.append(heading); table.append(head);
    const body = el('tbody');
    rows.forEach(constraint => { const row = el('tr'); const name = el('td', '', constraint.name || '未命名约束'); if (constraint.source) name.append(el('p', 'muted', textValue(constraint.source))); const unit = constraint.unit ? ` ${constraint.unit}` : ''; row.append(name, el('td', '', constraint.actual == null ? '未知' : textValue(constraint.actual) + unit), el('td', '', constraint.limit == null ? '未知' : `${constraint.relation || ''} ${textValue(constraint.limit)}${unit}`.trim()), el('td', '', constraint.delta == null ? '未知' : `${Number.isFinite(constraint.delta) ? Number(constraint.delta.toPrecision(6)) : textValue(constraint.delta)}${unit}`), el('td', '', constraint.assessment == null ? '未知' : textValue(constraint.assessment))); if (constraint.passed === false) row.className = 'constraint-failed'; body.append(row); });
    table.append(body); wrap.append(table); return wrap;
  }

  function renderReadableActionResult(container, response) {
    const result = response.result || {}, diagnosis = result.diagnosis || {};
    if (response.action_id === 'inspect_snapshot' || result.kind === 'field_snapshot_preflight') {
      container.append(el('p', 'comparison-source', '只检查本地已保存的快照。采集时间与相机标识见原报告；历史照片不能代替当天观测。'));
      const metrics = result.metrics || {}, quality = result.quality || metrics.quality || {};
      const identity = result.identity || metrics.identity || {}, capture = result.capture || metrics.capture || {};
      const cards = el('div', 'comparison-grid');
      const cells = [
        ['有效深度点数', quality.point_count == null ? '未知' : String(quality.point_count), quality.valid_depth_fraction == null ? '点云或未提供像素占比' : `占所选像素 ${(quality.valid_depth_fraction * 100).toFixed(2)}%`],
        ['相机编号', identity.recorded_camera_serial || '未知', identity.serial_match == null ? '身份尚未核对' : identity.serial_match ? '与当前标定配置一致' : '与当前标定配置不一致'],
        ['文件声明的采集时刻', fmtDate(capture.captured_at_utc), '保存的数据；不是当前场景状态']
      ];
      cells.forEach(([label, value, note]) => { const cell = el('div', 'comparison-cell'); cell.append(el('span', '', label), el('strong', '', value), el('small', '', note)); cards.append(cell); });
      container.append(cards);
      for (const command of list(result.commands)) {
        const details = el('details');
        details.append(el('summary', '', command.label || '后续离线命令'));
        if (command.note) details.append(el('p', '', command.note));
        details.append(el('pre', '', command.command || ''));
        container.append(details);
      }
    }
    if (result.kind === 'constraint_candidate_comparison') {
      const comparison = el('div', 'comparison-grid');
      const passLabel = value => value == null ? '未知 · 数值证据不足' : value ? '满足这一条数值条件' : '不满足这一条数值条件';
      const original = result.original || {}, unit = result.unit ? ` ${result.unit}` : '';
      [['记录中的数值', original.actual == null ? '未知' : `${original.actual}${unit}`, original.name || '原记录中的数值'], ['当前阈值 · 保持原样', original.limit == null ? '未知' : `${original.relation || ''} ${original.limit}${unit}`, passLabel(result.original_passes)], ['候选阈值 · 仅试算', `${original.relation || ''} ${result.candidate_limit}${unit}`, passLabel(result.candidate_passes)]].forEach(([label, value, note]) => { const cell = el('div', 'comparison-cell'); cell.append(el('span', '', label), el('strong', '', value), el('small', '', note)); comparison.append(cell); });
      container.append(el('p', 'comparison-source', `输入来源：${scopeName(result.provenance || response.provenance)}${result.source_description ? ` · ${textValue(result.source_description)}` : ''}${response.input_path ? ` · ${response.input_path}` : ''}`));
      container.append(comparison, el('p', 'comparison-boundary', '候选条件满足 ≠ 实验通过。原始失败与活动保护均保留，候选只用于比较。'));
    } else if (list(diagnosis.constraints).length) container.append(constraintTable(list(diagnosis.constraints)));
    if (['tcp_calibration_candidate', 'hand_profile_candidate'].includes(result.kind)) {
      const training = result.training || {}, holdout = result.holdout || {};
      const samples = [...list(training.samples), ...list(holdout.samples)];
      const synthetic = list(result.blockers).includes('contains_synthetic_evidence') || samples.some(sample => sample?.provenance === 'synthetic');
      const valueLabel = value => value == null ? '未提供' : typeof value === 'number' && Number.isFinite(value) ? String(Number(value.toPrecision(6))) : textValue(value);
      container.append(el('p', 'comparison-source', synthetic ? '样本来源：含合成示例数据；误差为零也不代表真实机器人已完成标定。' : '样本来源：请结合原始样本来源与采集记录核对；数值误差不等于现场验证。'));
      const values = [
        ['训练样本', valueLabel(training.count), '用于拟合候选'],
        ['独立留出样本', valueLabel(holdout.count), '用于检查未参与拟合的样本']
      ];
      if (result.kind === 'tcp_calibration_candidate') {
        values.push(['留出最大位置误差', valueLabel(holdout.position_max_m), '单位：m'], ['留出最大姿态误差', valueLabel(holdout.angular_max_deg), '单位：度']);
      } else values.push(['留出最大角度误差', valueLabel(holdout.angle_max_abs_deci_degree), '单位：0.1 度（原始指令单位）']);
      const cards = el('div', 'comparison-grid');
      values.forEach(([label, value, note]) => { const cell = el('div', 'comparison-cell'); cell.append(el('span', '', label), el('strong', '', value), el('small', '', note)); cards.append(cell); });
      container.append(cards, el('p', 'comparison-boundary', '标定候选尚未启用，仍需独立现场验证；不会覆盖当前活动配置。'));
    }
    if (result.kind === 'hand_geometry_review') {
      const card = el('div', 'comparison-cell');
      card.append(el('span', '', '保守模型碰撞数量'), el('strong', '', result.collision_count == null ? '未提供' : textValue(result.collision_count)), el('small', '', '仅表示本次几何模型检查，不代表真实关节运动已验证'));
      const cards = el('div', 'comparison-grid'); cards.append(card); container.append(cards);
      const collisions = list(result.collisions);
      if (collisions.length) container.append(diagnosisBlock('碰撞位置 · 前 5 条', collisions.slice(0, 5).map(collision => `部件：${collision.component_id ?? '未提供'} → 障碍物：${collision.obstacle_id ?? '未提供'}；姿态：${list(collision.pose_ids).map(textValue).join('、') || '未提供'}`), 'observed'));
    }
    if (result.stage) {
      container.append(el('p', '', `该步骤状态：${stageNames[result.stage.status] || result.stage.status || '未知'}。`));
      const blockers = list(result.stage.blockers); if (blockers.length) container.append(diagnosisBlock('当前缺项', blockers, 'possible'));
      else container.append(el('p', '', '本次检查未返回额外阻碍；请以该步骤检查项与证据状态为准。'));
    }
    if (response.action_id === 'evidence_template') container.append(el('p', '', '下载模板后，按实际采集结果填写 outcome、provenance、operator、observed_at、checks 与 measurements。空模板不能登记通过；完成后导入 JSON，再将路径用于现场结果登记。'));
    if (!list(diagnosis.observed).length && list(result.blockers).length) container.append(diagnosisBlock('工具报告的阻碍', list(result.blockers).map(readableBlocker), 'possible'));
    if (list(result.reasons).length) container.append(diagnosisBlock('记录中的具体原因', result.reasons, 'observed'));
    if (list(diagnosis.observed).length) container.append(diagnosisBlock('已观测到的现象', diagnosis.observed, 'observed'));
    if (list(diagnosis.possible_causes).length) container.append(diagnosisBlock('可能原因 · 待验证', diagnosis.possible_causes, 'possible'));
    if (list(diagnosis.next_actions).length) container.append(diagnosisBlock('下一步建议', diagnosis.next_actions));
    const metrics = ['collision_free_for_proxy', 'deployment_pass', 'execution_allowed', 'hardware_commands_sent'];
    const metricLabels = { collision_free_for_proxy: '保守碰撞模型检查', deployment_pass: '是否满足部署通过', execution_allowed: '是否允许硬件执行', hardware_commands_sent: '本次硬件命令数' };
    if (response.action_id === 'check_hand') metrics.forEach(key => { if (result[key] != null) container.append(el('p', '', `${metricLabels[key]}：${typeof result[key] === 'boolean' ? result[key] ? '是' : '否' : textValue(result[key])}`)); });
  }

  function saveDraft() {
    if (!state.formStage) return;
    const form = $('recordForm'), criteria = {};
    $('criteriaFields').querySelectorAll('input[type=checkbox]').forEach(input => { criteria[input.dataset.criterionId] = input.checked; });
    state.drafts.set(state.formStage, { result: form.elements.result.value, operator: form.elements.operator.value, note: form.elements.note.value, artifact_path: form.elements.artifact_path.value, criteria, open: $('recordSection').open });
  }

  function loadRecordForm(stage) {
    state.formStage = stage.id; state.requestId = null;
    const form = $('recordForm'); form.reset();
    $('criteriaFields').replaceChildren(el('legend', '', '现场确认条件'));
    list(stage.criteria).forEach(criterion => { const label = el('label'); const input = document.createElement('input'); input.type = 'checkbox'; input.dataset.criterionId = criterion.id; label.append(input, el('span', '', criterion.label || criterion.id)); $('criteriaFields').append(label); });
    if (!list(stage.criteria).length) $('criteriaFields').append(el('p', 'muted', '该步骤未提供额外的人工确认条件。'));
    const draft = state.drafts.get(stage.id);
    if (draft) { ['result', 'operator', 'note', 'artifact_path'].forEach(key => { form.elements[key].value = draft[key] || (key === 'result' ? 'in_progress' : ''); }); $('criteriaFields').querySelectorAll('input').forEach(input => { input.checked = Boolean(draft.criteria[input.dataset.criterionId]); }); $('recordSection').open = draft.open; }
    else $('recordSection').open = false;
    $('recordFeedback').hidden = true;
  }

  function updateFormRequirements() {
    const form = $('recordForm');
    const passed = form.elements.result.value === 'passed', failed = form.elements.result.value === 'failed';
    const session = state.snapshot?.session;
    form.elements.artifact_path.required = passed;
    form.elements.note.placeholder = failed ? '必须填写：发生了什么、具体报错、当前已观察到的状态；不确定的原因请注明待排查' : '记录本次实际观察、已完成操作与仍需解决的问题';
    $('noteLabel').textContent = failed ? '失败现象与原因说明 · 必填' : passed ? '现场确认说明 · 必填' : '进展说明 · 必填';
    $('artifactLabel').querySelector('.optional').textContent = passed ? '通过时必填' : '进行中 / 失败时可选';
    $('criteriaFields').querySelectorAll('input').forEach(input => { input.required = passed; });
    $('recordSessionHint').textContent = session ? `当前现场会话：${session.robot_id} · ${session.station_id}${session.configuration_changed ? '。配置发生变化，受影响步骤待复核；请查看各步骤的具体阻碍。' : '。记录将关联到此会话。'}` : '尚未开启现场会话。保存进展、失败或通过记录前，请先在右上角建立会话。';
    $('recordSessionHint').className = `inline-hint${!session || session.configuration_changed ? ' warning' : ''}`;
    $('recordSubmit').disabled = state.recordBusy || !state.connected || !state.csrf || !session;
    $('recordSubmit').textContent = state.recordBusy ? '正在保存…' : passed ? '提交现场通过记录 →' : failed ? '保存失败记录 →' : '保存本次进展 →';
    $('recordHint').textContent = !state.connected ? '服务连接恢复后可以提交；已填写内容会保留。' : !session ? '请先建立现场会话，再保存本次记录。' : '提交后由服务端核验依赖与证据，不会直接完成后续步骤的验收。';
  }

  async function submitRecord(event) {
    event.preventDefault();
    if (state.recordBusy || !state.snapshot) return;
    const form = $('recordForm'), stageId = state.formStage, criteria = {};
    $('criteriaFields').querySelectorAll('input').forEach(input => { criteria[input.dataset.criterionId] = input.checked; });
    const values = { stage_id: stageId, result: form.elements.result.value, note: form.elements.note.value.trim(), artifact_path: form.elements.artifact_path.value.trim(), operator: form.elements.operator.value.trim(), session_id: state.snapshot.session?.id || null, criteria, request_id: state.requestId || token() };
    if (!values.note || !values.operator) { feedback('recordFeedback', '请填写实际操作员与具体说明。', true); return; }
    state.requestId = values.request_id;
    state.recordBusy = true; updateFormRequirements();
    try {
      await api('/api/deployment/record', { method: 'POST', body: values });
      state.drafts.delete(stageId); state.requestId = null;
      if (state.formStage === stageId) { form.elements.note.value = ''; $('recordFeedback').hidden = true; }
      await refresh();
      if (state.formStage === stageId) feedback('recordFeedback', '记录已保存。阶段状态以最新证据核验结果为准。'); toast('本次结果已保存');
    } catch (error) { if (state.formStage === stageId) feedback('recordFeedback', error.message, true); else toast(error.message, true); }
    finally { state.recordBusy = false; updateFormRequirements(); }
  }

  function renderExperiments() {
    if (!state.snapshot) return;
    const experiments = list(state.snapshot.experiments);
    $('experimentCount').textContent = experiments.length;
    const query = $('experimentSearch').value.toLowerCase().trim(), filter = $('experimentFilter').value;
    const signature = JSON.stringify([experiments, query, filter]);
    if (signature === state.experimentsSignature) return;
    state.experimentsSignature = signature;
    const visible = experiments.filter(experiment => {
      const failed = ['failed', 'error', 'fault', 'blocked', 'warning'].includes(experiment.status);
      const passed = ['passed', 'complete', 'completed', 'success'].includes(experiment.status);
      return (!query || textValue(experiment).toLowerCase().includes(query)) && (filter === 'all' || filter === 'failed' && failed || filter === 'passed' && passed || filter === 'pending' && !failed && !passed);
    });
    $('experimentList').replaceChildren();
    if (!visible.length) { $('experimentList').append(empty(experiments.length ? '没有匹配的实验记录' : '还没有实验记录', experiments.length ? '修改搜索词或筛选条件后重试。' : '完成该步骤工具或登记现场结果后，在这里追踪进展与问题。')); return; }
    visible.forEach(experiment => {
      const row = el('button', 'experiment-row'); row.type = 'button';
      row.append(statusChip(experiment.status));
      const body = el('span'); body.append(el('strong', 'experiment-title', experiment.title || '未命名实验'));
      const failed = ['failed', 'error', 'fault', 'blocked', 'warning', 'failed_simulated', 'failure_latched'].includes(experiment.status);
      const observed = list(experiment.diagnosis?.observed).find(item => textValue(item).trim());
      const detail = (failed ? experiment.error || observed || experiment.diagnosis?.title : experiment.diagnosis?.title || experiment.error) || stageById(experiment.stage_id)?.title || sourcePath(experiment);
      body.append(el('span', 'experiment-subtitle', textValue(detail)));
      row.append(body, el('span', 'experiment-provenance', scopeName(experiment.provenance)), el('span', 'experiment-time', fmtDate(experiment.timestamp)), el('span', 'experiment-arrow', '↗'));
      row.setAttribute('aria-label', `${experiment.title || '实验'}，${resultNames[experiment.status] || experiment.status || '状态未知'}，查看详情`);
      row.addEventListener('click', () => openExperiment(experiment)); $('experimentList').append(row);
    });
  }

  function renderScanErrors() {
    const errors = list(state.snapshot.scan_errors);
    $('scanErrorsSection').hidden = !errors.length;
    $('scanErrorsSummary').textContent = `${errors.length} 项报告读取提示 · 这些来源未能完整核验`;
    $('scanErrors').replaceChildren(...errors.map(error => el('li', '', textValue(error))));
  }

  function diagnosisBlock(title, values, className, note) {
    const section = el('section', `diagnosis-section ${className || ''}`);
    const heading = el('h3', '', title); if (note) heading.append(el('small', '', note)); section.append(heading);
    const items = list(values); if (items.length) { const ul = el('ul'); items.forEach(item => ul.append(el('li', '', textValue(item)))); section.append(ul); }
    return section;
  }

  function showInspector(title, eyebrow) {
    $('inspectorTitle').textContent = title;
    $('inspectorEyebrow').textContent = eyebrow;
    $('inspectorContent').replaceChildren();
    if (!$('inspectorDialog').open) $('inspectorDialog').showModal();
    $('inspectorDialog').scrollTop = 0;
  }

  function openExperiment(experiment) {
    state.inspectorExperiment = experiment;
    showInspector(experiment.title || '实验详情', 'EXPERIMENT DETAIL · 证据与诊断');
    const content = $('inspectorContent'), diagnosis = experiment.diagnosis || {};
    const meta = el('div', 'inspector-meta'); meta.append(statusChip(experiment.status), el('span', '', fmtDate(experiment.timestamp)), el('span', '', scopeName(experiment.provenance))); content.append(meta);
    const observed = list(diagnosis.observed);
    content.append(diagnosisBlock('已观测到的现象', observed.length ? observed : experiment.error ? [textValue(experiment.error)] : ['本条记录未提供明确的错误现象。'], 'observed', '记录可直接支持的事实'));
    const possible = list(diagnosis.possible_causes);
    content.append(diagnosisBlock('可能原因', possible.length ? possible : ['尚未定位。当前证据不足以判断根因，需要进一步核对原始报告。'], 'possible', '待验证，不等于已确认根因'));
    const constraints = list(diagnosis.constraints);
    if (constraints.length) {
      const section = diagnosisBlock('约束与记录值对照', [], '', '核对配置是否适合本次实验');
      const wrap = el('div', 'constraint-table-wrap'), table = el('table', 'constraint-table'), head = el('thead'), heading = el('tr');
      ['约束 / 来源', '记录值', '阈值 / 关系', '差值', '判断'].forEach(label => heading.append(el('th', '', label))); head.append(heading); table.append(head);
      const body = el('tbody'); constraints.forEach(constraint => { const row = el('tr'); const name = el('td', '', constraint.name || '未命名约束'); if (constraint.source) name.append(el('p', 'muted', textValue(constraint.source))); const unit = constraint.unit ? ` ${constraint.unit}` : ''; row.append(name, el('td', '', constraint.actual == null ? '未知' : textValue(constraint.actual) + unit), el('td', '', constraint.limit == null ? '未知' : `${constraint.relation || ''} ${textValue(constraint.limit)}${unit}`.trim()), el('td', '', constraint.delta == null ? '未知' : textValue(constraint.delta) + unit), el('td', '', constraint.assessment == null ? '未知' : textValue(constraint.assessment))); body.append(row); }); table.append(body); wrap.append(table); section.append(wrap, el('p', 'constraint-note', '阈值不匹配可能与模型、单位、场景、负载或目标有关。候选试算不修改当前保护设置；缺失的实测值不会推算成已确认结论。')); content.append(section);
    }
    const actions = list(diagnosis.next_actions);
    content.append(diagnosisBlock('建议的下一步', actions.length ? actions : ['核对本条记录的时间、来源与原始错误，再对照对应步骤的检查项。'], '', '不自动重试或放宽保护'));
    if (diagnosis.code) content.append(el('p', 'inspector-source', `诊断代码：${textValue(diagnosis.code)}`));
    content.append(el('p', 'inspector-source', `来源：${sourcePath(experiment) || '未提供来源路径'}\n记录时间：${textValue(experiment.timestamp) || '未记录'}\n证据范围：${scopeName(experiment.provenance)}`));
    const raw = el('details', 'raw-details'); raw.open = Boolean(experiment.error); raw.append(el('summary', '', '原始错误与记录参数'), el('pre', '', JSON.stringify({ error: experiment.error ?? null, parameters: experiment.parameters ?? experiment.params ?? null, ...experiment }, null, 2))); content.append(raw);
    if (sourcePath(experiment)) { const button = el('button', 'button secondary small', '读取来源报告原文 ↗'); button.type = 'button'; button.addEventListener('click', () => openArtifact(sourcePath(experiment), experiment)); content.append(button); }
  }

  async function openArtifact(path, backExperiment = null) {
    state.inspectorExperiment = backExperiment;
    showInspector('原始证据报告', 'SOURCE ARTIFACT · 受限文件读取');
    const content = $('inspectorContent');
    if (backExperiment) { const back = el('button', 'button text-button small', '← 返回实验诊断'); back.type = 'button'; back.addEventListener('click', () => openExperiment(backExperiment)); content.append(back); }
    content.append(el('p', 'inspector-source', path));
    const output = el('pre', 'artifact-content', '正在读取原始报告…'); content.append(output);
    try { const data = await api(`/api/deployment/artifact?path=${encodeURIComponent(path)}`); if (content.contains(output)) output.textContent = JSON.stringify(data.content ?? data, null, 2); }
    catch (error) { if (content.contains(output)) output.textContent = `无法读取该报告：${error.message}`; }
  }

  function openSession() {
    const form = $('sessionForm'), session = state.snapshot?.session;
    form.elements.robot_id.value = session?.robot_id || '';
    form.elements.station_id.value = session?.station_id || '';
    form.elements.note.value = session?.note || '';
    $('sessionFeedback').hidden = true;
    $('sessionDialogTitle').textContent = session ? '更新现场会话' : '建立现场会话';
    $('sessionDialog').showModal();
  }

  async function submitSession(event) {
    event.preventDefault();
    if (state.sessionBusy) return;
    const form = $('sessionForm');
    const payload = { robot_id: form.elements.robot_id.value.trim(), station_id: form.elements.station_id.value.trim(), note: form.elements.note.value.trim() };
    if (!payload.robot_id || !payload.station_id || !payload.note) { feedback('sessionFeedback', '请填写机器人、工位标识与本次现场说明。', true); return; }
    state.sessionBusy = true; $('sessionSubmit').disabled = true;
    try { await api('/api/deployment/session', { method: 'POST', body: payload }); await refresh(); $('sessionDialog').close(); toast('现场会话已保存，证据范围已更新'); }
    catch (error) { feedback('sessionFeedback', error.message, true); }
    finally { state.sessionBusy = false; $('sessionSubmit').disabled = false; }
  }

  function feedback(id, message, error = false) { const node = $(id); node.className = `form-feedback${error ? ' error' : ''}`; node.textContent = message; node.hidden = false; }
  let toastTimer;
  function toast(message, error = false) { clearTimeout(toastTimer); $('toast').textContent = message; $('toast').className = `toast${error ? ' error' : ''}`; $('toast').hidden = false; toastTimer = setTimeout(() => { $('toast').hidden = true; }, 5500); }

  const recordFileInput = document.createElement('input');
  recordFileInput.type = 'file'; recordFileInput.accept = '.json,application/json'; recordFileInput.hidden = true;
  document.body.append(recordFileInput);
  $('recordImportButton').addEventListener('click', () => recordFileInput.click());
  recordFileInput.addEventListener('change', async () => {
    const file = recordFileInput.files[0], stageId = state.formStage;
    if (!file) return;
    $('recordImportButton').disabled = true;
    try {
      if (file.size > 2 * 1024 * 1024) throw new Error('文件超过 2 MB，请选择更小的结构化 JSON 报告。');
      const imported = await api('/api/deployment/import', { method: 'POST', body: { filename: file.name, content: JSON.parse(await file.text()) } });
      if (!imported.path) throw new Error('导入结果未返回文件路径。');
      if (state.formStage === stageId) { $('recordForm').elements.artifact_path.value = imported.path; state.requestId = null; saveDraft(); }
      else { const draft = state.drafts.get(stageId) || {}; draft.artifact_path = imported.path; state.drafts.set(stageId, draft); }
      toast('证据 JSON 已导入，路径已填入对应步骤');
    } catch (error) { toast(`导入失败：${error.message}`, true); }
    finally { $('recordImportButton').disabled = false; recordFileInput.value = ''; }
  });

  $('refreshButton').addEventListener('click', () => refresh(true));
  $('nextButton').addEventListener('click', () => selectStage(state.nextId, true));
  $('stageList').addEventListener('click', event => { const button = event.target.closest('[data-stage-id]'); if (button) selectStage(button.dataset.stageId); });
  $('dependencies').addEventListener('click', event => { const button = event.target.closest('[data-stage-id]'); if (button) selectStage(button.dataset.stageId, true); });
  $('recordForm').addEventListener('submit', submitRecord);
  $('recordForm').addEventListener('input', () => { state.requestId = null; saveDraft(); });
  $('recordForm').addEventListener('change', () => { state.requestId = null; saveDraft(); updateFormRequirements(); });
  $('sessionButton').addEventListener('click', openSession);
  $('sessionForm').addEventListener('submit', submitSession);
  $('experimentSearch').addEventListener('input', renderExperiments);
  $('experimentFilter').addEventListener('change', renderExperiments);
  document.querySelectorAll('[data-close]').forEach(button => button.addEventListener('click', () => $(button.dataset.close).close()));
  document.querySelectorAll('dialog').forEach(dialog => dialog.addEventListener('click', event => { if (event.target === dialog) { const rect = dialog.getBoundingClientRect(); if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) dialog.close(); } }));
  document.addEventListener('visibilitychange', () => { if (!document.hidden) refresh(); });
  refresh();
  setInterval(() => { if (!document.hidden) refresh(); }, 5000);
})();
