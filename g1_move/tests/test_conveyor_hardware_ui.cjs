/* Execute the real display script with a tiny DOM and fake HTTP; no browser or device. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const script = fs.readFileSync(path.join(__dirname, '../src/g1_move/static/conveyor_hardware.js'), 'utf8');
const html = fs.readFileSync(path.join(__dirname, '../src/g1_move/static/conveyor.html'), 'utf8');

async function render(value, {pathname = '/hardware', actionError = null, beforePost = null, heightError = null} = {}) {
  const nodes = new Map(), requests = [];
  const timers = new Map();
  let pollError = null;
  const element = key => {
    if (!nodes.has(key)) nodes.set(key, {
      textContent: '', hidden: false, disabled: false, attributes: {}, listeners: {}, classList: {add() {}, toggle() {}},
      setAttribute(name, data) {this.attributes[name] = data;},
      getAttribute(name) {return this.attributes[name];},
      removeAttribute(name) {delete this.attributes[name];},
      addEventListener(name, callback) {this.listeners[name] = callback;}, replaceChildren(...children) {this.children = children;},
      appendChild(child) {(this.children ||= []).push(child);},
    });
    return nodes.get(key);
  };
  const context = {
    document: {body: element('body'), hidden: false, getElementById: element,
      querySelector: element, querySelectorAll: () => [], addEventListener() {},
      createElement: () => ({textContent: '', attributes: {}, children: [],
        setAttribute(name, value) {this.attributes[name] = value;},
        replaceChildren(...children) {this.children = children;},
        appendChild(child) {this.children.push(child);}})},
    window: {location: {pathname}, addEventListener() {}},
    MutationObserver: class {observe() {} disconnect() {}}, AbortController,
    setTimeout: (callback, delay) => {timers.set(delay, callback); return delay;}, clearTimeout() {},
    fetch: async (url, options) => {
      requests.push({url, options});
      if (url === '/api/hardware-context' && pollError) throw pollError;
      if (url === '/api/control-token') return {ok: true, json: async () => ({token: 'local-page-token'})};
      if (options?.method === 'POST' && beforePost) await beforePost();
      if (options?.method === 'POST' && actionError) return {ok: false, status: 400, json: async () => ({error: actionError})};
      if (url === '/api/hardware-grasp-height') {
        if (heightError) throw heightError;
        return {ok: true, json: async () => value.grasp_height || {available:false, busy:false, can_adjust:false, can_record:false}};
      }
      return {ok: true, json: async () => value};
    },
  };
  vm.runInNewContext(script, context);
  await new Promise(resolve => setImmediate(resolve));
  return {
    text: id => element(id).children?.map(child => child.textContent).join(' ') || element(id).textContent,
    requests, node: element,
    click: async id => {assert.equal(typeof element(id).listeners.click, 'function', id + ' click handler'); await element(id).listeners.click();},
    poll: async () => {await timers.get(1000)?.();},
    failPoll: error => {pollError = error;},
    failHeight: error => {heightError = error;},
  };
}

(async () => {
  assert.match(html, /id="hardware-preaction"[^>]*>第一步 · 预动作＋转腰/);
  assert.match(html, /id="hardware-preaction-no-waist"[^>]*>第一步 · 仅预动作/);
  assert.match(html, /仅预动作保持当前腰角，不自动归零/);
  const value = {
    lift_reference_m: .1491118920057488,
    lift_reference_source: {kind: 'column_motion_result_snapshot', continuous_feedback: false, current_boot_verified: true},
    onsite_observations: {source: 'operator_measurement', shoulder_gap_m: .23, belt_top_height_m: .82,
      rotation_clearance_confirmed: true, confirmation_scope: 'rotation_only', full_path_verified: false,
      stationary_right_shoulder_clearance_operator_confirmed: true,
      stationary_right_shoulder_scope: 'current_pose_right_arm_fixed'},
    baseline: {label: '2026-10-25 仿真基线', shoulder_gap_m: .25, column_raise_m: .15},
    geometry_confirmed: true,
    hardware_debug_request_received: true,
    protection: {first_step: {blockers: ['缺少覆盖当前步骤的真实动作授权'],
      checks: {authorization: {passed: false, reason: '缺少覆盖当前步骤的真实动作授权'}}}},
  };
  let shown = await render(value);
  assert.match(shown.text('hardware-column'), /149 mm.*升柱.*快照.*非连续/);
  assert.match(shown.text('hardware-geometry'), /23 cm.*82 cm/);
  assert.match(shown.text('hardware-geometry'), /仅确认旋转不碰桌/);
  assert.match(shown.text('hardware-geometry'), /完整.*路径尚未核验/);
  assert.match(shown.text('hardware-geometry'), /当前姿态右肩.*右臂保持/);
  assert.doesNotMatch(shown.text('hardware-geometry'), /工位已确认/);
  assert.match(shown.text('hardware-baseline'), /25 cm/);
  assert.match(shown.text('hardware-protection-stage'), /已收到本次真机调试请求/);
  assert.match(shown.text('hardware-protection-blockers'), /执行器尚未接入步骤授权/);
  assert.doesNotMatch(shown.text('hardware-protection-blockers'), /缺少覆盖当前步骤的真实动作授权/);
  assert.deepEqual(shown.requests.map(row => row.url), ['/api/hardware-context', '/api/hardware-grasp-height']);
  assert(shown.requests.every(row => !row.options.method || row.options.method === 'GET'));
  for (const current_boot_verified of [false, undefined, 1]) {
    shown = await render({...value, lift_reference_source: {...value.lift_reference_source, current_boot_verified}});
    assert.match(shown.text('hardware-column'), /旧参考 149 mm.*待本次升柱确认/);
    assert.doesNotMatch(shown.text('hardware-column'), /本次.*结果快照/);
    assert(shown.requests.every(row => !row.options.method || row.options.method === 'GET'));
  }
  shown = await render({...value, demo_mode: true, lift_reference_source: {kind:'column_motion_result_snapshot'}});
  assert.match(shown.text('hardware-column'), /149 mm.*演示.*非实测/);
  assert.doesNotMatch(shown.text('hardware-column'), /旧参考|待本次升柱确认/);
  shown = await render({lift_reference_m: null, onsite_observations: {
    source: 'operator_measurement', shoulder_gap_m: NaN, belt_top_height_m: Infinity,
    rotation_clearance_confirmed: 'true', confirmation_scope: 'rotation_only'}});
  assert.match(shown.text('hardware-column'), /未知/);
  assert.match(shown.text('hardware-geometry'), /肩距近边 未知.*带面离地 未知/);
  assert.doesNotMatch(shown.text('hardware-geometry'), /仅确认旋转不碰桌|NaN|Infinity/);
  const ready = {workflow: {stage: 'ready', busy: false, can_prepare: true, can_grasp: false, message: '等待第一步'}};
  assert.match(html, /id="hardware-preaction-speed"/);
  shown = await render({...ready, execution_contract:{preaction_speed_scale:2}});
  assert.equal(shown.text('hardware-preaction-speed'), '下次预动作2×');
  assert(shown.requests.every(row => row.options?.method !== 'POST'));
  shown = await render({...ready, execution_contract:{preaction_speed_scale:2},
    workflow:{...ready.workflow, operation:'prepare', stage:'executing_preaction',
      telemetry:{preaction_speed_scale:1, planned_duration_s:52.37}}});
  assert.equal(shown.text('hardware-preaction-speed'), '本轮预动作1× · 计划 52.4 s');
  shown = await render({...ready, execution_contract:{preaction_speed_scale:2},
    workflow:{...ready.workflow, operation:'prepare', stage:'prepared',
      result:{preaction_speed_scale:2, planned_duration_s:27.69}}});
  assert.equal(shown.text('hardware-preaction-speed'), '本轮预动作2× · 计划 27.7 s');
  shown = await render({...ready, execution_contract:{preaction_speed_scale:2},
    workflow:{...ready.workflow, operation:'grasp', telemetry:{preaction_speed_scale:1}},
    preaction_record:{stage:'preaction_completed', preaction_speed_scale:1, planned_duration_s:52.37}});
  assert.equal(shown.text('hardware-preaction-speed'), '下次预动作2×');
  assert.match(shown.text('hardware-preaction-status'), /预动作1×.*计划 52\.4 s/);
  for (const scale of [undefined, '2', NaN, Infinity, 0, 3]) {
    shown = await render({...ready, execution_contract:{preaction_speed_scale:scale}});
    assert.equal(shown.text('hardware-preaction-speed'), '预动作倍率待读取');
  }
  shown = await render(ready);
  assert.equal(shown.node('hardware-preaction').disabled, false);
  assert.equal(shown.node('hardware-preaction-no-waist').disabled, false);
  assert.equal(shown.node('hardware-grasp').disabled, true);
  assert.equal(shown.node('.workspace').hidden, true);
  assert.deepEqual(shown.requests.map(row => row.url), ['/api/hardware-context', '/api/hardware-grasp-height']);
  assert.equal(shown.node('hardware-auto-grasp-option').hidden, true, 'the old server does not offer automatic handoff');
  const autoReady = {workflow: {...ready.workflow, auto_grasp_available:true},
    execution_contract: {execution_mode:'predictive_topdown', sorting:{available:true, default_enabled:true}},
    target_motion_settings: {mode:'manual', manual_speed_cm_s:1.5, manual_direction:'robot_right'}};
  shown = await render(autoReady);
  assert.equal(shown.node('hardware-auto-grasp-option').hidden, false);
  assert.equal(shown.node('hardware-auto-grasp').checked, false);
  assert.equal(shown.node('hardware-auto-grasp').disabled, false);
  await shown.click('hardware-preaction');
  assert.deepEqual(JSON.parse(shown.requests.find(row => row.url === '/api/hardware-preaction').options.body),
    {preaction_mode:'with_waist'});
  shown = await render(autoReady);
  shown.node('hardware-auto-grasp').checked = true;
  await shown.poll();
  assert.equal(shown.node('hardware-auto-grasp').checked, true);
  assert(shown.requests.every(row => row.options?.method !== 'POST'), 'selecting the option does not start motion');
  await shown.click('hardware-preaction-no-waist');
  const autoPosts = shown.requests.filter(row => row.options?.method === 'POST');
  assert.deepEqual(autoPosts.map(row => row.url), ['/api/hardware-preaction']);
  assert.deepEqual(JSON.parse(autoPosts[0].options.body), {preaction_mode:'without_waist',
    auto_grasp:{grasp_control_mode:'coordinated', target_motion:autoReady.target_motion_settings, sort_after_lift:true}});
  assert.equal(shown.node('hardware-auto-grasp').checked, false, 'the next run requires a new opt-in');
  const pendingLayout = {...autoReady, execution_contract:{...autoReady.execution_contract,
    sorting:{available:false, default_enabled:true, reason:'需要先完成第一步'}}};
  shown = await render(pendingLayout);
  assert.equal(shown.node('hardware-sort-after-lift').disabled, true, 'manual sorting still requires a checked layout');
  shown.node('hardware-auto-grasp').checked = true;
  shown.node('hardware-auto-grasp').listeners.change();
  assert.equal(shown.node('hardware-sort-after-lift').disabled, false);
  assert.equal(shown.node('hardware-sort-after-lift').checked, true, 'automatic sorting honors the configured default');
  assert.match(shown.text('hardware-sorting-readiness'), /核对通过才开始抓取/);
  await shown.click('hardware-preaction');
  assert.equal(JSON.parse(shown.requests.find(row => row.url === '/api/hardware-preaction').options.body)
    .auto_grasp.sort_after_lift, true);
  shown = await render(pendingLayout);
  shown.node('hardware-auto-grasp').checked = true;
  shown.node('hardware-auto-grasp').listeners.change();
  shown.node('hardware-sort-after-lift').checked = false;
  shown.node('hardware-sort-after-lift').listeners.change();
  await shown.poll();
  await shown.click('hardware-preaction');
  assert.equal(JSON.parse(shown.requests.find(row => row.url === '/api/hardware-preaction').options.body)
    .auto_grasp.sort_after_lift, false, 'automatic sorting honors the operator opting out');
  shown = await render(autoReady);
  shown.node('hardware-auto-grasp').checked = true;
  shown.node('hardware-grasp-control-mode').value = 'fixed';
  shown.node('hardware-grasp-control-mode').listeners.change();
  await shown.click('hardware-preaction');
  assert.deepEqual(JSON.parse(shown.requests.find(row => row.url === '/api/hardware-preaction').options.body),
    {preaction_mode:'with_waist',
      auto_grasp:{grasp_control_mode:'fixed', target_motion:autoReady.target_motion_settings, sort_after_lift:false}});
  shown = await render(autoReady);
  shown.node('hardware-auto-grasp').checked = true;
  shown.node('hardware-motion-speed').value = '';
  await shown.click('hardware-preaction');
  assert.match(shown.text('hardware-motion-error'), /方块速度请输入/);
  assert(shown.requests.every(row => row.options?.method !== 'POST'));
  shown = await render({...autoReady, workflow:{...autoReady.workflow, stage:'countdown', busy:true,
    can_grasp:false, auto_grasp_after_preaction:true, countdown_remaining_s:.8}});
  assert.equal(shown.node('hardware-grasp').disabled, true);
  assert.equal(shown.node('hardware-auto-grasp').disabled, true);
  assert.match(shown.text('hardware-countdown'), /0\.8.*即将自动抓取/);
  assert(shown.requests.every(row => row.options?.method !== 'POST'), 'the server owns automatic handoff');
  assert.match(html, /id="hardware-scene-gap"/);
  assert.match(html, /id="hardware-scene-lateral"/);
  assert.match(html, /id="hardware-scene-height"/);
  const scene = {shoulder_gap_m:.23, lateral_offset_m:0, belt_height_adjust_m:0};
  shown = await render({...ready, scene_settings:scene,
    scene_baseline:{...scene, belt_top_agv_m:.709, belt_top_world_m:.822}});
  assert.equal(shown.node('hardware-scene-gap').value, '23.0');
  shown.node('hardware-scene-gap').value = '28';
  shown.node('hardware-scene-lateral').value = '-3';
  shown.node('hardware-scene-height').value = '5.6';
  shown.node('hardware-scene-height').listeners.input();
  await shown.poll();
  assert.equal(shown.node('hardware-scene-height').value, '5.6', 'polling preserves a pending scene edit');
  await shown.click('hardware-scene-apply');
  const submittedScene = JSON.parse(shown.requests.find(row => row.url === '/api/hardware-scene-settings').options.body);
  assert.equal(submittedScene.shoulder_gap_m, .28);
  assert.equal(submittedScene.lateral_offset_m, -.03);
  assert(Math.abs(submittedScene.belt_height_adjust_m-.056) < 1e-10);
  assert.equal(shown.requests.some(row => row.url === '/api/hardware-preaction'), false);
  shown = await render({...ready, workflow:{...ready.workflow, stage:'prepared', can_prepare:false, can_grasp:true}, scene_settings:scene});
  assert.equal(shown.node('hardware-scene-apply').disabled, true);
  shown = await render({...ready, scene_settings:scene});
  shown.node('hardware-scene-height').value = '25';
  shown.node('hardware-scene-height').listeners.input();
  await shown.click('hardware-scene-apply');
  assert.equal(shown.requests.some(row => row.url === '/api/hardware-scene-settings'), false);
  assert.match(shown.text('hardware-scene-error'), /-20.*20/);
  shown = await render(ready);
  await shown.click('hardware-preaction');
  assert.deepEqual(shown.requests.filter(row => row.options?.method === 'POST').map(row => row.url), ['/api/hardware-preaction']);
  assert.deepEqual(JSON.parse(shown.requests.find(row => row.options?.method === 'POST').options.body), {preaction_mode: 'with_waist'});
  shown = await render(ready);
  await shown.click('hardware-preaction-no-waist');
  assert.deepEqual(shown.requests.filter(row => row.options?.method === 'POST').map(row => row.url), ['/api/hardware-preaction']);
  assert.deepEqual(JSON.parse(shown.requests.find(row => row.options?.method === 'POST').options.body), {preaction_mode: 'without_waist'});
  const waiting = {workflow: {stage: 'waiting_target', busy: true, can_prepare: false, can_grasp: false,
    countdown_remaining_s: 0, message: '等待真实相机定位；网络候选准备中', error: null}};
  shown = await render(waiting);
  assert.match(shown.text('hardware-workflow-message'), /等待真实相机定位.*网络候选准备中/);
  assert.equal(shown.node('hardware-preaction').disabled, true);
  assert.equal(shown.node('hardware-preaction-no-waist').disabled, true);
  await shown.click('hardware-preaction-no-waist');
  assert.equal(shown.node('hardware-grasp').disabled, true);
  await shown.poll();
  assert(shown.requests.every(row => row.options?.method !== 'POST'));
  shown.failPoll(new Error('temporary network interruption'));
  await shown.poll();
  assert.match(shown.text('hardware-workflow-message'), /等待真实相机定位/);
  assert.match(shown.text('hardware-camera-status'), /等待现场状态连接恢复/);
  assert.equal(shown.node('hardware-preaction').disabled, true);
  assert.equal(shown.node('hardware-preaction-no-waist').disabled, true);
  assert.equal(shown.node('hardware-grasp').disabled, true);
  assert(shown.requests.every(row => row.options?.method !== 'POST'));
  const watching = {target_motion_settings:{mode:'manual', manual_speed_cm_s:4, manual_direction:'robot_left'},
    workflow: {stage: 'watching', busy: false, can_prepare: false, can_grasp: true, message: '预动作完成，保持观察'}};
  const sortingReady = {...watching, execution_contract:{sorting:{available:true, default_enabled:true,
    physical_layout_verified:false, layout_basis:'operator_approved_conservative_scene_envelope'}}};
  shown = await render(sortingReady);
  assert.equal(shown.node('hardware-sort-after-lift').checked, true);
  assert.equal(shown.node('hardware-sort-after-lift').disabled, false);
  assert.match(shown.text('hardware-sorting-readiness'), /工位模型.*尚待验证/);
  assert(shown.requests.every(row => row.options?.method !== 'POST'), 'default selection never starts a motion');
  shown.node('hardware-sort-after-lift').checked = false;
  shown.node('hardware-sort-after-lift').listeners.change();
  await shown.poll();
  assert.equal(shown.node('hardware-sort-after-lift').checked, false, 'polling preserves operator opt-out');
  shown = await render(sortingReady);
  await shown.click('hardware-grasp');
  assert.equal(JSON.parse(shown.requests.find(row => row.options?.method === 'POST').options.body).sort_after_lift, true);
  const returnedSorting = {...sortingReady, workflow: {...watching.workflow,
    stage: 'prepared', can_grasp: true,
    result: {prepared_for_next_grasp: true, sorting: {
      preaction_hold_verified: {stream_session_id: 'same-live-hold'},
      return_to_preaction: {returned_to_preaction: true, measured_arrival: true, nominal_arrival: true}}}}};
  shown = await render(returnedSorting);
  assert.equal(shown.node('hardware-grasp').disabled, false);
  assert.match(shown.text('hardware-workflow-stage'), /已返回预抓取位并保持/);
  assert.match(shown.text('hardware-workflow-message'), /直接点击第二步/);
  assert(shown.requests.every(row => row.options?.method !== 'POST'), 'return never starts the next grasp');
  await shown.click('hardware-grasp');
  assert.equal(shown.requests.filter(row => row.url === '/api/hardware-grasp' && row.options?.method === 'POST').length, 1);
  shown = await render({...sortingReady, workflow:{...watching.workflow, stage:'completed',
    can_grasp:false, message:'放置路径不可用',
    result:{sorting:{status:'blocked_holding', reason_code:'release_not_settled'}}}});
  assert.match(shown.text('hardware-workflow-stage'), /未确认停稳/);
  assert.match(shown.text('hardware-workflow-message'), /放置区上方/);
  assert.equal(shown.node('hardware-grasp').disabled, true);
  shown = await render(sortingReady);
  shown.node('hardware-grasp-control-mode').value = 'fixed';
  shown.node('hardware-grasp-control-mode').listeners.change();
  assert.equal(shown.node('hardware-sort-after-lift').checked, false);
  assert.equal(shown.node('hardware-sort-after-lift').disabled, true);
  shown = await render({...watching, execution_contract:{sorting:{available:false, default_enabled:true}}});
  assert.equal(shown.node('hardware-sort-after-lift').checked, false);
  assert.equal(shown.node('hardware-sort-after-lift').disabled, true);
  const heightReady = {available:true, busy:false, stage:'ready', current_height_m:.8035,
    recorded_height_m:null, enabled:false, can_adjust:true, can_record:true, message:'预动作保持中'};
  shown = await render({...watching, grasp_height:heightReady});
  assert.match(shown.text('hardware-grasp-height-current'), /80\.35 cm/);
  assert.equal(shown.node('hardware-grasp-height-down').disabled, false);
  assert.equal(shown.node('hardware-grasp-height-record').disabled, false);
  assert.equal(shown.node('hardware-grasp-height-disable').disabled, true);
  await shown.poll();
  assert(shown.requests.every(row => row.options?.method !== 'POST'), 'height polling never commands motion or records a height');
  for (const [id, action] of [['up','up'], ['down','down'], ['record','record'], ['disable','disable']]) {
    shown = await render({...watching, grasp_height:{...heightReady, enabled:true, recorded_height_m:.78}});
    await shown.click('hardware-grasp-height-' + id);
    const posts = shown.requests.filter(row => row.options?.method === 'POST');
    assert.deepEqual(posts.map(row => row.url), ['/api/hardware-grasp-height']);
    assert.deepEqual(JSON.parse(posts[0].options.body), {action});
    assert.equal(posts[0].options.headers['X-Control-Token'], 'local-page-token');
  }
  assert.match(shown.text('hardware-grasp-height-recorded'), /78\.00 cm/);
  assert.match(shown.text('hardware-grasp-height-mode'), /固定.*手姿/);
  shown = await render({...watching, grasp_height:{...heightReady, can_adjust:false, can_record:true}});
  assert.equal(shown.node('hardware-grasp-height-up').disabled, true);
  assert.equal(shown.node('hardware-grasp-height-record').disabled, false);
  for (const additions of [
    {grasp_height:{...heightReady, busy:true}},
    {grasp_height:{...heightReady, available:false}},
    {grasp_height:heightReady, workflow:{...watching.workflow, busy:true}},
    {grasp_height:heightReady, column:{busy:true}}
  ]) {
    shown = await render({...watching, ...additions});
    for (const id of ['up','down','record','disable']) {
      assert.equal(shown.node('hardware-grasp-height-' + id).disabled, true);
      await shown.click('hardware-grasp-height-' + id);
    }
    assert(shown.requests.every(row => row.options?.method !== 'POST'));
  }
  shown = await render({...watching, grasp_height:{...heightReady, busy:true}});
  assert.equal(shown.node('hardware-grasp').disabled, true, 'height motion and second step cannot overlap');
  shown.failHeight(new Error('height response interrupted')); await shown.poll();
  assert.equal(shown.node('hardware-grasp').disabled, true, 'an unreadable height state must not clear a known ongoing adjustment');
  let finishHeight;
  const heightWait = new Promise(resolve => {finishHeight = resolve;});
  shown = await render({...watching, grasp_height:heightReady}, {beforePost:() => heightWait});
  const pendingHeight = shown.click('hardware-grasp-height-down');
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(shown.node('hardware-grasp-height-up').disabled, true);
  assert.equal(shown.node('hardware-grasp').disabled, true);
  assert.equal(shown.node('hardware-stop').disabled, false, 'global stop remains available during height adjustment');
  await shown.click('hardware-grasp-height-down');
  assert.equal(shown.requests.filter(row => row.options?.method === 'POST').length, 1);
  finishHeight(); await pendingHeight;
  shown = await render({...watching, grasp_height:heightReady}, {heightError:new Error('height state unavailable')});
  assert.equal(shown.node('hardware-grasp-height-record').disabled, true);
  assert.equal(shown.node('hardware-grasp').disabled, false, 'missing optional height interface must not break the existing workbench');
  shown = await render({...watching, grasp_height:heightReady}, {actionError:'高度微调尚未完成'});
  await shown.click('hardware-grasp-height-record');
  assert.match(shown.text('hardware-grasp-height-error'), /高度微调尚未完成/);
  assert.equal(shown.requests.filter(row => row.options?.method === 'POST').length, 1, 'failed height action is never retried');
  shown = await render({...watching, grasp_height:heightReady});
  shown.failPoll(new Error('context stale')); await shown.poll();
  assert.equal(shown.node('hardware-grasp-height-down').disabled, true);
  shown = await render(watching);
  await shown.click('hardware-grasp');
  assert.deepEqual(shown.requests.filter(row => row.options?.method === 'POST').map(row => row.url), ['/api/hardware-grasp']);
  assert.deepEqual(JSON.parse(shown.requests.find(row => row.options?.method === 'POST').options.body), {grasp_control_mode:'coordinated', target_motion:{mode:'manual', manual_speed_cm_s:4, manual_direction:'robot_left'}});
  shown = await render(watching);
  shown.node('hardware-grasp-control-mode').value = 'fixed';
  await shown.click('hardware-grasp');
  assert.equal(JSON.parse(shown.requests.find(row => row.options?.method === 'POST').options.body).grasp_control_mode, 'fixed');
  assert.match(html, /id="hardware-motion-speed"[^>]*min="0"[^>]*max="20"[^>]*step="0.1"/);
  assert.match(html, /id="hardware-motion-direction-select"/);
  assert.match(html, /AGV_link.*不随转腰/);
  shown = await render({...watching, target_motion_settings:{mode:'manual', manual_speed_cm_s:4}});
  await shown.click('hardware-grasp');
  assert.equal(shown.requests.some(row => row.options?.method === 'POST'), false);
  assert.match(shown.text('hardware-motion-error'), /选择.*方向/);
  const motionContext = {...watching, target_motion_settings:{mode:'manual', manual_speed_cm_s:6, manual_direction:'robot_left'}};
  const biases = {available:true, shared_across_belt_speeds:true, camera_right_m:.02,
    robot_left_m:.048, robot_forward_m:-.02, upward_m:.02, fixed_tcp_z_m:.815, height_mode:'fixed_tcp_z'};
  const biasContext = {...motionContext, target_motion_settings:{mode:'manual', manual_speed_cm_s:1.32, manual_direction:'robot_right'},
    grasp_bias_display:biases};
  shown = await render(biasContext);
  const rows = () => shown.node('hardware-bias-rows').children;
  const cells = row => row.children.map(cell => cell.textContent);
  assert.equal(rows().length, 6, 'custom speed is included alongside 0/1/2/3/4');
  const appliedBiasRow = rows().find(row => row.attributes['data-applied'] === 'true');
  assert.deepEqual(cells(appliedBiasRow), ['1.32 · 已应用', '旧机身后 − 2', '旧机身左 + 4.8', '旧相机右 + 2', '81.5 · AGV', '基座右 −Y 1.32']);
  assert.match(shown.text('hardware-bias-height-note'), /旧版各项参考方向不同/);
  const biasRequestCount = shown.requests.length;
  shown.node('hardware-motion-speed').value = '1.4';
  shown.node('hardware-motion-speed').listeners.input();
  assert.equal(shown.requests.length, biasRequestCount, 'previewing offsets never applies motion settings');
  assert.equal(rows().length, 7);
  assert.match(cells(rows().find(row => row.attributes['data-preview'] === 'true'))[0], /1\.4.*输入预览/);
  assert.deepEqual(rows()[0].children.slice(1,5).map(c => c.textContent), appliedBiasRow.children.slice(1,5).map(c => c.textContent), 'belt speed must not scale fixed offsets');
  await shown.poll();
  assert.equal(shown.node('hardware-motion-speed').value, '1.4');
  shown.failPoll(new Error('bias context offline')); await shown.poll();
  assert.equal(rows().length, 0, 'lost connection withdraws current bias values');
  for (const missing of [undefined, {...biases, available:false}, {...biases, robot_left_m:null}, {...biases, fixed_tcp_z_m:NaN}]) {
    shown = await render({...biasContext, grasp_bias_display:missing});
    assert.equal(rows().length, 0);
    assert.match(shown.text('hardware-bias-status'), /不可用/);
  }
  shown = await render({...biasContext, grasp_bias_display:{...biases, height_mode:'network_candidate_z', fixed_tcp_z_m:null}});
  assert.match(cells(rows()[0])[4], /候选/);
  const fixedBias = {...biases, frame_id:'AGV_link', base_left_m:.018508936054766653, base_forward_m:-.04548715328069976};
  shown = await render({...biasContext, grasp_bias_display:fixedBias});
  assert.equal(shown.node('hardware-bias-left').value, '1.85');
  assert.equal(shown.node('hardware-bias-forward').value, '-4.55');
  assert.match(shown.text('hardware-bias-height-note'), /不再重复叠加/);
  assert.match(cells(rows()[0])[1], /近 −X 4.55/);
  assert.match(cells(rows()[0])[2], /左 \+Y 1.85/);
  shown.node('hardware-bias-left').value = '2.85'; shown.node('hardware-bias-left').listeners.input();
  await shown.click('hardware-bias-apply');
  const biasPost = shown.requests.find(r => r.url === '/api/hardware-grasp-bias');
  assert.deepEqual(JSON.parse(biasPost.options.body), {frame_id:'AGV_link',base_left_m:.0285,base_forward_m:fixedBias.base_forward_m}, 'editing left preserves exact unedited near/far migration');
  shown = await render(motionContext);
  assert.equal(shown.node('hardware-motion-speed').value, '6');
  assert.match(shown.text('hardware-motion-applied'), /6\.0 cm\/s/);
  shown.node('hardware-motion-speed').value = '8.5';
  shown.node('hardware-motion-speed').listeners.input();
  shown.node('hardware-motion-direction-select').value = 'robot_right';
  shown.node('hardware-motion-direction-select').listeners.change();
  await shown.poll();
  assert.equal(shown.node('hardware-motion-speed').value, '8.5', 'status polling must preserve an unsaved edit');
  assert.equal(shown.node('hardware-motion-direction-select').value, 'robot_right');
  assert.match(shown.text('hardware-motion-applied'), /未应用/);
  await shown.click('hardware-motion-apply');
  assert.deepEqual(JSON.parse(shown.requests.find(row => row.url === '/api/hardware-motion-settings').options.body), {mode:'manual', manual_speed_cm_s:8.5, manual_direction:'robot_right'});
  assert.equal(shown.requests.some(row => row.url === '/api/hardware-grasp'), false, 'applying speed must not start a grasp');
  shown.node('hardware-motion-speed').value = '0';
  shown.node('hardware-motion-speed').listeners.input();
  shown.node('hardware-motion-direction-select').value = '';
  shown.node('hardware-motion-direction-select').listeners.change();
  await shown.click('hardware-grasp');
  assert.deepEqual(JSON.parse(shown.requests.find(row => row.url === '/api/hardware-grasp').options.body).target_motion, {mode:'manual', manual_speed_cm_s:0, manual_direction:null});
  shown = await render({...waiting, target_motion_settings:{mode:'manual', manual_speed_cm_s:4}});
  for (const id of ['hardware-motion-mode', 'hardware-motion-speed', 'hardware-motion-direction-select', 'hardware-motion-apply']) assert.equal(shown.node(id).disabled, true, 'active workflow locks ' + id);
  shown = await render(watching);
  shown.node('hardware-motion-speed').value = '21';
  shown.node('hardware-motion-speed').listeners.input();
  await shown.click('hardware-grasp');
  assert.equal(shown.requests.some(row => row.options?.method === 'POST'), false, 'invalid speed must not send an action');
  assert.match(shown.text('hardware-motion-error'), /0.*20/);
  shown = await render({...watching, target_motion_settings:{mode:'vision', manual_speed_cm_s:4}});
  assert.equal(shown.node('hardware-motion-mode').value, 'vision');
  await shown.click('hardware-grasp');
  assert.equal(JSON.parse(shown.requests.find(row => row.url === '/api/hardware-grasp').options.body).target_motion.mode, 'vision');
  shown = await render({workflow: {...waiting.workflow, grasp_control_mode:'coordinated'},
    execution_contract: {execution_mode:'continuous_tracking', policy:{source:'continuous_executor',
      mesh_clearance_m:.002, occlusion_max_horizon_s:20, motion_fit_prediction_radius_m:.010,
      target_observation_max_age_s:.5}}});
  assert.equal(shown.node('hardware-grasp-control-mode').disabled, true);
  assert.match(shown.text('hardware-execution-contract'), /连续跟踪抓取.*腰臂协同/);
  assert.match(shown.text('hardware-protection-summary'), /10 mm.*0.5 s/);
  shown = await render({...watching, workflow:{...watching.workflow, stage:'rechecking_intercept',
    telemetry:{intercept:{predicted_center_m:[.4,.2,.1], arrival_board_s:102.4,
      manual_speed_cm_s:4, visual_speed_cm_s:3.8, ready:true}}},
    execution_contract:{execution_mode:'predictive_topdown', policy:{source:'predictive_topdown_executor'}}});
  assert.match(shown.text('hardware-execution-contract'), /预测式俯视抓取/);
  assert.match(shown.text('hardware-intercept-status'), /102\.40 s.*4\.0 cm\/s.*3\.8 cm\/s.*启动复核通过/);
  assert.equal(shown.node('hardware-motion-mode').disabled, true);
  shown = await render({workflow:{stage:'planning_grasp', telemetry:{intercept:{
    planned_center_m:[.4,.2,.8], arrival_board_s:102.4, manual_speed_cm_s:1.4,
    visual_speed_cm_s:1.8, effective_speed_cm_s:1.7021, speed_source:'stable_visual_once'}}}});
  assert.match(shown.text('hardware-intercept-status'), /手填基准 1\.4.*本轮采用 1\.70 cm\/s.*稳定视觉校正后固定/);
  assert.doesNotMatch(shown.text('hardware-intercept-status'), /本轮采用 1\.80/);
  shown = await render({workflow:{stage:'planning_grasp', telemetry:{intercept:{
    planned_center_m:[.4,.2,.8], arrival_board_s:102.4, manual_speed_cm_s:1.5,
    effective_speed_cm_s:1.453, speed_source:'visual_gap_recheck'}}}});
  assert.match(shown.text('hardware-intercept-status'), /本轮采用 1\.45 cm\/s.*规划期间位移校正后固定/);
  shown = await render({workflow:{stage:'planning_grasp', telemetry:{intercept:{
    planned_center_m:[.4,.2,.8], arrival_board_s:102.4, manual_speed_cm_s:1.4,
    effective_speed_cm_s:1.4, speed_source:'manual'}}}});
  assert.match(shown.text('hardware-intercept-status'), /本轮采用 1\.40 cm\/s.*手填值/);
  assert.match(html, /图示预测速度/);
  shown = await render({...watching, workflow:{...watching.workflow, busy:true, stage:'waiting_entry',
    telemetry:{entry_window:{entry_center_m:[.4,.08,.815], remaining_s:8, velocity_m_s:[0,-.01,0],
      waist_following:true, facing:{watch_joint_target_rad:.2, watch_yaw_velocity_rad_s:.03}}}}});
  assert.match(shown.text('hardware-workflow-stage'), /转腰跟随.*等待方块入区/);
  assert.match(shown.text('hardware-entry-status'), /0\.400, 0\.080, 0\.815.*8\.0 秒.*8\.0 cm.*11\.5°.*1\.7°\/s/);
  assert.equal(shown.node('hardware-entry-status').hidden, false);
  assert.equal(shown.node('hardware-motion-speed').disabled, true);
  shown = await render({...watching, workflow:{...watching.workflow, busy:true, stage:'waiting_entry',
    telemetry:{entry_window:{waist_following:false, remaining_s:null}}}});
  assert.match(shown.text('hardware-entry-status'), /保持腰角等待.*正在搜索.*待计算/);
  shown = await render({...watching, workflow:{...watching.workflow, busy:true, stage:'waiting_entry',
    telemetry:{entry_window:{waist_following:true, remaining_s:null,
      planning_elapsed_s:4.125,probes:3,pending_budget_count:1,planned_count:0,
      interior_anchor_search_active:true}}}});
  assert.match(shown.text('hardware-entry-status'), /累计计算 4\.1 秒.*检查 3 次.*预算中断 1 次.*优先检查窗口内部/);
  assert.doesNotMatch(shown.text('hardware-entry-status'), /不可达/);
  shown = await render({...watching});
  assert.equal(shown.node('hardware-entry-status').hidden, true);
  shown = await render({workflow:{...watching.workflow, stage:'prepared', grasp_control_mode:'coordinated',
    result:{status:'planning_failure_recovered', planning_failure_reason:'不可达'}}});
  shown.node('hardware-motion-direction-select').value = 'robot_left';
  shown.node('hardware-grasp-control-mode').value = 'fixed';
  await shown.click('hardware-grasp');
  assert.equal(JSON.parse(shown.requests.find(row => row.options?.method === 'POST').options.body).grasp_control_mode, 'fixed',
    'submitting a retry must preserve the newly selected mode, not restore the last attempt');
  shown = await render({...watching, execution_contract:{execution_mode:'legacy_planned'}});
  assert.equal(shown.node('hardware-grasp-control-mode').value, 'fixed');
  assert.equal(shown.node('hardware-grasp-coordinated').disabled, true);
  assert.match(shown.text('hardware-execution-contract'), /历史轨迹入口/);
  for (const [mode, text] of [['with_waist', /预动作＋转腰/], ['without_waist', /仅预动作.*保持当前腰角/]]) {
    shown = await render({workflow: {...watching.workflow, stage: 'prepared', preaction_mode: mode}});
    assert.equal(shown.node('hardware-preaction-mode').hidden, false);
    assert.match(shown.text('hardware-preaction-mode'), text);
    assert.equal(shown.node('hardware-grasp').disabled, false);
    assert.equal(shown.node('hardware-preaction').disabled, true);
    assert.equal(shown.node('hardware-preaction-no-waist').disabled, true);
  }
  shown = await render(ready);
  assert.equal(shown.node('hardware-preaction-mode').hidden, true);
  const completedPrep = {stage: 'preaction_completed', waist_target_rad: Math.PI/9,
    waist_measured_rad: 19.5*Math.PI/180, waist_motion_requested: false, waist_motion_completed: false};
  shown = await render({preaction_record: {...completedPrep, preaction_mode: 'without_waist'}});
  assert.match(shown.text('hardware-preaction-status'), /仅预动作 · 腰部保持起始角 20\.0°，结束时实测 19\.5°/);
  assert.doesNotMatch(shown.text('hardware-preaction-status'), /腰部目标|转腰完成/);
  for (const preaction_mode of ['with_waist', undefined]) {
    shown = await render({preaction_record: {...completedPrep, preaction_mode}});
    assert.match(shown.text('hardware-preaction-status'), /腰部目标 20\.0°，结束时实测 19\.5°/);
    assert.doesNotMatch(shown.text('hardware-preaction-status'), /仅预动作|保持起始角/);
  }
  shown = await render({...waiting, workflow: {...waiting.workflow, stage: 'countdown', countdown_remaining_s: 1.4}});
  assert.match(shown.text('hardware-countdown'), /1\.4.*s/);
  assert(shown.requests.every(row => row.options?.method !== 'POST'));
  shown = await render(ready, {actionError: '实测起点与规划不符'});
  await shown.click('hardware-preaction');
  assert.match(shown.text('hardware-workflow-error'), /实测起点与规划不符/);
  await shown.poll();
  assert.match(shown.text('hardware-workflow-error'), /实测起点与规划不符/);
  assert.equal(shown.requests.filter(row => row.options?.method === 'POST').length, 1);
  let resolvePost;
  const postWait = new Promise(resolve => {resolvePost = resolve;});
  shown = await render(ready, {beforePost: () => postWait});
  const pendingClick = shown.click('hardware-preaction');
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(shown.node('hardware-preaction').disabled, true);
  assert.equal(shown.node('hardware-preaction-no-waist').disabled, true);
  await shown.click('hardware-preaction');
  await shown.click('hardware-preaction-no-waist');
  assert.equal(shown.requests.filter(row => row.options?.method === 'POST').length, 1);
  resolvePost();
  await pendingClick;
  shown = await render({...ready, workflow: {...ready.workflow, stage: 'error', error: '执行器速度反馈过期'}});
  assert.match(shown.text('hardware-workflow-error'), /执行器速度反馈过期/);
  assert(shown.requests.every(row => row.options?.method !== 'POST'));
  shown = await render({...ready, workflow: {...ready.workflow, stage: 'error', error: null, stop_error: 'DISARM 未确认', can_prepare: false}});
  assert.match(shown.text('hardware-workflow-error'), /DISARM 未确认/);
  assert.equal(shown.node('hardware-preaction').disabled, true);
  assert.equal(shown.node('hardware-preaction-no-waist').disabled, true);
  shown = await render(waiting);
  await shown.click('hardware-stop');
  assert.deepEqual(shown.requests.filter(row => row.options?.method === 'POST').map(row => row.url), ['/api/hardware-stop']);
  assert.deepEqual(JSON.parse(shown.requests.find(row => row.options?.method === 'POST').options.body), {});
  let finishStop;
  const stopping = new Promise(resolve => {finishStop = resolve;});
  shown = await render(ready, {beforePost: () => stopping});
  const pendingStop = shown.click('hardware-stop');
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(shown.node('hardware-preaction').disabled, true);
  assert.equal(shown.node('hardware-preaction-no-waist').disabled, true);
  await shown.click('hardware-preaction-no-waist');
  assert.deepEqual(shown.requests.filter(row => row.options?.method === 'POST').map(row => row.url), ['/api/hardware-stop']);
  finishStop();
  await pendingStop;
  const columnReady = {available:true, busy:false, stage:'ready', zero_valid:true, current_boot_verified:true,
    height_m:.15, can_raise:true, can_zero:true, message:'当前启动的零位有效'};
  shown = await render({...ready, column:columnReady});
  assert.equal(shown.node('hardware-column-raise15').disabled, false);
  assert.equal(shown.node('hardware-column-zero').hidden, true);
  assert.match(shown.text('hardware-column-height'), /15\.0 cm/);
  await shown.click('hardware-column-raise15');
  assert.deepEqual(shown.requests.filter(row => row.options?.method === 'POST').map(row => row.url), ['/api/hardware-column-raise15']);
  shown = await render({...ready, column:{...columnReady, zero_valid:false, current_boot_verified:false, height_m:null}});
  assert.equal(shown.node('hardware-column-zero').hidden, false);
  await shown.click('hardware-column-zero');
  assert.deepEqual(JSON.parse(shown.requests.find(row => row.options?.method === 'POST').options.body), {confirmed_mechanical_bottom:true});
  shown = await render({...watching, column:columnReady});
  assert.equal(shown.node('hardware-column-raise15').disabled, true, 'held preaction must block column motion');
  shown = await render({...ready, column:columnReady});
  shown.failPoll(new Error('column context unavailable'));
  await shown.poll();
  assert.equal(shown.node('hardware-column-raise15').disabled, true, 'stale context must disable column controls');
  shown = await render({...ready, column:{...columnReady, busy:true, stage:'raising'}});
  assert.equal(shown.node('hardware-column-raise15').disabled, true);
  assert.equal(shown.node('hardware-preaction').disabled, true);
  assert.equal(shown.node('hardware-grasp').disabled, true);
  shown = await render({...watching, workflow:{...watching.workflow, stage:'returning', busy:true,
    telemetry:{recovery:{reason:'目标超出可达范围', status:'returning'}}}});
  assert.match(shown.text('hardware-workflow-stage'), /返回预动作/);
  assert.doesNotMatch(shown.text('hardware-workflow-stage'), /停止/);
  assert.match(shown.text('hardware-recovery-reason'), /目标超出可达范围/);
  assert.equal(shown.node('hardware-grasp').disabled, true);
  shown = await render({...watching, workflow:{...watching.workflow, stage:'prepared',
    result:{status:'planning_failure_recovered', planning_failure_reason:'目标超出可达范围', recovery:{returned_to_preaction:true}}}});
  assert.match(shown.text('hardware-workflow-stage'), /预动作.*重试/);
  assert.match(shown.text('hardware-recovery-reason'), /目标超出可达范围/);
  assert.equal(shown.node('hardware-grasp').disabled, false);
  shown = await render({...ready, connected:true, feedback_fresh:true, control_released:true, measured_stopped:true,
    column:{...columnReady, busy:true, stage:'stopping', stop_confirmed:null}});
  await shown.click('hardware-stop');
  await shown.poll();
  assert.match(shown.text('hardware-stop-result'), /等待立柱原控制器退出确认/);
  assert.doesNotMatch(shown.text('hardware-stop-result'), /已停稳/);
  shown = await render({...ready, connected:true, feedback_fresh:true, control_released:true, measured_stopped:true,
    column:{...columnReady, stop_confirmed:false}});
  await shown.click('hardware-stop');
  await shown.poll();
  assert.match(shown.text('hardware-stop-result'), /立柱停止未获确认/);
  const staticReady = {
    workflow:{stage:'prepared', busy:false, can_prepare:false, can_grasp:true, message:'保持预动作'},
    execution_contract:{execution_mode:'predictive_topdown',static_alignment_supported:true},
    target_motion_settings:{mode:'manual', manual_speed_cm_s:0, manual_direction:null}
  };
  assert.match(html, /id="hardware-static-alignment"/);
  assert.match(html, /id="hardware-static-confirmed"[^>]*type="checkbox"/);
  assert.doesNotMatch(html, /id="hardware-static-confirmed"[^>]*\schecked/);
  assert.match(html, /填写速度 0 不会停止传送带/);
  shown = await render(staticReady);
  assert.equal(shown.node('hardware-static-confirmed').checked, false);
  assert.equal(shown.node('hardware-static-confirmed').disabled, false);
  assert.equal(shown.node('hardware-static-alignment').disabled, true);
  await shown.click('hardware-static-alignment');
  assert.equal(shown.requests.some(row => row.options?.method === 'POST'), false);
  shown.node('hardware-static-confirmed').checked = true;
  shown.node('hardware-static-confirmed').listeners.change();
  assert.equal(shown.node('hardware-static-alignment').disabled, false);
  await shown.click('hardware-static-alignment');
  const staticPosts = shown.requests.filter(row => row.options?.method === 'POST');
  assert.deepEqual(staticPosts.map(row => row.url), ['/api/hardware-static-alignment']);
  assert.deepEqual(JSON.parse(staticPosts[0].options.body), {
    grasp_control_mode:'coordinated', target_motion:{mode:'manual', manual_speed_cm_s:0, manual_direction:null},
    operator_static_confirmed:true
  });
  assert.equal(shown.node('hardware-static-confirmed').checked, false);
  assert.equal(shown.node('hardware-static-alignment').disabled, true);
  await shown.click('hardware-static-alignment');
  assert.equal(shown.requests.filter(row => row.options?.method === 'POST').length, 1);
  for (const state of [
    {...staticReady, demo_mode:true},
    {...staticReady, execution_contract:{execution_mode:'predictive_topdown'}},
    {...staticReady, execution_contract:{execution_mode:'predictive_topdown',static_alignment_supported:false}},
    {...staticReady, execution_contract:{execution_mode:'predictive_topdown',static_alignment_supported:1}},
    {...staticReady, target_motion_settings:{mode:'manual', manual_speed_cm_s:1.5, manual_direction:'robot_right'}},
    {...staticReady, execution_contract:{execution_mode:'legacy_planned'}},
    {...staticReady, workflow:{...staticReady.workflow, busy:true}},
    {...staticReady, workflow:{...staticReady.workflow, stage:'idle',can_grasp:false}},
  ]) {
    shown = await render(state);
    shown.node('hardware-static-confirmed').checked = true;
    shown.node('hardware-static-confirmed').listeners.change();
    assert.equal(shown.node('hardware-static-confirmed').checked, false);
    assert.equal(shown.node('hardware-static-alignment').disabled, true);
    await shown.click('hardware-static-alignment');
    assert.equal(shown.requests.some(row => row.options?.method === 'POST'), false);
  }
  shown = await render(staticReady, {actionError:'静态目标已不可靠'});
  shown.node('hardware-static-confirmed').checked = true;
  shown.node('hardware-static-confirmed').listeners.change();
  await shown.click('hardware-static-alignment');
  assert.equal(shown.node('hardware-static-confirmed').checked, false, 'failed submissions also consume confirmation');
  assert.match(shown.text('hardware-workflow-error'), /静态目标已不可靠/);
  let releaseStatic;
  const staticPending = new Promise(resolve => {releaseStatic = resolve;});
  shown = await render(staticReady, {beforePost:() => staticPending});
  shown.node('hardware-static-confirmed').checked = true;
  shown.node('hardware-static-confirmed').listeners.change();
  const staticClick = shown.click('hardware-static-alignment');
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(shown.node('hardware-static-confirmed').checked, false);
  assert.equal(shown.node('hardware-grasp').disabled, true);
  assert.equal(shown.node('hardware-static-alignment').disabled, true);
  await shown.click('hardware-static-alignment');
  releaseStatic(); await staticClick;
  assert.equal(shown.requests.filter(row => row.options?.method === 'POST').length, 1);
  shown = await render({...staticReady, workflow:{...staticReady.workflow,
    stage:'static_alignment_held',can_prepare:true,can_grasp:false,
    message:'已保持上方 8 cm；未下降、闭手或抬升，需重新完成第一步'},
    column:{...columnReady,can_raise:true,can_zero:true}});
  assert.match(shown.text('hardware-workflow-stage'), /静态对准完成.*上方保持/);
  assert.equal(shown.node('hardware-preaction').disabled, false);
  assert.equal(shown.node('hardware-grasp').disabled, true);
  assert.equal(shown.node('hardware-static-alignment').disabled, true);
  assert.equal(shown.node('hardware-column-raise15').disabled, true);
  assert.equal(shown.node('hardware-scene-apply').disabled, true);
  await shown.click('hardware-stop');
  assert.deepEqual(shown.requests.filter(row => row.options?.method === 'POST').map(row => row.url), ['/api/hardware-stop']);
  const anchorPreview = {status:'available', applied_to_motion:false,
    physical_calibration_verified:false, preview_minus_active_xy_m:[.012,-.009]};
  shown = await render({...staticReady, workflow:{...staticReady.workflow,
    telemetry:{cube_anchor_preview:anchorPreview}}});
  assert.equal(shown.node('hardware-cube-anchor-preview').hidden, false);
  assert.match(shown.text('hardware-cube-anchor-preview'), /初始帧首选.*\+12\.0 mm.*-9\.0 mm/);
  assert.match(shown.text('hardware-cube-anchor-preview'), /未用于动作.*不是实物抓偏量/);
  assert.equal(shown.requests.filter(row => row.options?.method === 'POST').length, 0);
  shown = await render({...staticReady, workflow:{...staticReady.workflow,
    result:{cube_anchor_preview:{...anchorPreview,status:'unavailable'}}}});
  assert.match(shown.text('hardware-cube-anchor-preview'), /缺少完整的同帧/);
  assert.doesNotMatch(shown.text('hardware-cube-anchor-preview'), /\+12\.0/);
  shown = await render({...staticReady, workflow:{...staticReady.workflow,
    telemetry:{cube_anchor_preview:{...anchorPreview,preview_minus_active_xy_m:[null,.1]}}}});
  assert.match(shown.text('hardware-cube-anchor-preview'), /未生成替代抓点/);
  shown = await render({...staticReady, workflow:{...staticReady.workflow,
    stage:'preparing',telemetry:null,result:null}});
  assert.equal(shown.node('hardware-cube-anchor-preview').hidden, true);
  shown = await render({...staticReady, execution_contract:{...staticReady.execution_contract,
    localization_mode:'cube_center_fixed_offset'}, workflow:{...staticReady.workflow,
    telemetry:{localization_mode:'cube_center_fixed_offset',localization_offset_agv_xy_m:[.00934,.01770]}}});
  assert.match(shown.text('hardware-localization-status'), /方块定位实验.*9\.3 mm.*17\.7 mm.*尚待实抓核对/);
  assert.match(shown.text('hardware-localization-status'), /上轮记录偏移/);
  assert.equal(shown.node('hardware-bias-apply').disabled, true);
  assert.match(shown.text('hardware-bias-edit-status'), /当前不叠加/);
  shown = await render({...staticReady, execution_contract:{...staticReady.execution_contract,
    localization_mode:'cube_center_fixed_offset'}, workflow:{...staticReady.workflow,
    busy:true,operation:'grasp',stage:'planning_grasp',
    telemetry:{localization_mode:'cube_center_fixed_offset',localization_offset_agv_xy_m:[-.00566,.01770],
      object_color:'yellow',cube_phase_advance_m:.008}}});
  assert.match(shown.text('hardware-localization-status'), /本轮偏移 X -5\.7 mm \/ Y 17\.7 mm/);
  assert.match(shown.text('hardware-localization-status'), /黄块高位复核沿运动方向前移 8\.0 mm/);
  shown = await render({...staticReady, execution_contract:{...staticReady.execution_contract,
    localization_mode:'cube_center_fixed_offset'}, workflow:{...staticReady.workflow,
    busy:false, result:{green_high_phase:{advance_m:.006}}}});
  assert.match(shown.text('hardware-localization-status'), /绿块高位复核沿运动方向前移 6\.0 mm/);
  shown = await render({...staticReady, execution_contract:{...staticReady.execution_contract,
    localization_mode:'network_candidate'}, workflow:{...staticReady.workflow,telemetry:null,result:null}});
  assert.match(shown.text('hardware-localization-status'), /原网络抓点/);
  assert.doesNotMatch(shown.text('hardware-localization-status'), /17\.7/);
  shown = await render({...ready, demo_mode:true});
  assert.equal(shown.node('hardware-demo-banner').hidden, false);
  assert.equal(shown.node('hardware-camera-controls').hidden, true, 'offline demo must not offer real camera service controls');
  assert.match(shown.text('.hardware-boundary'), /演示数据/);
  assert.doesNotMatch(shown.text('.hardware-boundary'), /控制真实机器人/);
  shown = await render(ready, {pathname: '/simulation'});
  assert.deepEqual(shown.requests, []);
  console.log('Hardware display and two-step transport scenarios passed; fake HTTP only, no device access');
})().catch(error => {console.error(error); process.exit(1);});
