// Isolated browser acceptance. This script never contacts a robot transport.
// Its fake API is local to this process; all other browser origins are blocked.
const {chromium} = require('../.tools/browser/node_modules/playwright-core');
const assert = require('assert/strict');
const fs = require('fs');
const http = require('http');
const path = require('path');

const root = path.resolve(__dirname, '..');
const base = 'http://127.0.0.1:18768';
const token = 'isolated-ui-test-token-not-a-robot-token';
const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const clone = (value) => JSON.parse(JSON.stringify(value));
const armSuffixes = ['shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw'];
const labels = ['肩部前后', '肩部侧摆', '上臂旋转', '肘部', '手腕旋转', '手腕俯仰', '手腕偏转'];
const axes = [
  {name: 'torso_Joint', label: '腰部旋转', group: 'body'},
  {name: 'Yaw_Joint', label: '腰部俯仰', group: 'body'},
  ...['left', 'right'].flatMap((side) => armSuffixes.map((suffix, i) => ({name: `${side}_${suffix}_joint`, label: `${side === 'left' ? '左' : '右'}${labels[i]}`, group: side}))),
].map((axis) => ({...axis, unit: 'rad', min: -2, max: 2, velocity: axis.group === 'body' ? .025 : .05, home: .12}));
let state = {
  mode: 'hardware', hardware_enabled: true, status: 'locked', reason: '隔离模拟板端：未接管', epoch: 0,
  owner: null, lease: null, backend_state: 'DISARMED', holding: false, control_released: true,
  measured_stopped: true, feedback_fresh: true, hardware_ready: false, operation: null, lowstate_age: .012,
  positions: {lift: .15, ...Object.fromEntries(axes.map((axis) => [axis.name, .1]))},
  commanded_positions: Object.fromEntries(axes.map((axis) => [axis.name, .12])), axes,
  active_axis: null, lift_measured: false,
};
let armDelay = 220, armResponseDelay = 0, modeMismatch = false, sequence = 0, leaseNumber = 0;
let pendingArm = null, transitionNumber = 0;
const requests = [], blocked = [], errors = [], checks = [];
const fakeFrame = fs.readFileSync(path.join(root, 'runs/control_model_acceptance.png'));

function snapshot() {
  const result = clone(state);
  result.render = {available: true, age_s: .01, error: null, render_ms: 0, frames: 1};
  if (!result.feedback_fresh) {
    result.measured_stopped = false; result.holding = null; result.control_released = null;
  }
  if (modeMismatch) { result.mode = 'simulation'; result.hardware_enabled = false; }
  return result;
}
function lock(reason) {
  state.epoch += 1; state.owner = state.lease = null; state.status = 'locked'; state.active_axis = null;
  state.reason = reason; sequence = 0;
}
function command(payload) {
  if (payload.action === 'stop') {
    lock('点动输入已锁定，保持与释放状态单独报告');
    if (pendingArm) pendingArm.cancelled = true;
    return;
  }
  if (payload.action === 'enable') {
    assert.equal(payload.epoch, state.epoch);
    assert.equal(state.backend_state, 'ARMED'); assert.equal(state.hardware_ready, true);
    assert.equal(state.owner, null); assert.equal(state.operation, null);
    state.epoch += 1; state.owner = payload.client_id; state.lease = `mock-lease-${++leaseNumber}`;
    state.status = 'ready'; state.reason = '已启用真机点动（隔离模拟）'; sequence = 0;
    return;
  }
  assert.equal(payload.client_id, state.owner); assert.equal(payload.lease, state.lease);
  assert.equal(payload.epoch, state.epoch); assert(Number.isInteger(payload.seq) && payload.seq > sequence);
  sequence = payload.seq;
  if (payload.action === 'heartbeat') return;
  if (payload.action === 'halt') { state.status = 'ready'; state.active_axis = null; return; }
  if (payload.action === 'jog') {
    assert(state.axes.some((axis) => axis.name === payload.axis)); assert.notEqual(payload.axis, 'lift');
    state.status = 'jogging'; state.active_axis = payload.axis; state.measured_stopped = false;
    state.commanded_positions[payload.axis] += payload.direction * .002;
    state.positions[payload.axis] = state.commanded_positions[payload.axis] - .002;
    return;
  }
  if (payload.action === 'home') { state.status = 'homing'; return; }
  throw new Error('Unsupported fake command');
}
const server = http.createServer(async (req, res) => {
  const pathname = new URL(req.url, base).pathname;
  function reply(status, body, mime = 'application/json') {
    if (res.destroyed) return;
    const bytes = Buffer.isBuffer(body) ? body : Buffer.from(JSON.stringify(body));
    res.writeHead(status, {'Content-Type': mime, 'Cache-Control': 'no-store', 'Content-Length': bytes.length}); res.end(bytes);
  }
  try {
    if (req.method === 'GET') {
      if (pathname === '/api/bootstrap') return reply(200, {token, axes: state.axes, state: snapshot(), model: {mode: 'hardware', default_camera: {azimuth: 160, elevation: -14, distance: 2.65}}});
      if (pathname === '/api/state') return reply(200, snapshot());
      if (pathname === '/frame.jpg') return reply(200, fakeFrame, 'image/png');
      const files = {'/': 'control.html', '/control.html': 'control.html', '/control.css': 'control.css', '/control.js': 'control.js'};
      if (files[pathname]) return reply(200, fs.readFileSync(path.join(root, 'src/g1_move/static', files[pathname])), pathname.endsWith('.css') ? 'text/css' : pathname.endsWith('.js') ? 'text/javascript' : 'text/html');
      return reply(404, {error: 'Fake endpoint missing'});
    }
    assert.equal(req.method, 'POST'); assert.equal(req.headers.origin, base); assert.equal(req.headers['x-control-token'], token);
    let data = ''; for await (const chunk of req) data += chunk;
    const payload = JSON.parse(data);
    requests.push({path: pathname, payload: clone(payload)});
    if (pathname === '/api/command') command(payload);
    else if (pathname === '/api/arm') {
      assert.equal(payload.physical_ready, true); assert.equal(payload.epoch, state.epoch);
      assert.equal(state.backend_state, 'DISARMED');
      lock('正在接管（隔离模拟）'); state.operation = 'arm'; state.backend_state = 'ENABLING';
      const pending = {id: ++transitionNumber, cancelled: false}; pendingArm = pending;
      setTimeout(() => {
        if (pending.id !== transitionNumber) return;
        state.operation = null; state.holding = true; state.control_released = false;
        state.backend_state = pending.cancelled ? 'RECOVERY_REQUIRED' : 'ARMED';
        state.hardware_ready = !pending.cancelled;
        state.reason = pending.cancelled ? '接管期间已停止，需要明确释放控制' : '接管完成，尚未启用点动';
        state.axes = state.axes.map((axis) => ({...axis, home: state.commanded_positions[axis.name], min: state.commanded_positions[axis.name] - (axis.group === 'body' ? .05 : .1), max: state.commanded_positions[axis.name] + (axis.group === 'body' ? .05 : .1)}));
        pendingArm = null;
      }, armDelay);
      const response = snapshot(); if (armResponseDelay) await pause(armResponseDelay);
      return reply(200, response);
    } else if (pathname === '/api/disarm') {
      assert.equal(payload.epoch, state.epoch);
      ++transitionNumber; pendingArm = null;
      lock('正在释放（隔离模拟）'); state.operation = 'disarm'; state.backend_state = 'DISABLING'; state.hardware_ready = false;
      setTimeout(() => {
        state.operation = null; state.backend_state = 'DISARMED'; state.holding = false; state.control_released = true;
        state.reason = '板端已确认释放控制（隔离模拟）';
      }, 120);
    } else if (pathname === '/api/camera') return reply(200, payload);
    else throw new Error('Fake endpoint missing');
    reply(200, snapshot());
  } catch (error) { reply(400, {error: String(error.message), state: snapshot()}); }
});

(async () => {
  await new Promise((resolve, reject) => { server.once('error', reject); server.listen(18768, '127.0.0.1', resolve); });
  const browser = await chromium.launch({executablePath: '/usr/bin/google-chrome', headless: true, args: ['--no-sandbox', '--disable-gpu']});
  const page = await browser.newPage({viewport: {width: 1366, height: 900}});
  page.on('pageerror', (error) => errors.push(String(error)));
  await page.route('**/*', (route) => {
    if (new URL(route.request().url()).origin !== base) { blocked.push(route.request().url()); return route.abort(); }
    return route.continue();
  });
  const count = (url, action) => requests.filter((item) => item.path === url && (!action || item.payload.action === action)).length;
  const waitText = (id, text) => page.waitForFunction(({id, text}) => document.getElementById(id).textContent.includes(text), {id, text});
  const waitEnabled = (id) => page.waitForFunction((id) => !document.getElementById(id).disabled, id);
  let failure = null;
  try {
    await page.goto(base);
    await waitText('modeBadge', '真机控制'); await page.waitForFunction(() => document.getElementById('frame').naturalWidth > 0);
    assert.equal(await page.locator('#backendBadge').textContent(), 'DISARMED');
    assert.equal(count('/api/arm'), 0); assert.equal(count('/api/command', 'enable'), 0);
    assert.equal(await page.locator('#armButton').isDisabled(), true); assert.equal(await page.locator('#enableButton').isDisabled(), true);
    assert.equal(await page.locator('[data-axis="lift"]').count(), 0); assert.match(await page.locator('#fixedParts').textContent(), /升降未接入/);
    assert.equal(await page.locator('#axisCount').textContent(), '16 个控制轴');
    checks.push('hardware badge; 16 axes; lift unavailable; no automatic ARM or enable');

    await page.check('#physicalReady'); await waitEnabled('armButton');
    const firstArmReply = page.waitForResponse((response) => response.url() === base + '/api/arm');
    await page.click('#armButton'); await firstArmReply;
    assert.equal(count('/api/arm'), 1); assert.deepEqual(requests.find((item) => item.path === '/api/arm').payload, {epoch: 0, physical_ready: true});
    assert.equal(await page.locator('#jogPlus').isDisabled(), true);
    await waitText('backendBadge', 'ARMED'); await waitEnabled('enableButton');
    assert.equal(count('/api/command', 'enable'), 0); assert.equal(await page.locator('#jogPlus').isDisabled(), true);
    assert.match(await page.locator('#homeTitle').textContent(), /本次接管姿态/);
    await waitText('rangeMin', (state.axes[0].min * 180 / Math.PI).toFixed(1));
    checks.push('physical confirmation and explicit ARM; async completion never grants jog; ARM axes refresh');

    assert.match(await page.locator('#positionSource').textContent(), /实测/);
    assert.notEqual(await page.locator('#selectedValue').textContent(), await page.locator('#commandedValue').textContent());
    assert.match(await page.locator('#holdingState').textContent(), /正在保持/);
    assert.match(await page.locator('#releaseState').textContent(), /尚未释放/);
    assert.match(await page.locator('#measuredStopped').textContent(), /实测已稳定停止/);
    state.feedback_fresh = false;
    await waitText('connectionBadge', '反馈失效'); await waitText('measuredStopped', '未知');
    assert.equal(await page.locator('#enableButton').isDisabled(), true); await waitText('holdingState', '未知'); await waitText('releaseState', '未知');
    state.feedback_fresh = true; await waitEnabled('enableButton');
    checks.push('measured and commanded separate; holding/released/stopped independent; stale feedback remains unknown');

    await page.click('#enableButton'); await waitEnabled('jogPlus');
    const box = await page.locator('#jogPlus').boundingBox();
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2); await page.mouse.down(); await pause(180); await page.mouse.up();
    await pause(100); assert(count('/api/command', 'jog') > 0); assert(count('/api/command', 'halt') > 0);
    await page.click('#stopButton'); await page.waitForFunction(() => document.getElementById('jogPlus').disabled);
    assert.equal(state.lease, null); assert.equal(state.holding, true); assert.equal(state.control_released, false); assert.equal(count('/api/disarm'), 0);
    await waitText('holdingState', '正在保持'); await waitText('releaseState', '尚未释放'); await waitText('measuredStopped', '尚未确认静止');
    checks.push('explicit enable required; hold/release works; stop preserves holding and is not DISARM or measured stop');

    await page.click('#disarmButton'); await waitText('backendBadge', 'DISARMED'); await waitText('releaseState', '已释放控制');
    assert.equal(count('/api/disarm'), 1); assert.equal(state.holding, false); assert.equal(await page.locator('#disarmButton').isDisabled(), true);
    checks.push('explicit DISARM and asynchronous release confirmation');

    armDelay = 600;
    await page.check('#physicalReady'); await waitEnabled('armButton'); await page.click('#armButton'); await pause(50); await page.click('#stopButton');
    await waitText('backendBadge', 'RECOVERY_REQUIRED');
    assert.equal(state.owner, null); assert.equal(await page.locator('#jogPlus').isDisabled(), true); assert.equal(await page.locator('#enableButton').isDisabled(), true);
    assert.equal(count('/api/command', 'enable'), 1); assert.equal(state.control_released, false);
    await page.click('#disarmButton'); await waitText('backendBadge', 'DISARMED');
    checks.push('stop during asynchronous ARM never grants lease; recovery retains release control');

    armResponseDelay = 220; armDelay = 500;
    await page.check('#physicalReady'); await waitEnabled('armButton'); await page.click('#armButton'); await pause(40); await page.click('#disarmButton');
    await waitText('backendBadge', 'DISARMED'); await pause(550);
    assert.equal(state.owner, null); assert.equal(await page.locator('#jogPlus').isDisabled(), true); assert.equal(state.control_released, true);
    assert.equal(await page.locator('#enableButton').isDisabled(), true); assert.equal(count('/api/command', 'enable'), 1);
    checks.push('late ARM response cannot undo newer DISARM or authorize movement');

    modeMismatch = true; await waitText('connectionBadge', '连接中断');
    assert.equal(await page.locator('#modeBadge').textContent(), '真机控制'); assert.equal(await page.locator('#enableButton').isDisabled(), true);
    modeMismatch = false; await waitText('connectionBadge', '机器人反馈新鲜');
    assert.doesNotMatch(await page.locator('#statusDetail').textContent(), /暂不可用/);
    checks.push('hardware page rejects simulation-mode responses without silent mode change');

    await page.setViewportSize({width: 1366, height: 720});
    const stopBox = await page.locator('#stopButton').boundingBox(); assert(stopBox.y >= 0 && stopBox.y + stopBox.height <= 720);
    await page.setViewportSize({width: 1366, height: 980});
    await page.screenshot({path: path.join(root, 'runs/hardware_ui_mock.png'), fullPage: true});
    checks.push('stop remains visible at 1366x720; isolated UI screenshot saved');
    assert.deepEqual(errors, []); assert.deepEqual(blocked, []);
  } catch (error) {
    failure = String(error.stack || error);
    await page.screenshot({path: path.join(root, 'runs/hardware_ui_failure.png'), fullPage: true});
  } finally {
    const report = {at: new Date().toISOString(), passed: !failure, mode: 'isolated hardware API mock', fake_origin: base, real_hardware_requests: 0, robot_motion_commands: 0, checks, errors, blocked_external_requests: blocked, failure, mock_requests: requests.map(({path, payload}) => ({path, action: payload.action || path.split('/').pop()})), screenshot: failure ? 'hardware_ui_failure.png' : 'hardware_ui_mock.png'};
    fs.writeFileSync(path.join(root, 'runs/hardware_ui_acceptance.json'), JSON.stringify(report, null, 2));
    console.log(JSON.stringify({...report, mock_requests: report.mock_requests.length}, null, 2));
    await browser.close(); await new Promise((resolve) => server.close(resolve));
    if (failure) process.exitCode = 1;
  }
})().catch((error) => {console.error(error); server.close(); process.exitCode = 1;});
