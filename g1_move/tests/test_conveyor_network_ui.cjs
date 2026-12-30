/* Isolated browser: every URL is intercepted; no network, model, simulator or hardware. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require('../.tools/browser/node_modules/playwright-core');
const staticDir = path.resolve(__dirname, '../src/g1_move/static');
const clone = value => JSON.parse(JSON.stringify(value));
const svg = '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="480"><rect width="640" height="480" fill="#233b36"/></svg>';
let state = {
  status: 'awaiting_approval', stage: 'awaiting_approval', stage_label: '等待批准第二步',
  time_s: 12.31, tracking_time_s: 0, cube_visible: true, playback: 'paused',
  config: {mode: 'coordinated', profile: 'geometric', motion_speed_scale: 5, waist_speed_scale: 2,
    grasp_backend: 'anygrasp', grasp_tcp_height_m: .08, shoulder_gap_m: .25, column_raise_m: .15,
    belt_height_offset_m: .085, belt_speed_m_s: .15, direction: 1, lane_offset_m: 0,
    observation_side: 'left', automatic_spawn: true, arrival_delay_s: 12, occlusion_prediction_max_s: 20},
  camera: {azimuth: 135, elevation: -14, distance: 2.65, lookat: [.1, 0, .63]},
  summary: {}, comparison: {status: 'idle'}, collision: {passed: true},
  preparation: {progress: 1, target_reached: true, duration_s: 8.69, speed_scale: 5},
  approval: {required: true, pending: true, approved: false},
  vision: {status: 'confirmed', detected: true, track_confirmed: true, observation_age_s: .1,
    position_m: [.3, .2, .8], velocity_m_s: [.05, 0, 0]},
  vision_render: {available: true}, environment: {spawned: true, clock_s: 12.31, entry_side: 'robot_left'},
  observation: {side: 'left', waist_target_rad: .5, ready: true},
  perception_gate: {motion_allowed: false, reason: 'camera_confirmed_awaiting_approval'},
  diagnostics: {events: [], telemetry: []},
};
const network = (status, values = {}) => ({enabled: true, backend: state.config.grasp_backend,
  status, message: '', capture_time_s: null, inference_s: null, candidate_count: null,
  selected_candidate_id: null, simulation_only: true, ...values});

(async () => {
  const browser = await chromium.launch({executablePath: '/usr/bin/google-chrome', headless: true,
    args: ['--no-sandbox', '--disable-dev-shm-usage', '--disable-gpu']});
  const page = await browser.newPage({viewport: {width: 1440, height: 1100}});
  page.setDefaultTimeout(4000);
  const posts = [], errors = [], cases = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.route('**/*', async route => {
    const request = route.request(), pathname = new URL(request.url()).pathname;
    const assets = {'/simulation': 'conveyor.html', '/conveyor.js': 'conveyor.js', '/conveyor.css': 'conveyor.css'};
    if (assets[pathname]) return route.fulfill({body: fs.readFileSync(path.join(staticDir, assets[pathname])),
      contentType: pathname.endsWith('.js') ? 'text/javascript' : pathname.endsWith('.css') ? 'text/css' : 'text/html'});
    if (['/frame.jpg', '/vision.jpg'].includes(pathname)) return route.fulfill({contentType: 'image/svg+xml', body: svg});
    if (pathname === '/api/bootstrap') return route.fulfill({json: {token: 'isolated-network-token', state: clone(state)}});
    if (pathname === '/api/state') return route.fulfill({json: clone(state)});
    if (request.method() === 'POST') posts.push({path: pathname, payload: request.postDataJSON()});
    if (pathname === '/api/command') {
      const payload = request.postDataJSON();
      if (payload.action === 'approve_tracking') Object.assign(state, {status: 'running', stage: 'tracking',
        playback: 'playing', approval: {required: true, pending: false, approved: true}});
      if (payload.action === 'configure') {
        state.config = {...state.config, ...payload.config};
        Object.assign(state, {status: 'ready', stage: 'natural', time_s: 0, playback: 'paused',
          approval: {required: true, pending: false, approved: false},
          network_grasp: network(state.config.grasp_backend === 'geometric' ? 'disabled' : 'pending',
            {enabled: state.config.grasp_backend !== 'geometric'})});
      }
      return route.fulfill({json: clone(state)});
    }
    return route.fulfill({status: 404, json: {error: 'Unexpected isolated request'}});
  });
  let tick = 13;
  const present = async patch => {
    Object.assign(state, patch, {time_s: ++tick});
    await page.waitForFunction(time => document.getElementById('time-label').textContent === `t = ${time.toFixed(2)} s`, tick);
  };
  const forbidden = async () => {
    assert.equal(await page.locator('#approve-tracking').isDisabled(), true);
    assert.equal(posts.length, 0);
  };
  try {
    await page.goto('http://conveyor-network.test/simulation');
    await page.waitForFunction(() => document.getElementById('connection').textContent === '本机连接');
    assert.equal(await page.locator('#grasp_backend').inputValue(), 'anygrasp');
    assert.deepEqual(await page.locator('#grasp_backend option').evaluateAll(options => options.map(option => option.value)),
      ['anygrasp', 'graspnet', 'geometric']);
    assert.equal(await page.locator('#network-grasp-status').textContent(), '等待后端状态');
    assert.equal(await page.locator('#network-grasp-inference').textContent(), '—');
    await forbidden();
    cases.push('configured network without telemetry does not invent readiness or permit approval');

    await present({network_grasp: network('pending', {message: '等待已确认的 RGB-D 帧'})});
    assert.equal(await page.locator('#network-grasp-status').textContent(), '等待推理');
    assert.equal(await page.locator('#network-grasp-candidates').textContent(), '— / —');
    assert((await page.locator('#reason-title').textContent()).includes('候选尚未就绪'));
    await forbidden();
    await page.evaluate(() => action('approve_tracking'));
    assert.equal(posts.length, 0);
    cases.push('pending inference blocks both the approval control and its action handler');

    await present({network_grasp: network('running', {capture_time_s: 12.2, message: '<img onerror="alert(1)">正在筛选'})});
    assert.equal(await page.locator('#network-grasp-status').textContent(), '正在推理与筛选');
    assert.equal(await page.locator('#network-grasp-capture').textContent(), '12.200 s');
    assert.equal(await page.locator('#network-grasp-message img').count(), 0);
    assert((await page.locator('#network-grasp-message').textContent()).includes('<img'));
    await forbidden();
    cases.push('running inference reports the input timestamp and safely renders diagnostic text');

    await present({stage: 'planning_grasp', status: 'awaiting_grasp',
      approval: {required: true, pending: false, approved: false}});
    assert.equal(await page.locator('#stage-title').textContent(), '生成并筛选网络抓取候选');
    assert.equal(await page.locator('#status-text').textContent(), '等待网络候选');
    assert((await page.locator('#reason-detail').textContent()).includes('仿真时间暂停'));
    assert.equal(await page.locator('#start').isDisabled(), true);
    assert.equal(await page.locator('#step').isDisabled(), true);
    assert.equal(await page.locator('#approve-tracking').isVisible(), false);
    await page.evaluate(() => action('step'));
    assert.equal(posts.length, 0);
    await present({stage: 'awaiting_approval', status: 'awaiting_approval',
      approval: {required: true, pending: true, approved: false}});
    cases.push('asynchronous planning freezes simulation controls without opening or submitting approval');

    await present({network_grasp: network('rejected', {candidate_count: 0, inference_s: .677,
      message: '候选未通过手部适配与碰撞筛选'})});
    assert.equal(await page.locator('#network-grasp-status').textContent(), '候选未通过');
    assert.equal(await page.locator('#network-grasp-candidates').textContent(), '0 / —');
    assert.equal(await page.locator('#network-grasp-inference').textContent(), '0.677 s');
    assert.equal(await page.locator('#grasp_backend').inputValue(), 'anygrasp');
    await forbidden();
    await present({network_grasp: network('error', {message: '模型运行异常'})});
    assert.equal(await page.locator('#network-grasp-status').textContent(), '推理失败');
    assert.equal(await page.locator('#network-grasp-candidates').textContent(), '— / —');
    assert.equal(await page.locator('#network-grasp-inference').textContent(), '—');
    await forbidden();
    cases.push('rejection and errors preserve the selected backend without automatic geometric fallback');

    await present({network_grasp: network('ready', {backend: 'graspnet', candidate_count: 65,
      selected_candidate_id: 0, inference_s: .677})});
    assert.equal(await page.locator('#network-grasp-status').textContent(), '等待后端状态');
    assert.equal(await page.locator('#network-grasp-candidates').textContent(), '— / —');
    await forbidden();
    await present({network_grasp: network('ready', {enabled: false})});
    assert.equal(await page.locator('#network-grasp-status').textContent(), '等待后端状态');
    await forbidden();
    cases.push('mismatched or disabled reports cannot claim another backend is ready');

    await present({network_grasp: network('ready', {candidate_count: 65, selected_candidate_id: 0,
      capture_time_s: 12.2, inference_s: .677}), vision: {...state.vision, track_confirmed: false}});
    assert.equal(await page.locator('#network-grasp-status').textContent(), '候选已就绪');
    assert.equal(await page.locator('#network-grasp-candidates').textContent(), '65 / 0');
    await forbidden();
    await present({vision: {...state.vision, track_confirmed: true}});
    assert.equal(await page.locator('#approve-tracking').isDisabled(), false);
    assert.equal(await page.locator('#start').isDisabled(), true);
    assert((await page.locator('#network-grasp-boundary').textContent()).includes('候选就绪不代表已抓稳'));
    assert.equal(posts.length, 0);
    await page.locator('#approve-tracking').click();
    await page.waitForFunction(() => document.getElementById('approve-tracking').hidden);
    assert.deepEqual(posts.map(post => post.payload.action), ['approve_tracking']);
    cases.push('ready candidates still need fresh visual confirmation and one explicit approval');

    await page.locator('#grasp_backend').selectOption('graspnet');
    assert.equal(await page.locator('#network-grasp-backend').textContent(), 'AnyGrasp');
    assert.equal(posts.length, 1);
    await page.locator('#config-form button[type="submit"]').click();
    await page.waitForFunction(() => document.getElementById('network-grasp-backend').textContent === 'GraspNet');
    assert.equal(posts.at(-1).payload.action, 'configure');
    assert.equal(posts.at(-1).payload.config.grasp_backend, 'graspnet');
    assert.equal(posts.at(-1).payload.config.belt_speed_m_s, .15);
    assert.equal(posts.at(-1).payload.config.motion_speed_scale, 5);
    assert.equal(posts.at(-1).payload.config.occlusion_prediction_max_s, 20);
    assert.equal(state.config.waist_speed_scale, 2);
    assert.equal(state.approval.approved, false);
    assert.equal(await page.locator('#network-grasp-status').textContent(), '等待推理');
    cases.push('backend selection applies only on configure while preserving other scene settings and revoking approval');

    await page.locator('#grasp_backend').selectOption('geometric');
    await page.locator('#config-form button[type="submit"]').click();
    await page.waitForFunction(() => document.getElementById('network-grasp-backend').textContent === '几何参考');
    assert.equal(await page.locator('#network-grasp-readings').isVisible(), false);
    assert.equal(await page.locator('#network-grasp-status').textContent(), '未启用网络');
    assert((await page.locator('#network-grasp-boundary').textContent()).includes('几何参考流程'));
    cases.push('explicit geometric mode is clearly distinguished from actual network inference');

    await page.setViewportSize({width: 390, height: 844});
    await page.locator('#network-grasp').scrollIntoViewIfNeeded();
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    assert.equal(await page.locator('#network-grasp').isVisible(), true);
    assert.deepEqual(errors, []);
    cases.push('mobile layout has no horizontal overflow and all states render without script errors');
    console.log(JSON.stringify({passed: cases.length, cases, unexpected_page_errors: errors}, null, 2));
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
