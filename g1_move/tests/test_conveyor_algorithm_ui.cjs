/* Isolated point-cloud UI: all requests mocked; no simulator, model or camera. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require('../.tools/browser/node_modules/playwright-core');
const staticDir = path.resolve(__dirname, '../src/g1_move/static');
const clone = value => JSON.parse(JSON.stringify(value));
const svg = '<svg xmlns="http://www.w3.org/2000/svg" width="320" height="240"><rect width="320" height="240" fill="#233b36"/></svg>';
let state = {
  status: 'awaiting_approval', stage: 'awaiting_approval', time_s: 12.2, tracking_time_s: 0,
  playback: 'paused', cube_visible: true, cube_position_m: [90, 90, 90],
  config: {mode: 'coordinated', profile: 'geometric', motion_speed_scale: 5,
    grasp_backend: 'anygrasp', grasp_tcp_height_m: .08, shoulder_gap_m: .25, column_raise_m: .15,
    belt_height_offset_m: .085, belt_speed_m_s: .15, direction: 1, lane_offset_m: 0,
    observation_side: 'left', automatic_spawn: true, arrival_delay_s: 12, occlusion_prediction_max_s: 20,
    spawn_mode: 'random_left', sensor_profile: 'stereo_mild'},
  camera: {azimuth: 135, elevation: -14, distance: 2.65, lookat: [.1, 0, .63]},
  summary: {}, comparison: {status: 'idle'}, collision: {passed: true},
  preparation: {progress: 1, target_reached: true, duration_s: 8.69, speed_scale: 5},
  approval: {required: true, pending: true, approved: false},
  vision: {status: 'confirmed', detected: true, track_confirmed: true, observation_age_s: .1,
    position_m: [.3, .2, .8], velocity_m_s: [0, -.15, 0], max_age_s: .3},
  vision_render: {available: true}, algorithm_render: {available: true, cache_generation: 0},
  environment: {spawned: true, clock_s: 12.2, entry_side: 'robot_left'},
  observation: {side: 'left', waist_target_rad: .5, ready: true},
  perception_gate: {motion_allowed: false, reason: 'camera_confirmed_awaiting_approval'},
  network_grasp: {enabled: true, backend: 'anygrasp', status: 'ready', capture_time_s: 11.9,
    inference_s: .677, candidate_count: 65, selected_candidate_id: 0, simulation_only: true},
  diagnostics: {events: [{id: 1, source: 'isolated_test', level: 'info', code: 'mock_view_ready',
    time_s: 12.2, tracking_time_s: 0, message: '隔离界面测试：目标观测与预测分开展示，第二步仍等待用户批准。',
    details: {capture_time_s: 12.1, simulation_only: true}}], telemetry: []},
};
// Deliberately partial observed plane, with a missing patch. No complete cube.
const target = Array.from({length: 240}, (_, i) => [.28 + (i % 20) * .002, .18 + Math.floor(i / 20) * .003, .82])
  .filter((_, i) => i % 11 > 2);
const context = Array.from({length: 40}, (_, i) => [.22 + (i % 10) * .016, .14 + Math.floor(i / 10) * .034, .78]);
let packet = {available: true, capture_time_s: 12.1, frame_id: 'mock-17', frame: 'world', cache_generation: 0,
  points_world_m: [...target, ...context], colors_rgb: [...target.map(() => [235, 137, 42]), ...context.map(() => [40, 130, 75])],
  target_mask: [...target.map(() => true), ...context.map(() => false)],
  observation: {position_m: [.3, .2, .8], capture_time_s: 12.1, track_confirmed: true, source: 'measured'},
  estimate: {position_m: [.3, .2, .8], source: 'visual', age_s: .1},
  counts: {valid_depth_pixels: 12340, rendered_pixels: 76800, target_points: 366, display_points: target.length + context.length},
  sensor: {profile: 'stereo_mild', calibrated: false}, limitations: [
    'Display samples the delivered sensor RGB-D; it is not a network-specific job input.',
    'Orange largest-component points are color candidates; localization is reported separately.',
    'Only visible pixels with valid depth are projected; no hole filling or hidden-surface completion.',
    'Rendered RGB-D and optional sensor degradation have not established real-camera accuracy.',
  ]};

(async () => {
  const browser = await chromium.launch({executablePath: '/usr/bin/google-chrome', headless: true,
    args: ['--no-sandbox', '--disable-dev-shm-usage', '--disable-gpu']});
  const page = await browser.newPage({viewport: {width: 1440, height: 1100}});
  page.setDefaultTimeout(5000);
  const posts = [], errors = [], cases = [];
  let cloudFailure = false, stateFailure = false, holdCloud = null, held = false;
  page.on('pageerror', error => errors.push(error.message));
  await page.route('**/*', async route => {
    const request = route.request(), pathname = new URL(request.url()).pathname;
    const assets = {'/simulation': 'conveyor.html', '/conveyor.js': 'conveyor.js', '/conveyor.css': 'conveyor.css'};
    if (assets[pathname]) return route.fulfill({body: fs.readFileSync(path.join(staticDir, assets[pathname])),
      contentType: pathname.endsWith('.js') ? 'text/javascript' : pathname.endsWith('.css') ? 'text/css' : 'text/html'});
    if (['/frame.jpg', '/vision.jpg'].includes(pathname)) return route.fulfill({contentType: 'image/svg+xml', body: svg});
    if (pathname === '/api/bootstrap') return route.fulfill({json: {token: 'isolated-cloud-token', state: clone(state)}});
    if (pathname === '/api/state') return route.fulfill(stateFailure ? {status: 503, json: {error: 'isolated disconnect'}} : {json: clone(state)});
    if (pathname === '/api/vision/algorithm') {
      const captured = clone(packet);
      if (holdCloud) {held = true; await holdCloud;}
      return route.fulfill(cloudFailure ? {status: 503, json: {error: 'isolated depth error'}} : {json: captured});
    }
    if (request.method() === 'POST') posts.push({path: pathname, payload: request.postDataJSON()});
    if (pathname === '/api/command') {
      const payload = request.postDataJSON();
      if (payload.action === 'configure') {
        state.config = {...state.config, ...payload.config};
        state.approval = {required: true, pending: false, approved: false};
        state.algorithm_render = {available: false, cache_generation: state.algorithm_render.cache_generation + 1};
        Object.assign(packet, {available: false, cache_generation: state.algorithm_render.cache_generation, points_world_m: [], observation: null, estimate: null});
      }
      return route.fulfill({json: clone(state)});
    }
    return route.fulfill({status: 404, json: {error: 'Unexpected isolated request'}});
  });
  const textContains = async (id, text) => page.waitForFunction(({id, text}) => document.getElementById(id).textContent.includes(text), {id, text});
  try {
    const firstTargetCapture = clone(packet);
    packet = {...packet, frame_id: 'mock-no-target', points_world_m: context, colors_rgb: context.map(() => [40, 130, 75]),
      target_mask: context.map(() => false), observation: null, estimate: null};
    await page.goto('http://conveyor-algorithm.test/simulation');
    await textContains('algorithm-status', 'mock-no-target');
    assert.equal(await page.locator('#algorithm-context').isChecked(), false);
    assert.equal(await page.evaluate(() => algorithmPoints().length), 0);
    assert.equal(await page.evaluate(() => cloudView.needsFit), true);
    packet = firstTargetCapture;
    await textContains('algorithm-status', 'mock-17');
    assert.equal(await page.evaluate(() => cloudView.needsFit), false);
    assert((await page.evaluate(() => cloudView.radius)) < .05);
    assert.equal(await page.locator('#algorithm-panel').isVisible(), true);
    assert.equal(await page.locator('#rgb-panel').isVisible(), false);
    assert.equal(await page.locator('#view-algorithm').getAttribute('aria-pressed'), 'true');
    assert.equal(await page.locator('#spawn_mode').inputValue(), 'random_left');
    assert.equal(await page.locator('#spawn_mode option[value="random_left"]').textContent(), '最左端投放 · 横向 y 随机');
    const spawnNote = await page.locator('#spawn-mode-note').textContent();
    assert(spawnNote.includes('方块中心距左端 3 cm'));
    assert(spawnNote.includes('半块 2.5 cm + 边缘余量 5 mm'));
    assert(spawnNote.includes('带面局部横向 y 在通道中心 ±4 cm 内随机'));
    assert(spawnNote.includes('不是世界坐标 y'));
    assert(!spawnNote.includes('10–35'));
    assert.equal(await page.locator('#sensor_profile').inputValue(), 'stereo_mild');
    assert.equal(await page.locator('input[name*="seed"]').count(), 0);
    assert.deepEqual(await page.evaluate(() => algorithmPoints().map(point => point.position)), target);
    assert((await page.locator('#algorithm-centers').textContent()).includes('轨迹已确认'));
    assert((await page.locator('#algorithm-status').textContent()).includes('12.100 s'));
    assert((await page.locator('#network-grasp-capture').textContent()).includes('11.900 s'));
    assert((await page.locator('.vision-card').textContent()).includes('不是某次网络任务的冻结输入'));
    const cardText = await page.locator('.vision-card').textContent();
    assert(cardText.includes('只显示有效可见点，不补齐缺面'));
    assert(cardText.includes('橙色点是颜色候选'));
    assert(cardText.includes('未做实机标定'));
    assert(!packet.limitations.some(text => cardText.includes(text)));
    cases.push('default target-only view waits through empty frames, fits the first target and explains observation limits in Chinese');

    await page.locator('#algorithm-context').check();
    assert.deepEqual(await page.evaluate(() => algorithmPoints().map(point => point.position)), packet.points_world_m);
    await page.locator('#algorithm-context').uncheck();
    assert.equal(await page.evaluate(() => algorithmPoints().length), target.length);
    const viewBefore = await page.evaluate(() => ({...cloudView, center: [...cloudView.center]}));
    await page.locator('#algorithm-cloud').scrollIntoViewIfNeeded();
    const bounds = await page.locator('#algorithm-cloud').boundingBox();
    await page.mouse.move(bounds.x + bounds.width / 2, bounds.y + bounds.height / 2);
    await page.mouse.down(); await page.mouse.move(bounds.x + bounds.width / 2 + 40, bounds.y + bounds.height / 2 + 20); await page.mouse.up();
    await page.mouse.wheel(0, -150);
    const viewAfter = await page.evaluate(() => ({...cloudView}));
    assert.notEqual(viewAfter.yaw, viewBefore.yaw);
    assert.notEqual(viewAfter.pitch, viewBefore.pitch);
    assert(viewAfter.zoom > viewBefore.zoom);
    assert.equal(posts.length, 0);
    const beforeMoving = clone(packet);
    packet = {...packet, frame_id: 'mock-moving-target', points_world_m: packet.points_world_m.map((position, i) =>
      packet.target_mask[i] ? [position[0], position[1] - .12, position[2]] : position)};
    await textContains('algorithm-status', 'mock-moving-target');
    const following = await page.evaluate(() => ({...cloudView}));
    assert(Math.abs(following.center[1] - viewAfter.center[1] + .12) < 1e-9);
    assert.equal(following.yaw, viewAfter.yaw);
    assert.equal(following.pitch, viewAfter.pitch);
    assert.equal(following.zoom, viewAfter.zoom);
    assert(following.radius >= viewAfter.radius);
    await page.evaluate(() => {cloudView.center[0] += .01; drawAlgorithmView();});
    const sameFrame = await page.evaluate(() => ({...cloudView}));
    assert(Math.abs(sameFrame.center[0] - following.center[0] - .01) < 1e-9);
    packet = {...beforeMoving, frame_id: 'mock-target-return'};
    await textContains('algorithm-status', 'mock-target-return');
    await page.locator('#algorithm-cloud').press('Home');
    assert.equal(await page.evaluate(() => cloudView.zoom), 1);
    await page.locator('#view-rgb').click();
    assert.equal(await page.locator('#algorithm-panel').isVisible(), false);
    assert.equal(await page.locator('#rgb-panel').isVisible(), true);
    await page.waitForFunction(() => document.getElementById('vision-frame').complete && document.getElementById('vision-frame').naturalWidth > 0);
    assert((await page.locator('#rgb-panel').textContent()).includes('不保证是同一采样帧'));
    await page.locator('#view-algorithm').click();
    assert.equal(posts.length, 0);
    cases.push('new observed target frames keep the target centered without changing rotation or zoom; same-frame polls, filtering and RGB remain local');

    packet = {...packet, frame_id: 'mock-prediction', observation: null,
      estimate: {position_m: [.3, .19, .8], source: 'prediction', age_s: .1}};
    await textContains('algorithm-status', 'mock-prediction');
    assert((await page.locator('#algorithm-centers').textContent()).includes('测量中心：未检测'));
    assert((await page.locator('#algorithm-centers').textContent()).includes('预测（非实测）'));
    assert.deepEqual(await page.evaluate(() => algorithmPoints().map(point => point.position)), target);
    packet = {...packet, frame_id: 'mock-old-center', observation: {position_m: [90, 90, 90],
      capture_time_s: 11.9, source: 'measured', track_confirmed: true}};
    await textContains('algorithm-status', 'mock-old-center');
    assert((await page.locator('#algorithm-centers').textContent()).includes('旧中心不叠加'));
    cases.push('prediction stays distinct from measurement and never moves or completes the observed cloud');

    state.time_s = 12.6;
    await textContains('algorithm-status', '过期观测');
    assert.equal(await page.locator('#algorithm-panel').evaluate(node => node.classList.contains('stale')), true);
    stateFailure = true;
    await textContains('algorithm-status', '连接中断');
    stateFailure = false;
    state.time_s = 12.2;
    await textContains('algorithm-status', '当前 RGB-D 观测');
    cloudFailure = true;
    await textContains('algorithm-status', 'isolated depth error');
    assert.equal(await page.evaluate(() => algorithmPoints().length), 0);
    assert.equal(await page.locator('#algorithm-empty').isVisible(), true);
    cloudFailure = false;
    await textContains('algorithm-status', 'mock-old-center');
    cases.push('stale captures and disconnected or failed reads cannot masquerade as fresh measurements');

    state.algorithm_render.available = false;
    packet = {...packet, available: false, frame_id: 'mock-empty', points_world_m: [], colors_rgb: [], target_mask: [],
      observation: null, estimate: null, counts: {valid_depth_pixels: 0, rendered_pixels: 76800, target_points: 0, display_points: 0}};
    await textContains('algorithm-status', 'mock-empty');
    assert.equal(await page.locator('#algorithm-empty').isVisible(), true);
    assert((await page.locator('#algorithm-status').textContent()).includes('无有效点'));
    assert.equal(await page.evaluate(() => algorithmPoints().length), 0);
    assert((await page.locator('#algorithm-centers').textContent()).includes('未检测'));
    assert.equal(state.cube_position_m[0], 90);
    cases.push('empty sensor cloud remains empty even when the environment provides an exact object position');

    packet = {...packet, frame_id: 'mock-empty-prediction',
      estimate: {position_m: [.3, .19, .8], source: 'prediction', age_s: .1}};
    await textContains('algorithm-status', 'mock-empty-prediction');
    await textContains('algorithm-centers', '预测（非实测）');
    assert.equal(await page.evaluate(() => algorithmPoints().length), 0);
    assert.equal(await page.locator('#algorithm-empty').isVisible(), true);
    assert((await page.locator('#algorithm-centers').textContent()).includes('测量中心：未检测'));
    stateFailure = true;
    await textContains('algorithm-status', '连接中断');
    assert((await page.locator('#algorithm-centers').textContent()).includes('当前估计：无'));
    stateFailure = false;
    await textContains('algorithm-centers', '预测（非实测）');
    cloudFailure = true;
    await textContains('algorithm-status', 'isolated depth error');
    assert((await page.locator('#algorithm-centers').textContent()).includes('当前估计：无'));
    cloudFailure = false;
    await textContains('algorithm-centers', '预测（非实测）');
    cases.push('zero-depth captures show valid prediction text without points or measured centers, and hide estimates on disconnection or read failure');

    state.algorithm_render.available = true;
    packet = {...packet, available: true, frame_id: 'old-in-flight', points_world_m: target, target_mask: target.map(() => true)};
    let release;
    holdCloud = new Promise(resolve => {release = resolve;});
    const deadline = Date.now() + 5000;
    while (!held && Date.now() < deadline) await new Promise(done => setTimeout(done, 10));
    assert(held, 'Expected one held cloud request');
    state.algorithm_render = {available: false, cache_generation: 1};
    await page.waitForFunction(() => algorithmGeneration === 1);
    packet = {...packet, available: false, capture_time_s: null, frame_id: null, cache_generation: 1, points_world_m: []};
    holdCloud = null; release();
    await textContains('algorithm-status', '等待当前 RGB-D 观测');
    assert.equal(await page.evaluate(() => algorithmPoints().length), 0);
    assert(!(await page.locator('#algorithm-status').textContent()).includes('old-in-flight'));
    assert((await page.locator('#algorithm-centers').textContent()).includes('当前估计：无'));
    cases.push('an in-flight response from the old episode cannot repopulate the cloud after reset');

    await page.locator('#sensor_profile').selectOption('reflection_stress');
    await page.locator('#spawn_mode').selectOption('fixed_legacy');
    assert.equal(await page.locator('#lane_offset_m').getAttribute('max'), '0.075');
    assert.equal(posts.length, 0);
    await page.locator('#spawn_mode').selectOption('random_left');
    assert.equal(await page.locator('#lane_offset_m').getAttribute('max'), '0.03');
    await page.locator('#config-form button[type="submit"]').click();
    await page.waitForFunction(() => document.getElementById('algorithm-sensor').textContent.includes('反光压力'));
    assert.equal(posts.length, 1);
    const payload = posts[0].payload;
    assert.equal(payload.action, 'configure');
    assert.equal(payload.config.spawn_mode, 'random_left');
    assert.equal(payload.config.sensor_profile, 'reflection_stress');
    assert.equal(payload.config.arrival_delay_s, 12);
    assert.equal(payload.config.belt_speed_m_s, .15);
    assert.equal(payload.config.motion_speed_scale, 5);
    assert(!Object.keys(payload.config).some(key => key.includes('seed')));
    assert.equal(state.approval.approved, false);
    assert((await page.locator('#sensor-profile-note').textContent()).includes('1–2 s'));
    cases.push('new scene settings only apply through reset, keep existing controls and do not expose seeds');

    state.algorithm_render.available = true;
    packet = {...packet, available: true, capture_time_s: 12.1, frame_id: 'preview-partial',
      points_world_m: [...target, ...context], colors_rgb: [...target.map(() => [235, 137, 42]), ...context.map(() => [40, 130, 75])],
      target_mask: [...target.map(() => true), ...context.map(() => false)],
      observation: {position_m: [.3, .2, .8], capture_time_s: 12.1, source: 'measured', track_confirmed: false},
      estimate: {position_m: [.3, .19, .8], source: 'prediction', age_s: .1},
      sensor: {profile: 'reflection_stress', calibrated: false},
      counts: {valid_depth_pixels: 12340, rendered_pixels: 76800, target_points: 366, display_points: target.length + context.length}};
    await textContains('algorithm-status', 'preview-partial');
    await page.locator('#algorithm-fit').click();
    await page.locator('.vision-card').screenshot({path: '/tmp/conveyor-algorithm-ui.png'});
    await page.setViewportSize({width: 390, height: 844});
    await page.locator('#algorithm-panel').scrollIntoViewIfNeeded();
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    const fontSizes = await page.evaluate(() => Object.fromEntries([
      '#algorithm-counts', '#algorithm-status', '#spawn-mode-note', '.field label',
      '#spawn_mode', '#belt_speed_cm_s', '.diagnostic-event p', '.diagnostic-event summary'
    ].map(selector => [selector, parseFloat(getComputedStyle(document.querySelector(selector)).fontSize)])));
    for (const selector of ['#algorithm-counts', '#algorithm-status', '#spawn-mode-note', '.field label']) assert(fontSizes[selector] >= 13);
    for (const selector of ['#spawn_mode', '#belt_speed_cm_s', '.diagnostic-event p']) assert(fontSizes[selector] >= 14);
    assert(fontSizes['.diagnostic-event summary'] >= 12);
    await page.locator('.vision-card').screenshot({path: '/tmp/conveyor-algorithm-ui-mobile.png'});
    await page.locator('.settings-card').screenshot({path: '/tmp/conveyor-readable-settings-mobile.png'});
    await page.locator('#spawn_mode').locator('..').screenshot({path: '/tmp/conveyor-left-entry-mobile.png'});
    await page.locator('.diagnostic-events').screenshot({path: '/tmp/conveyor-readable-log-mobile.png'});
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    assert.deepEqual(errors, []);
    cases.push('larger sensor, parameter and log text remains readable at 390px without horizontal overflow or script errors');
    console.log(JSON.stringify({passed: cases.length, cases, fontSizes, screenshots: ['/tmp/conveyor-algorithm-ui.png', '/tmp/conveyor-algorithm-ui-mobile.png', '/tmp/conveyor-readable-settings-mobile.png', '/tmp/conveyor-left-entry-mobile.png', '/tmp/conveyor-readable-log-mobile.png']}, null, 2));
  } finally {await browser.close();}
})().catch(error => {console.error(error); process.exitCode = 1;});
