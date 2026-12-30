/* All browser requests are intercepted: no simulator, camera, model, or live service. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require('../.tools/browser/node_modules/playwright-core');
const staticDir = path.resolve(__dirname, '../src/g1_move/static');
const clone = value => JSON.parse(JSON.stringify(value));
const svg = '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="480"><rect width="640" height="480" fill="#233b36"/><text x="320" y="240" text-anchor="middle" fill="#fff" font-size="18">ISOLATED OCCLUSION UI FIXTURE</text></svg>';
let state = {
  status: 'ready', stage: 'natural', stage_label: '双臂自然下垂', time_s: 0, tracking_time_s: 0,
  cube_visible: false, playback: 'paused',
  config: {mode: 'coordinated', profile: 'geometric', motion_speed_scale: 5,
    grasp_tcp_height_m: .08, shoulder_gap_m: .25, column_raise_m: .15,
    belt_height_offset_m: .085, belt_speed_m_s: .15, direction: 1, lane_offset_m: 0,
    observation_side: 'left', automatic_spawn: true, arrival_delay_s: 12, occlusion_prediction_max_s: 20},
  camera: {azimuth: 135, elevation: -14, distance: 2.65, lookat: [.1, 0, .63]},
  summary: {}, comparison: {status: 'idle'}, collision: {passed: true},
  preparation: {progress: 0, target_reached: false, duration_s: 8.69, speed_scale: 5},
  approval: {required: true, pending: false, approved: false},
  vision: {status: 'not_detected', detected: false, track_confirmed: false, position_m: null, velocity_m_s: null},
  vision_render: {available: true}, environment: {spawned: false, clock_s: 0, entry_side: 'robot_left'},
  observation: {side: 'left', waist_target_rad: 0, ready: false},
  perception_gate: {motion_allowed: false, reason: 'preparation_not_complete'},
  diagnostics: {events: [], telemetry: []},
};
const basePrediction = {active: false, reason: 'not_final_approach', elapsed_s: null,
  max_horizon_s: 20, uncertainty_m: null, max_uncertainty_m: .025, position_m: null,
  velocity_m_s: null, evidence: {expected: false, reason: 'not_final_approach',
    occluded_fraction: 0, capture_time_s: null, target_in_frame: true}, reobserving: false};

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
    if (pathname === '/api/bootstrap') return route.fulfill({json: {token: 'isolated-occlusion-token', state: clone(state)}});
    if (pathname === '/api/state') return route.fulfill({json: clone(state)});
    if (request.method() === 'POST') posts.push({path: pathname, payload: request.postDataJSON()});
    if (pathname === '/api/command') {
      const payload = request.postDataJSON();
      if (payload.action === 'approve_tracking') Object.assign(state, {status: 'running', stage: 'tracking',
        playback: 'playing', approval: {required: true, pending: false, approved: true},
        perception_gate: {source: 'visual', motion_allowed: true, reason: 'confirmed_visual_track'}});
      if (payload.action === 'configure') Object.assign(state, {config: {...state.config, ...payload.config},
        status: 'ready', stage: 'natural', playback: 'paused',
        approval: {required: true, pending: false, approved: false},
        perception_gate: {source: 'none', motion_allowed: false, reason: 'preparation_not_complete'},
        occlusion_prediction: {...basePrediction, max_horizon_s: payload.config.occlusion_prediction_max_s}});
      return route.fulfill({json: clone(state)});
    }
    return route.fulfill({status: 404, json: {error: 'Unexpected isolated request'}});
  });
  let tick = 0;
  const present = async patch => {
    Object.assign(state, patch, {time_s: ++tick});
    await page.waitForFunction(time => document.getElementById('time-label').textContent === `t = ${time.toFixed(2)} s`, tick);
  };
  try {
    await page.goto('http://conveyor-occlusion.test/simulation');
    await page.waitForFunction(() => document.getElementById('connection').textContent === '本机连接');
    assert.equal(await page.locator('#occlusion-prediction').isVisible(), false);
    assert.equal(await page.locator('#vision-position').textContent(), '—');
    assert.equal(await page.locator('#approve-tracking').isVisible(), false);
    assert.equal(await page.locator('#occlusion_prediction_max_s').inputValue(), '20');
    assert.equal(posts.length, 0);
    cases.push('legacy state has no invented predictions and starts without commands');

    await present({stage: 'watching', status: 'running', playback: 'playing',
      occlusion_prediction: {...basePrediction, reason: 'missing_velocity_history'},
      perception_gate: {source: 'none', motion_allowed: false, reason: 'no_confirmed_visual_observation'}});
    assert.equal(await page.locator('#approve-tracking').isVisible(), false);
    assert.equal(await page.locator('#vision-detection').textContent(), '未检测 / 未确认');
    assert((await page.locator('#prediction-reason').textContent()).includes('缺少有效速度历史'));
    assert((await page.locator('#perception-gate').textContent()).includes('目标跟踪关闭'));
    assert.equal(posts.length, 0);
    cases.push('unconfirmed visual search neither enables prediction nor bypasses approval');

    await present({stage: 'awaiting_approval', status: 'awaiting_approval', playback: 'paused',
      approval: {required: true, pending: true, approved: false},
      vision: {status: 'confirmed', detected: true, track_confirmed: true, observation_age_s: .1,
        position_m: [.3, .2, .8], velocity_m_s: [.05, 0, 0]},
      occlusion_prediction: {...basePrediction},
      perception_gate: {source: 'visual', motion_allowed: false, reason: 'camera_confirmed_awaiting_approval'}});
    assert.equal(await page.locator('#approve-tracking').isDisabled(), false);
    assert.equal(await page.locator('#start').isDisabled(), true);
    assert.equal(await page.locator('#vision-position').textContent(), '0.300 / 0.200 / 0.800');
    assert.equal(posts.length, 0);
    await page.locator('#approve-tracking').click();
    await page.waitForFunction(() => document.getElementById('approve-tracking').hidden);
    assert.deepEqual(posts.map(post => post.payload.action), ['approve_tracking']);
    assert((await page.locator('#reason-title').textContent()).includes('视觉已确认'));
    cases.push('actual detection retains the existing explicit second-step approval');

    const predicting = {...basePrediction, active: true, reason: 'expected_self_occlusion_prediction',
      elapsed_s: 2.8, uncertainty_m: .014, position_m: [.44, .2, .8], velocity_m_s: [.05, 0, 0],
      evidence: {expected: true, reason: 'hand_occludes_target', occluded_fraction: .8,
        capture_time_s: 2, target_in_frame: true}};
    await present({stage: 'tracking', stage_label: '跟踪与抓取',
      vision: {status: 'lost', detected: false, track_confirmed: false, observation_age_s: 2.8,
        position_m: null, velocity_m_s: null}, occlusion_prediction: predicting,
      perception_gate: {source: 'prediction', motion_allowed: true, reason: 'expected_self_occlusion_prediction'}});
    assert.equal(await page.locator('#vision-detection').textContent(), '未检测 / 未确认');
    assert.equal(await page.locator('#vision-position').textContent(), '—');
    assert.equal(await page.locator('#vision-velocity').textContent(), '—');
    assert((await page.locator('#vision-status').textContent()).includes('非当前实测'));
    assert.equal(await page.locator('#prediction-time').textContent(), '2.800 / 20.000 s');
    assert.equal(await page.locator('#prediction-uncertainty').textContent(), '14.0 / 25.0 mm');
    assert.equal(await page.locator('#prediction-position').textContent(), '0.440 / 0.200 / 0.800');
    assert((await page.locator('#reason-title').textContent()).includes('有限预测跟随'));
    assert(!(await page.locator('#reason-title').textContent()).includes('视觉已确认'));
    assert((await page.locator('#stage-description').textContent()).includes('不作为新的视觉实测'));
    assert.equal(await page.locator('#perception-gate.allowed').count(), 0);
    assert.equal(await page.locator('#perception-gate.predicting').count(), 1);
    assert.equal(await page.locator('#approve-tracking').isVisible(), false);
    await page.locator('.vision-card').screenshot({path: '/tmp/conveyor-occlusion-ui.png'});
    cases.push('predicted following is amber and separate from missing actual observations');

    const stopReasons = {
      prediction_timeout: '预测时长已达到上限', prediction_uncertain: '预测误差估计超过上限',
      not_final_approach: '尚未进入允许预测的接近末段', unexpected_visual_loss: '失视不符合预期手部遮挡',
      stale_camera_frame: '相机帧已过期', target_out_of_view: '目标已离开相机视野',
      reacquisition_mismatch: '重新检测的目标与原轨迹不一致', missing_velocity_history: '缺少有效速度历史',
      occlusion_reference_mismatch: '同帧遮挡证据对应的预测目标与当前轨迹不一致',
      post_contact_prediction_forbidden: '建立接触后禁止继续预测跟随',
    };
    for (const [reason, label] of Object.entries(stopReasons)) {
      await present({stage: 'vision_lost', occlusion_prediction: {...predicting, active: false,
        reobserving: true, reason, elapsed_s: reason === 'prediction_timeout' ? 20.05 : 2.8,
        uncertainty_m: reason === 'prediction_uncertain' ? .03 : .014, position_m: null, velocity_m_s: null},
        perception_gate: {source: 'none', motion_allowed: false, reason: 'visual_observation_missing_or_stale'}});
      assert((await page.locator('#prediction-reason').textContent()).includes(`停止原因：${label}`));
      assert((await page.locator('#reason-title').textContent()).includes('预测跟随已停止'));
      assert((await page.locator('#reason-detail').textContent()).includes(label));
      assert((await page.locator('#stage-description').textContent()).includes('当前不执行'));
      assert.equal(await page.locator('#prediction-position').textContent(), '—');
      assert.equal(await page.locator('#perception-gate.predicting').count(), 0);
      assert.equal(await page.locator('#perception-gate.allowed').count(), 0);
    }
    cases.push('all ten stop reasons revoke predicted presentation and explain reobservation');

    await present({occlusion_prediction: {...basePrediction, reason: 'post_contact_prediction_forbidden'}});
    assert.equal(await page.locator('#prediction-status').textContent(), '预测跟随已停止');
    assert((await page.locator('#prediction-reason').textContent()).startsWith('停止原因：'));
    assert(!(await page.locator('#prediction-status').textContent()).includes('等待重新观察'));
    await present({occlusion_prediction: {...basePrediction, reason: 'occlusion_reference_mismatch'}});
    assert.equal(await page.locator('#prediction-status').textContent(), '预测跟随已停止');
    assert.equal(await page.locator('#prediction-reason').textContent(), `停止原因：${stopReasons.occlusion_reference_mismatch}`);
    cases.push('a terminal prediction stop remains explicit without inventing active reobservation');

    await present({stage: 'tracking',
      vision: {status: 'confirmed', detected: true, track_confirmed: true, observation_age_s: .1,
        position_m: [.48, .2, .8], velocity_m_s: [.05, 0, 0]},
      occlusion_prediction: {...basePrediction, reason: 'reacquired_visual_track'},
      perception_gate: {source: 'reacquired_visual', motion_allowed: true, reason: 'reacquired_visual_track'}});
    assert((await page.locator('#reason-title').textContent()).includes('已重新检测'));
    assert((await page.locator('#prediction-status').textContent()).includes('恢复实测视觉'));
    assert.equal(await page.locator('#vision-position').textContent(), '0.480 / 0.200 / 0.800');
    assert.equal(await page.locator('#prediction-position').textContent(), '—');
    assert.equal(await page.locator('#prediction-time').textContent(), '— / 20.000 s');
    assert.equal(await page.locator('#perception-gate.allowed').count(), 1);
    cases.push('reacquired visual observations restore measured display and clear prior predictions');

    await present({occlusion_prediction: null, perception_gate: {source: 'prediction', motion_allowed: true,
      reason: 'expected_self_occlusion_prediction'}});
    assert((await page.locator('#vision-status').textContent()).includes('非当前实测'));
    assert(!(await page.locator('#reason-title').textContent()).includes('视觉已确认'));
    assert.equal(await page.locator('#prediction-time').textContent(), '— / — s');
    assert.equal(await page.locator('#prediction-uncertainty').textContent(), '— / — mm');
    assert.equal(await page.locator('#prediction-position').textContent(), '—');
    cases.push('source alone cannot falsely claim a measured track when optional prediction data is missing');

    await present({occlusion_prediction: predicting,
      vision: {status: 'lost', detected: false, track_confirmed: false, position_m: null, velocity_m_s: null}});
    await page.setViewportSize({width: 390, height: 844});
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);
    assert.equal(await page.locator('#occlusion-prediction').isVisible(), true);
    await page.locator('.vision-card').screenshot({path: '/tmp/conveyor-occlusion-ui-mobile.png'});
    assert.equal(posts.length, 1);
    cases.push('390px prediction display has no page overflow or automatic commands');

    const input = page.locator('#occlusion_prediction_max_s');
    assert.equal(await input.getAttribute('min'), '0.1');
    assert.equal(await input.getAttribute('max'), '60');
    assert.equal(await input.getAttribute('step'), '0.1');
    assert((await input.getAttribute('title')).includes('20 s 不保证能持续预测'));
    assert((await page.locator('#prediction-limit-note').textContent()).includes('误差预算'));
    await input.fill('12.5');
    await page.waitForResponse(response => new URL(response.url()).pathname === '/api/state');
    assert.equal(posts.length, 1);
    assert.equal(await page.locator('#prediction-time').textContent(), '2.800 / 20.000 s');
    await input.fill('60.1'); assert.equal(await input.evaluate(element => element.checkValidity()), false);
    await input.fill('0'); assert.equal(await input.evaluate(element => element.checkValidity()), false);
    await input.fill('12.5');
    const configured = page.waitForResponse(response => new URL(response.url()).pathname === '/api/command');
    await page.locator('#config-form button[type=submit]').click(); await configured;
    await page.waitForFunction(() => document.getElementById('prediction-time').textContent === '— / 12.500 s');
    assert.equal(posts.at(-1).payload.action, 'configure');
    assert.equal(posts.at(-1).payload.config.occlusion_prediction_max_s, 12.5);
    assert.equal(state.approval.approved, false);
    assert.equal(await page.locator('#approve-tracking').isVisible(), false);
    assert.equal(await input.inputValue(), '12.5');
    assert.equal(await page.locator('#prediction-uncertainty').textContent(), '— / 25.0 mm');
    cases.push('horizon draft stays unapplied until explicit configure/reset; independent 25mm budget remains');
    assert.deepEqual(errors, []);
    assert.deepEqual(posts.map(post => post.payload.action), ['approve_tracking', 'configure']);
    console.log(JSON.stringify({passed: cases.length, cases, stop_reasons_checked: Object.keys(stopReasons).length,
      explicit_commands: posts.map(post => post.payload.action), real_service_connections: 0,
      screenshots: ['/tmp/conveyor-occlusion-ui.png', '/tmp/conveyor-occlusion-ui-mobile.png']}, null, 2));
  } finally {await browser.close();}
})().catch(error => {console.error(error); process.exitCode = 1;});
