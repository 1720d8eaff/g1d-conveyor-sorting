/* Playback and second-step continuity; every URL is intercepted. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require('../.tools/browser/node_modules/playwright-core');
const staticDir = path.resolve(__dirname, '../src/g1_move/static');
const clone = value => JSON.parse(JSON.stringify(value));
const state = {status: 'ready', stage: 'natural', stage_label: '双臂自然下垂', time_s: 0,
  tracking_time_s: 0, cube_visible: false, playback: 'paused',
  config: {mode: 'coordinated', profile: 'geometric', motion_speed_scale: 5, grasp_tcp_height_m: .08,
    shoulder_gap_m: .25, column_raise_m: .15, belt_height_offset_m: .085, belt_speed_m_s: .15,
    direction: 1, lane_offset_m: 0, observation_side: 'left', automatic_spawn: true, arrival_delay_s: 12,
    occlusion_prediction_max_s: 20},
  limits: {arm_speed_rad_s: .75, waist_speed_rad_s: .375, preparation_arm_speed_rad_s: .75},
  playback_timing: {first_step_rate: 5, other_stage_rate: 1, current_stage_rate: 5,
    simulation_step_s: .01, basis: 'wall_time_target', control_limits_unchanged: true},
  camera: {azimuth: 135, elevation: -14, distance: 2.65, lookat: [.1, 0, .63]},
  summary: {}, comparison: {status: 'idle'}, collision: {passed: true},
  preparation: {progress: 0, target_reached: false, duration_s: 8.69, speed_scale: 5},
  approval: {required: true, pending: false, approved: false},
  vision: {status: 'not_detected', detected: false, track_confirmed: false},
  vision_render: {available: false}, hand_physics: {enabled: true},
  environment: {spawned: false, clock_s: 0, entry_side: 'robot_left'},
  perception_gate: {motion_allowed: false, source: 'none', reason: 'preparation_not_complete'},
  diagnostics: {events: [], telemetry: []}};

(async () => {
  const browser = await chromium.launch({executablePath: '/usr/bin/google-chrome', headless: true,
    args: ['--no-sandbox', '--disable-dev-shm-usage', '--disable-gpu']});
  const page = await browser.newPage({viewport: {width: 1440, height: 1100}});
  const posts = [], errors = [], cases = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.route('**/*', async route => {
    const request = route.request(), pathname = new URL(request.url()).pathname;
    const asset = {'/simulation': 'conveyor.html', '/conveyor.js': 'conveyor.js', '/conveyor.css': 'conveyor.css'}[pathname];
    if (asset) return route.fulfill({body: fs.readFileSync(path.join(staticDir, asset)),
      contentType: asset.endsWith('.js') ? 'text/javascript' : asset.endsWith('.css') ? 'text/css' : 'text/html'});
    if (pathname === '/frame.jpg') return route.fulfill({contentType: 'image/svg+xml',
      body: '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="480"><rect width="640" height="480" fill="#233b36"/></svg>'});
    if (pathname === '/api/bootstrap') return route.fulfill({json: {token: 'playback-test', state: clone(state)}});
    if (pathname === '/api/state') return route.fulfill({json: clone(state)});
    if (request.method() === 'POST') posts.push(request.postDataJSON());
    if (pathname === '/api/command') {
      assert.equal(request.postDataJSON().action, 'approve_tracking');
      Object.assign(state, {status: 'running', stage: 'tracking', playback: 'playing',
        approval: {required: true, pending: false, approved: true},
        perception_gate: {motion_allowed: true, source: 'visual', reason: 'confirmed_visual_track'}});
      return route.fulfill({json: clone(state)});
    }
    return route.fulfill({status: 404, json: {error: 'Unexpected intercepted URL'}});
  });
  let tick = 0;
  const present = async patch => {
    Object.assign(state, patch, {time_s: ++tick});
    await page.waitForFunction(time => document.getElementById('time-label').textContent === `t = ${time.toFixed(2)} s`, tick);
  };
  try {
    await page.goto('http://conveyor-playback.test/simulation');
    await page.waitForFunction(() => document.getElementById('connection').textContent === '本机连接');
    const note = await page.locator('#playback-speed-note').textContent();
    for (const text of ['第一步播放 5×', '等待来料与第二步播放 1×', '与控制限速独立', '0.01 s', '计算负载']) assert(note.includes(text));
    assert((await page.locator('#step').textContent()).includes('0.01 s'));
    assert((await page.locator('#motion-speed-stage').textContent()).includes('0.750'));
    assert.equal(await page.locator('label[for="motion_speed_scale"]').textContent(), '跟踪关节速度上限');
    assert.deepEqual(await page.locator('#motion_speed_scale option').evaluateAll(options => options.map(option => option.value)), ['1', '3', '5']);
    assert((await page.locator('#motion-speed-applied').textContent()).includes('档位 5'));
    assert((await page.locator('#motion-speed-note').textContent()).includes('动画播放独立为第一步 5×、第二步 1×'));
    assert.equal(posts.length, 0);
    cases.push('first-step playback 5x is distinct from unchanged physics step and controller limits');

    await present({status: 'running', stage: 'watching', playback: 'playing',
      playback_timing: {...state.playback_timing, current_stage_rate: 1},
      perception_gate: {motion_allowed: false, source: 'none', reason: 'no_confirmed_visual_observation'}});
    assert((await page.locator('#playback-speed-note').textContent()).includes('等待来料与第二步播放 1×'));
    assert.equal(await page.locator('#approve-tracking').isVisible(), false);
    assert.equal(posts.length, 0);
    cases.push('waiting for an actual target stays 1x without an approval shortcut');

    await present({status: 'awaiting_approval', stage: 'awaiting_approval', playback: 'paused',
      approval: {required: true, pending: true, approved: false},
      vision: {status: 'confirmed', detected: true, track_confirmed: true},
      perception_gate: {motion_allowed: false, source: 'visual', reason: 'camera_confirmed_awaiting_approval'}});
    assert.equal(await page.locator('#approve-tracking').isDisabled(), false);
    assert.equal(await page.locator('#start').isDisabled(), true);
    assert((await page.locator('#approve-tracking').textContent()).includes('抬升 5 cm'));
    assert((await page.locator('#reason-detail').textContent()).includes('批准一次'));
    assert((await page.locator('#reason-detail').textContent()).includes('无需再次批准'));
    assert.equal(posts.length, 0);
    await page.locator('#approve-tracking').click();
    await page.waitForFunction(() => document.getElementById('approve-tracking').hidden);
    assert.deepEqual(posts.map(row => row.action), ['approve_tracking']);
    cases.push('one explicit approval covers tracking, grasping and the 5cm lift');

    await present({stage: 'vision_lost',
      vision: {status: 'lost', detected: false, track_confirmed: false},
      perception_gate: {motion_allowed: false, source: 'none', reason: 'visual_observation_missing_or_stale'}});
    assert.equal(await page.locator('#approve-tracking').isVisible(), false);
    assert((await page.locator('#reason-detail').textContent()).includes('已批准的第二步'));
    assert((await page.locator('#reason-detail').textContent()).includes('同一目标后自动继续'));
    await present({perception_gate: {motion_allowed: false, source: 'none', reason: 'visual_recovery_mismatch'}});
    assert((await page.locator('#perception-gate').textContent()).includes('重新观察的目标与原轨迹不匹配，继续停止跟随'));
    assert(!(await page.locator('#perception-gate').textContent()).includes('visual_recovery_mismatch'));
    assert.equal(await page.locator('#approve-tracking').isVisible(), false);
    assert.equal(posts.length, 1);
    cases.push('recovery mismatch is explained in Chinese while following stays stopped without a new approval');
    await present({stage: 'tracking', vision: {status: 'confirmed', detected: true, track_confirmed: true},
      perception_gate: {motion_allowed: true, source: 'reacquired_visual', reason: 'reacquired_visual_track'}});
    assert.equal(await page.locator('#approve-tracking').isVisible(), false);
    assert((await page.locator('#reason-title').textContent()).includes('已重新检测'));
    assert.equal(posts.length, 1);
    cases.push('temporary visual loss and reacquisition remain within the same approved second step');

    await present({stage: 'lifting', stage_label: '抬升 5 cm',
      capture: {captured: true, lift_height_m: .025},
      vision: {status: 'not_detected', detected: false, track_confirmed: false},
      perception_gate: {motion_allowed: true, source: 'contact_feedback', reason: 'contact_feedback_grasp'}});
    assert.equal(await page.locator('#reason-title').textContent(), '第二步：接触反馈保持与抬升');
    assert((await page.locator('#reason-detail').textContent()).includes('当前相机可以未检测到目标'));
    assert(!(await page.locator('#reason-title').textContent()).includes('视觉已确认'));
    assert((await page.locator('#perception-gate').textContent()).includes('接触反馈控制已开启'));
    assert((await page.locator('#stage-description').textContent()).includes('无需再次批准'));
    assert.equal(await page.locator('#vision-detection').textContent(), '未检测 / 未确认');
    assert.equal(await page.locator('#approve-tracking').isVisible(), false);
    assert.equal(posts.length, 1);
    await page.setViewportSize({width: 390, height: 844});
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    await page.locator('#run-reason').screenshot({path: '/tmp/conveyor-contact-lift-ui.png'});
    cases.push('contact-driven lift is not labeled visual confirmation and needs no new approval');

    await present({stage: 'done', status: 'finished', playback: 'paused', task_outcome: 'lifted_contact',
      terminal_reason: 'lifted_contact', capture: {captured: true, lift_height_m: .05},
      perception_gate: {motion_allowed: false, source: 'none', reason: 'lifted_contact'}});
    assert((await page.locator('#lift-state').textContent()).includes('50.0 / 50.0 mm'));
    assert.equal(await page.locator('#reason-title').textContent(), '本回合已结束：已完成接触抬升');
    assert.equal(await page.locator('#perception-gate').textContent(), '目标跟踪关闭：已完成接触抬升');
    assert.equal(await page.locator('#perception-gate.allowed').count(), 0);
    assert(!(await page.locator('#run-reason').textContent()).includes('接触反馈保持与抬升'));
    assert(!(await page.locator('#stage-description').textContent()).includes('按接触反馈保持抓持并抬升'));
    assert.equal(await page.locator('#approve-tracking').isVisible(), false);
    assert.equal(await page.locator('#approve-tracking').isDisabled(), true);
    for (const selector of ['#start', '#step', '#pause']) assert.equal(await page.locator(selector).isDisabled(), true);
    assert.deepEqual(posts.map(row => row.action), ['approve_tracking']);
    assert.deepEqual(errors, []);
    cases.push('complete 5cm lift finishes with exactly one explicit approval command');
    for (const [reason, title] of [['visual_recovery_timeout', '重新观察超时'], ['target_tracking_timeout', '目标跟踪超时']]) {
      await present({task_outcome: null, terminal_reason: reason,
        approval: {required: true, pending: false, approved: false},
        perception_gate: {motion_allowed: false, source: 'none', reason}});
      assert.equal(await page.locator('#reason-title').textContent(), `本回合已结束：${title}`);
      assert((await page.locator('#perception-gate').textContent()).includes(`${title}，回合已结束`));
      assert.equal(await page.locator('#start').isDisabled(), true);
      assert.equal(await page.locator('#approve-tracking').isVisible(), false);
    }
    assert.equal(posts.length, 1);
    assert.deepEqual(errors, []);
    cases.push('recovery and tracking timeouts use Chinese terminal reasons and keep completed episodes stopped');
    for (const [reason, status, detail] of [
      ['contact_lost', 'finished', '抓持接触丢失，抬升已停止'],
      ['hand_feedback_fault', 'blocked', '手部反馈故障，动作已停止'],
    ]) {
      await present({stage: 'done', status, playback: 'paused', task_outcome: reason, terminal_reason: reason,
        block_reason: reason === 'hand_feedback_fault' ? '手部反馈已过期' : null,
        capture: {captured: true, lift_height_m: .025},
        approval: {required: true, pending: false, approved: true},
        perception_gate: {motion_allowed: false, source: 'none', reason}});
      assert(!(await page.locator('#reason-title').textContent()).includes('接触反馈保持与抬升'));
      assert(!(await page.locator('#stage-description').textContent()).includes('按接触反馈保持抓持并抬升'));
      assert((await page.locator('#perception-gate').textContent()).includes(detail));
      assert(!(await page.locator('#perception-gate').textContent()).includes('接触反馈控制已开启'));
      assert.equal(await page.locator('#perception-gate.allowed').count(), 0);
      for (const selector of ['#start', '#step', '#pause']) assert.equal(await page.locator(selector).isDisabled(), true);
      assert.equal(await page.locator('#approve-tracking').isVisible(), false);
      assert.equal(await page.locator('#approve-tracking').isDisabled(), true);
    }
    assert.equal(posts.length, 1);
    assert.deepEqual(errors, []);
    cases.push('post-capture contact loss and feedback fault stop lift presentation and motion without intermediate approval');
    console.log(JSON.stringify({passed: cases.length, cases, real_service_connections: 0}, null, 2));
  } finally {await browser.close();}
})().catch(error => {console.error(error); process.exitCode = 1;});
