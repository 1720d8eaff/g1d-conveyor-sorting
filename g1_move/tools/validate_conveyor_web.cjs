// Real-browser acceptance against the local kinematic simulation only.
const {chromium} = require('../.tools/browser/node_modules/playwright-core');
const fs = require('fs');
const path = require('path');
const assert = require('assert/strict');

(async () => {
  const base = (process.env.G1_CONVEYOR_URL || 'http://127.0.0.1:8774').replace(/\/$/, '');
  const target = new URL(base);
  assert(['127.0.0.1', 'localhost'].includes(target.hostname), 'Acceptance only targets a local simulation');
  assert.notEqual(target.port, '8774', 'Use G1_CONVEYOR_URL=http://127.0.0.1:8775; this approval test must not approve the user\'s main 8774 episode');
  const stamp = new Date().toISOString().replace(/[-:]/g, '').replace(/\.\d+Z$/, 'Z');
  const out = path.resolve(process.argv[2] || `runs/hand_${stamp}`);
  const runComparison = process.env.G1_CONVEYOR_SKIP_COMPARISON !== '1';
  const resumeTerminal = process.env.G1_CONVEYOR_RESUME_TERMINAL === '1';
  if (resumeTerminal) assert(process.argv[2], 'Terminal continuation requires the original evidence directory');
  fs.mkdirSync(out, {recursive: true});
  const browser = await chromium.launch({executablePath: '/usr/bin/google-chrome', headless: true,
    args: ['--no-sandbox', '--disable-gpu']});
  const page = await browser.newPage({viewport: {width: 1440, height: 1000}});
  const errors = [], checks = [];
  page.on('pageerror', error => errors.push(String(error)));
  const state = async () => (await page.request.get(base + '/api/state')).json();
  const save = (name, value) => fs.writeFileSync(path.join(out, name), JSON.stringify(value, null, 2));
  const waitState = async (label, predicate, timeout = 240000, pollMs = 400) => {
    const deadline = Date.now() + timeout;
    let nextNotice = 0;
    while (Date.now() < deadline) {
      const current = await state();
      assert.equal(current.service_error, null, current.service_error);
      if (predicate(current)) return current;
      if (Date.now() > nextNotice) {
        console.log(JSON.stringify({waiting: label, stage: current.stage, status: current.status,
          time_s: current.time_s, tracking_time_s: current.tracking_time_s,
          comparison: current.comparison.status}));
        nextNotice = Date.now() + 10000;
      }
      await page.waitForTimeout(pollMs);
    }
    throw new Error(`Timed out after ${timeout / 1000}s: ${label}`);
  };
  const command = async selector => {
    const [response] = await Promise.all([
      page.waitForResponse(response => response.url() === base + '/api/command' && response.request().method() === 'POST'),
      page.click(selector),
    ]);
    assert.equal(response.status(), 200);
    return response.json();
  };
  const cameraView = async view => {
    const [response] = await Promise.all([
      page.waitForResponse(response => response.url() === base + '/api/camera' && response.request().method() === 'POST'),
      page.click(`[data-camera="${view}"]`),
    ]);
    assert.equal(response.status(), 200);
    await page.waitForTimeout(200);
    return response.json();
  };
  try {
    await page.goto(base);
    await page.waitForFunction(() => document.querySelector('#connection').textContent === '本机连接');
    await page.waitForFunction(() => document.querySelector('#frame').naturalWidth > 0);
    assert(await page.locator('#config-form').evaluate(form => form.checkValidity()));
    assert.equal((await state()).hardware_enabled, false);
    const initial = resumeTerminal ? JSON.parse(fs.readFileSync(path.join(out, 'conveyor_approval_initial.json'))) : await state();
    let terminal;
    if (resumeTerminal) {
      const failurePath = path.join(out, 'conveyor_approval_failure.json');
      const previous = JSON.parse(fs.readFileSync(failurePath));
      checks.push(...previous.checks);
      errors.push(...previous.errors);
      for (const extension of ['json', 'png']) fs.copyFileSync(path.join(out, `conveyor_approval_failure.${extension}`), path.join(out, `conveyor_approval_first_failure.${extension}`));
      terminal = await state();
      assert.equal(terminal.status, 'finished');
      assert.equal(terminal.time_s, previous.state.time_s, 'Continue only the same unchanged terminal episode');
      checks.push('continued existing terminal evidence after replacing fixed camera delay with response-based waiting');
    } else {
    assert.equal(initial.stage, 'natural');
    assert.equal(initial.cube_visible, false);
    assert.equal(initial.approval.approved, false);
    assert.equal(initial.tracking_time_s, 0);
    assert.equal(initial.capture.captured, false);
    assert.equal(initial.hand.close_fraction, 0);
    assert.equal(initial.hand_model.original_cad_preserved, true);
    assert.equal(initial.hand_model.kinematics_verified, false);
    assert.equal(initial.hand_model.contact_dynamics, false);
    assert.equal(initial.config.belt_height_offset_m, .085);
    assert.equal(Object.keys(initial.joint_positions).filter(name => name.startsWith('left_h1_')).length, 5);
    assert((await page.locator('#cube-state').textContent()).includes('未出场'));
    save('conveyor_approval_initial.json', initial);
    checks.push('real MuJoCo frame; initial natural pose; hidden cube; valid form; simulation-only');

    await command('#reset');
    await page.waitForFunction(() => document.querySelector('#time-label').textContent.includes('0.00'));
    await command('#step');
    await page.waitForFunction(() => document.querySelector('#time-label').textContent.includes('0.01'));
    assert.equal((await state()).time_s, .01);
    await command('#start');
    await page.waitForFunction(() => document.querySelector('#playback-tag').textContent === '正在播放');
    await page.waitForTimeout(600);
    await command('#pause');
    await page.waitForFunction(() => document.querySelector('#playback-tag').textContent === '已暂停');
    const paused = await state();
    assert(paused.time_s > .01);
    await page.waitForTimeout(250);
    assert.equal((await state()).time_s, paused.time_s);
    assert.equal(paused.tracking_time_s, 0);
    assert.equal(paused.cube_visible, false);
    assert.deepEqual(paused.cube_position_m, initial.cube_position_m);
    checks.push('step; start; pause freezes simulation time');

    for (const view of ['side', 'top', 'front']) {
      await cameraView(view);
      assert.equal((await state()).render.error, null);
      assert(await page.locator('#error').isHidden());
    }
    checks.push('front/side/top camera controls');

    const cameraBefore = (await state()).camera;
    await page.locator('#camera-viewport').scrollIntoViewIfNeeded();
    const viewport = await page.locator('#camera-viewport').boundingBox();
    const cx = viewport.x + viewport.width / 2, cy = viewport.y + viewport.height / 2;
    await page.mouse.move(cx, cy);
    await page.mouse.down();
    await page.mouse.move(cx + 70, cy + 20, {steps: 8});
    await page.mouse.up();
    await page.waitForTimeout(300);
    assert.notEqual((await state()).camera.azimuth, cameraBefore.azimuth);
    const orbit = (await state()).camera;
    await page.mouse.move(cx, cy);
    await page.mouse.down({button: 'right'});
    await page.mouse.move(cx + 35, cy - 20, {steps: 6});
    await page.mouse.up({button: 'right'});
    await page.waitForTimeout(300);
    assert.notDeepEqual((await state()).camera.lookat, orbit.lookat);
    await page.mouse.wheel(0, -100);
    await page.waitForTimeout(300);
    assert((await state()).camera.distance < orbit.distance);
    assert.deepEqual((await state()).joint_positions, paused.joint_positions);
    assert.equal((await state()).render.error, null);
    await cameraView('reset');
    checks.push('real free camera orbit/pan/zoom/reset; robot unchanged');

    await page.selectOption('#mode', 'fixed');
    await command('#config-form button[type="submit"]');
    await page.waitForFunction(() => document.querySelector('#time-label').textContent.includes('0.00'));
    assert.equal((await state()).mode, 'fixed');
    assert.equal((await state()).playback, 'paused');
    await page.selectOption('#mode', 'coordinated');
    await command('#config-form button[type="submit"]');
    await page.waitForTimeout(400);
    assert.equal((await state()).mode, 'coordinated');
    assert.equal((await state()).approval.approved, false);
    assert.equal(Number(await page.locator('#belt_height_offset_m').inputValue()), (await state()).config.belt_height_offset_m);
    checks.push('apply parameters resets and pauses the episode');

    await command('#start');
    const awaiting = await waitState('main preparation and approval gate', current => {
      assert.notEqual(current.status, 'blocked', `Preparation blocked: ${current.block_reason}`);
      return current.status === 'awaiting_approval';
    });
    assert.equal(awaiting.stage, 'awaiting_approval');
    assert.equal(awaiting.playback, 'paused');
    assert.equal(awaiting.cube_visible, true);
    assert.equal(awaiting.spawn.entry_side, 'robot_left');
    assert(awaiting.cube_position_m[1] > awaiting.geometry.initial_torso_position_m[1], 'Entry cube must be on robot +Y side');
    assert(awaiting.spawn.direction_world[1] < 0, 'Default movement must head toward robot right');
    assert.equal(awaiting.tracking_time_s, 0);
    assert.deepEqual(awaiting.approval, {required: true, pending: true, approved: false});
    await page.waitForFunction(() => !document.querySelector('#approve-tracking').hidden);
    assert.equal(await page.locator('#start').isDisabled(), true);
    assert.equal(await page.locator('#step').isDisabled(), true);
    assert((await page.locator('#cube-state').textContent()).includes('机器人左端'));
    const token = (await (await page.request.get(base + '/api/bootstrap')).json()).token;
    for (const action of ['start', 'step']) {
      const rejected = await page.request.post(base + '/api/command', {
        headers: {'Content-Type': 'application/json', 'X-Control-Token': token, Origin: base}, data: {action}
      });
      assert.equal(rejected.status(), 400, `Unapproved ${action} must be rejected`);
    }
    await page.waitForTimeout(700);
    const frozen = await state();
    for (const field of ['time_s', 'tracking_time_s', 'joint_positions', 'cube_position_m', 'approval'])
      assert.deepEqual(frozen[field], awaiting[field], `Approval waiting changed ${field}`);
    assert(frozen.diagnostics.events.some(event => event.code === 'command_rejected'));
    save('conveyor_approval_waiting.json', frozen);
    await page.screenshot({path: path.join(out, 'conveyor_approval_waiting.png'), fullPage: true});
    checks.push('prepared pose and visible robot-left cube wait motionless; ordinary start/step cannot bypass approval');

    const approved = await command('#approve-tracking');
    assert.equal(approved.approval.approved, true);
    assert(approved.diagnostics.events.some(event => event.code === 'tracking_approved_by_user'));
    save('conveyor_approval_approved.json', approved);
    await waitState('explicitly approved tracking starts', current => current.tracking_time_s > 0);
    await waitState('visible hand closing starts', current => {
      assert(!['blocked', 'finished'].includes(current.status), `Episode ended before visible closure: ${current.block_reason}`);
      return current.hand.close_fraction > 0 && current.hand.close_fraction < .8;
    }, 240000, 75);
    await command('#pause');
    const closingPaused = await state();
    assert(closingPaused.hand.close_fraction > 0 && closingPaused.hand.close_fraction < 1,
      'Pause must catch intermediate finger closure, not only a timer before/after it');
    await page.waitForTimeout(650);
    const frozenHand = await state();
    assert.deepEqual(frozenHand.hand, closingPaused.hand);
    assert.deepEqual(frozenHand.joint_positions, closingPaused.joint_positions);
    assert.equal(frozenHand.time_s, closingPaused.time_s);
    save('hand_closing_paused.json', frozenHand);
    await cameraView('hand');
    assert.deepEqual((await state()).camera.lookat, frozenHand.tcp_position_m);
    await page.locator('#frame').screenshot({path: path.join(out, 'hand_closing_near.png')});
    await page.locator('.hand-action').screenshot({path: path.join(out, 'hand_closing_panel.png')});
    checks.push('intermediate visible finger closure pauses exactly; hand closeup changes only the camera');
    await command('#start');
    terminal = await waitState('approved main episode terminates', current => ['blocked', 'finished'].includes(current.status));
    }
    assert.equal(terminal.physical_grasp_verified, false);
    assert.equal(terminal.hardware_enabled, false);
    assert.equal(terminal.approval.approved, true);
    assert.equal(terminal.task_outcome || terminal.terminal_reason, 'lifted_proxy', terminal.block_reason);
    assert.equal(terminal.hand.close_fraction, 1);
    assert.equal(terminal.capture.hand_geometry.geometry_ready, true);
    assert(terminal.capture.lift_height_m >= .049 && terminal.capture.lift_height_m <= .06);
    const mainApproval = structuredClone(terminal.approval);
    const mainTerminal = {stage: terminal.stage, status: terminal.status, time_s: terminal.time_s,
      tracking_time_s: terminal.tracking_time_s, joint_positions: terminal.joint_positions};
    assert(terminal.diagnostics.telemetry.some(row => Number.isFinite(row.position_error_m)));
    assert(terminal.diagnostics.telemetry.some(row => Number.isFinite(row.waist_desired_angle_rad)));
    assert(terminal.diagnostics.telemetry.length <= 600);
    await page.waitForFunction(() => document.querySelector('#diagnostic-events li') &&
      document.querySelector('#position-chart').width > 0 && document.querySelector('#waist-chart').width > 0);
    assert((await page.locator('#telemetry-count').textContent()).match(/[1-9]\d* 个采样点/));
    if (terminal.status === 'blocked') {
      assert((await page.locator('#run-reason').textContent()).includes('拒绝'));
      assert(!(await page.locator('#stage-description').textContent()).includes('持续跟踪'));
    }
    save('conveyor_approval_main_terminal.json', terminal);
    await cameraView('hand');
    assert.deepEqual((await state()).camera.lookat, terminal.tcp_position_m);
    await page.locator('#frame').screenshot({path: path.join(out, 'hand_lifted_near.png')});
    await page.locator('.hand-action').screenshot({path: path.join(out, 'hand_lifted_panel.png')});
    await page.screenshot({path: path.join(out, 'conveyor_approval_main_terminal.png'), fullPage: true});
    checks.push('explicit approval starts tracking; real terminal outcome and diagnostic plots/events recorded');

    if (runComparison) {
    await command('#compare');
    const comparisonWaiting = await waitState('comparison preparation and independent approval gate', current => {
      assert.notEqual(current.comparison.status, 'error', current.comparison.error);
      assert.notEqual(current.comparison.status, 'complete', 'Comparison completed without waiting for approval');
      return current.comparison.status === 'awaiting_approval';
    });
    assert.deepEqual(comparisonWaiting.approval, mainApproval);
    assert.equal(comparisonWaiting.comparison.results.length, 2);
    assert(comparisonWaiting.comparison.results.every(run => run.final_state.status === 'awaiting_approval'));
    assert(comparisonWaiting.comparison.results.every(run => run.final_state.tracking_time_s === 0 && !run.final_state.approval.approved));
    await page.waitForFunction(() => !document.querySelector('#approve-comparison').hidden);
    assert.equal(await page.locator('#approve-tracking').isVisible(), false);
    save('conveyor_approval_comparison_waiting.json', comparisonWaiting);
    await command('#approve-comparison');
    await waitState('approved comparison finishes', current => {
      assert.notEqual(current.comparison.status, 'error', current.comparison.error);
      return current.comparison.status === 'complete';
    });
    const afterComparison = await state();
    assert.deepEqual(afterComparison.approval, mainApproval);
    for (const [field, value] of Object.entries(mainTerminal))
      assert.deepEqual(afterComparison[field], value, `Comparison changed main ${field}`);
    }
    const report = await (await page.request.get(base + '/api/report')).json();
    const comparisonResults = report.comparison.results || [];
    if (runComparison) {
    assert.equal(report.comparison.results.length, 2);
    assert.deepEqual(report.comparison.results.map(run => run.mode), ['fixed', 'coordinated']);
    assert.equal(report.physical_grasp_verified, false);
    const [fixed, coordinated] = report.comparison.results;
    assert.deepEqual(fixed.trace[0].cube_position_m, coordinated.trace[0].cube_position_m);
    assert.deepEqual(fixed.trace[0].joint_positions, coordinated.trace[0].joint_positions);
    }
    const taught = JSON.parse(fs.readFileSync(path.join(__dirname, '../config/conveyor_taught_trajectory.json')));
    const handChecks = [];
    const verifyTrace = (trace, label, initialNatural, requireLift = false) => {
      assert(trace.length > 0);
      const first = trace[0];
      const armNames = Object.keys(first.joint_positions).filter(name => /^(left|right)_(shoulder|elbow|wrist)/.test(name));
      const fingerNames = Object.keys(first.joint_positions).filter(name => name.startsWith('left_h1_'));
      assert.equal(fingerNames.length, 5);
      let maxArmSpeed = 0, maxWaistSpeed = 0, maxFingerSpeed = 0;
      if (initialNatural) assert.equal(first.stage, 'natural');
      const waitingIndex = trace.findIndex(row => row.stage === 'awaiting_approval');
      const approvedIndex = trace.findIndex(row => row.approval?.approved);
      const motionIndex = trace.findIndex(row => row.tracking_time_s > 0);
      assert(waitingIndex >= 0 && approvedIndex > waitingIndex && motionIndex > approvedIndex,
        `${label}: require waiting, explicit approved zero-time row, then moving tracking row`);
      const ready = trace[waitingIndex];
      assert.equal(ready.cube_visible, true);
      assert.equal(ready.tracking_time_s, 0);
      assert.equal(trace[approvedIndex].tracking_time_s, 0);
      taught.joint_names.forEach((name, index) => assert(Math.abs(ready.joint_positions[name] - taught.points.at(-1).positions_rad[index]) < 1e-10));
      for (const row of trace) {
        Object.keys(first.joint_positions).filter(name => name.startsWith('right_')).forEach(name =>
          assert.equal(row.joint_positions[name], first.joint_positions[name]));
        if (row.stage === 'natural' || row.stage === 'preparing') {
          assert.equal(row.cube_visible, false);
          assert.equal(row.approval.approved, false);
          assert.equal(row.tracking_time_s, 0);
          assert.deepEqual(row.cube_position_m, first.cube_position_m);
          assert.equal(row.capture.captured, false);
        }
        if (row.stage === 'awaiting_approval') {
          assert.equal(row.cube_visible, true);
          assert.equal(row.tracking_time_s, 0);
          assert.equal(row.approval.approved, false);
        }
        if (row.tracking_time_s > 0) assert.equal(row.approval.approved, true);
        assert(row.hand.close_fraction >= 0 && row.hand.close_fraction <= 1);
        for (const name of fingerNames) {
          const [lower, upper] = name.endsWith('thumb_flexion') ? [-1.2, 0] : [0, 1.4];
          assert(row.joint_positions[name] >= lower - 1e-8 && row.joint_positions[name] <= upper + 1e-8,
            `${label}: ${name} exceeds declared approximate model range`);
        }
        if (row.capture.captured) {
          assert.equal(row.hand.close_fraction, 1);
          assert.equal(row.hand.ready_to_capture, true);
          assert.equal(row.capture.hand_geometry.geometry_ready, true);
          const geometry = row.capture.hand_geometry;
          assert(geometry.minimum_hand_cube_distance_m >= -geometry.maximum_geometry_overlap_m - 1e-8);
          for (const name of ['index', 'middle', 'thumb'])
            assert(geometry.finger_min_distances_m[name] <= geometry.maximum_finger_gap_m + 1e-8);
        }
      }
      for (let index = 1; index < trace.length; index++) {
        const before = trace[index - 1], row = trace[index], dt = row.time_s - before.time_s;
        if (dt <= 1e-9) continue;
        for (const name of armNames) maxArmSpeed = Math.max(maxArmSpeed, Math.abs(row.joint_positions[name] - before.joint_positions[name]) / dt);
        maxWaistSpeed = Math.max(maxWaistSpeed, Math.abs(row.joint_positions.torso_Joint - before.joint_positions.torso_Joint) / dt);
        for (const name of fingerNames) maxFingerSpeed = Math.max(maxFingerSpeed, Math.abs(row.joint_positions[name] - before.joint_positions[name]) / dt);
        assert(Math.abs(row.hand.close_fraction - before.hand.close_fraction) <= dt / .5 + 1e-8,
          `${label}: finger animation exceeds the 0.5 s close/reopen schedule`);
      }
      assert(maxArmSpeed <= .15 + 1e-7, `${label}: arm speed ${maxArmSpeed}`);
      assert(maxWaistSpeed <= .075 + 1e-7, `${label}: waist speed ${maxWaistSpeed}`);
      const captureIndex = trace.findIndex(row => row.capture.captured);
      const geometryIndex = trace.findIndex(row => row.capture.hand_geometry.geometry_ready);
      const closedIndex = trace.findIndex(row => row.hand.close_fraction === 1);
      const movingFingerIndex = trace.findIndex(row => row.hand.close_fraction > 0);
      if (requireLift || captureIndex >= 0) {
        assert(movingFingerIndex > 0 && closedIndex >= movingFingerIndex);
        assert(geometryIndex >= 0 && geometryIndex < captureIndex,
          `${label}: geometric proximity must be recorded before capture, not merely a close timer`);
        assert(trace[closedIndex].time_s - trace[movingFingerIndex - 1].time_s >= .5 - 1e-8);
        assert(trace[captureIndex].time_s - trace[closedIndex].time_s >= .25 - 1e-8);
        for (const name of fingerNames) {
          const closedAngle = trace[closedIndex].joint_positions[name];
          assert(Math.abs(closedAngle) > .001, `${label}: ${name} never visibly moved`);
          for (const row of trace) assert(Math.abs(row.joint_positions[name] - closedAngle * row.hand.close_fraction) < 1e-8);
        }
      }
      handChecks.push({label, samples: trace.length, maximum_arm_speed_rad_s: maxArmSpeed,
        maximum_waist_speed_rad_s: maxWaistSpeed, maximum_finger_speed_rad_s: maxFingerSpeed,
        first_closing_time_s: trace[movingFingerIndex]?.time_s, first_fully_closed_time_s: trace[closedIndex]?.time_s,
        geometry_ready_time_s: trace[geometryIndex]?.time_s, capture_time_s: trace[captureIndex]?.time_s,
        geometry_at_capture: trace[captureIndex]?.capture.hand_geometry});
    };
    verifyTrace(report.episode_trace, 'main episode', false, true);
    for (const run of comparisonResults) verifyTrace(run.trace, run.mode, true);
    const logs = await (await page.request.get(base + '/api/logs')).json();
    if (runComparison) assert(logs.events.some(event => event.code === 'comparison_approved_by_user'));
    const csv = await (await page.request.get(base + '/api/report.csv')).text();
    assert(csv.includes('cube_visible') && csv.includes('approval') && csv.includes('joint_positions'));
    save('conveyor_approval_report.json', report);
    save('conveyor_approval_logs.json', logs);
    fs.writeFileSync(path.join(out, 'conveyor_approval_trace.csv'), csv);
    if (runComparison) {
      assert(await page.locator('#comparison').innerText().then(text => text.includes('固定腰部') && text.includes('腰臂协同')));
      checks.push('same-start comparison requires independent approval and cannot alter main episode');
    }
    checks.push('trace proves hidden preparation, visible frozen gate, approval-before-motion and right-arm freeze');
    checks.push('five CAD finger joints visibly move through a bounded 0.5 s closure; geometry and closed hold precede capture');
    assert.deepEqual(errors, []);
    await page.screenshot({path: path.join(out, 'conveyor_approval_console.png'), fullPage: true});
    const reset = await command('#reset');
    assert.equal(reset.stage, 'natural');assert.equal(reset.time_s, 0);
    assert.equal(reset.approval.approved, false);assert.equal(reset.approval.pending, false);
    assert.equal(reset.capture.captured, false);assert.equal(reset.cube_visible, false);
    assert.equal(reset.hand.close_fraction, 0);assert.equal(reset.hand.ready_to_capture, false);
    assert.equal(reset.hand.hold_elapsed_s, 0);assert.equal(reset.hand.phase, 'open');
    for (const name of Object.keys(initial.joint_positions).filter(name => name.startsWith('left_h1_')))
      assert.equal(Math.abs(reset.joint_positions[name]), 0);
    save('hand_reset.json', reset);
    checks.push('reset reopens fingers, clears capture/timers, hides cube and revokes approval');
    const result = {at: new Date().toISOString(), base, artifacts: out, hardware_enabled: false, physical_grasp_verified: false,
      checks, errors, comparison_run: runComparison, resumed_terminal_evidence: resumeTerminal, hand_checks: handChecks,
      main: {status: terminal.status, outcome: terminal.task_outcome || terminal.terminal_reason,
        tracking_time_s: terminal.tracking_time_s, capture: terminal.capture, block_reason: terminal.block_reason},
      results: comparisonResults.map(({mode, outcome, summary, final_state}) =>
        ({mode, outcome, summary, preparation: final_state.preparation, capture: final_state.capture,
          final_status: final_state.status, block_reason: final_state.block_reason}))};
    save('conveyor_approval_acceptance.json', result);
    console.log(JSON.stringify(result, null, 2));
  } catch (error) {
    await page.screenshot({path: path.join(out, 'conveyor_approval_failure.png'), fullPage: true});
    save('conveyor_approval_failure.json', {error: String(error), checks, errors, state: await state().catch(() => null)});
    throw error;
  } finally {
    await browser.close();
  }
})().catch(error => {console.error(error); process.exit(1);});
