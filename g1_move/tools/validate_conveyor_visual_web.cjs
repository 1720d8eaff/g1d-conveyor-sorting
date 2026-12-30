// Local application acceptance. Starts observation, leaves grasp UNAPPROVED.
const {chromium} = require('../.tools/browser/node_modules/playwright-core');
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');

(async () => {
  const base = process.env.G1_CONVEYOR_URL || 'http://127.0.0.1:8775';
  assert(['127.0.0.1', 'localhost'].includes(new URL(base).hostname));
  const out = path.resolve(process.argv[2] || 'runs/visual_gate_20261025/web');
  fs.mkdirSync(out, {recursive: true});
  const browser = await chromium.launch({executablePath:'/usr/bin/google-chrome',
    headless:true, args:['--no-sandbox', '--disable-gpu']});
  const page = await browser.newPage({viewport:{width:1440,height:1100}});
  const errors = [];
  page.on('pageerror', error => errors.push(String(error)));
  const state = async () => (await page.request.get(base+'/api/state')).json();
  try {
    await page.goto(base+'/simulation');
    await page.waitForFunction(() => document.querySelector('#connection').textContent === '本机连接');
    const initial = await state();
    assert.equal(initial.hardware_enabled, false);
    assert.equal(initial.stage, 'natural', 'Only start a fresh episode; never reset an existing user run');
    assert.equal(initial.time_s, 0.);
    assert.equal(initial.vision.track_confirmed, false);
    assert.equal(initial.config.spawn_mode, 'random_left');
    assert.equal(initial.config.sensor_profile, 'stereo_mild');
    assert.equal(initial.environment.actual_spawn, null);
    assert.equal(await page.locator('#approve-tracking').isEnabled(), false);
    await page.locator('#start').click();
    let current, lastNotice = 0;
    const deadline = Date.now()+300000;
    while (Date.now() < deadline) {
      current = await state();
      assert.equal(current.service_error, null, current.service_error);
      assert.notEqual(current.status, 'blocked', current.block_reason);
      assert.equal(current.approval.approved, false);
      assert.equal(current.perception_gate.motion_allowed, false);
      if (current.status === 'awaiting_approval') break;
      if (Date.now()-lastNotice > 10000) {
        console.log(JSON.stringify({stage:current.stage, time_s:current.time_s,
          detected:current.vision.detected}));
        lastNotice=Date.now();
      }
      await page.waitForTimeout(400);
    }
    assert.equal(current.status, 'awaiting_approval');
    assert.equal(current.vision.track_confirmed, true);
    const policy = current.environment.spawn_policy;
    const placement = current.environment.actual_spawn;
    assert.deepEqual(policy.random_axes, ['belt_y']);
    assert(Math.abs(placement.center_distance_from_left_end_m - policy.fixed_distance_from_left_end_m) < 1e-12);
    assert(Math.abs(placement.lateral_offset_m - policy.lateral_center_m) <= policy.lateral_half_range_m);
    assert.equal(current.vision.frame_capture_time_s, current.vision.observation.capture_time_s);
    await page.locator('#view-rgb').click();
    await page.waitForFunction(() => document.querySelector('#vision-frame').naturalWidth === 320 &&
      !document.querySelector('#approve-tracking').disabled && !document.querySelector('#approve-tracking').hidden);
    await page.locator('#view-algorithm').click();
    await page.waitForFunction(() => document.querySelector('#algorithm-empty').hidden);
    assert.match(await page.locator('#vision-detection').textContent(), /已检测.*已确认/);
    assert.match(await page.locator('#perception-gate').textContent(), /关闭/);
    await page.waitForTimeout(600);
    assert.equal((await state()).time_s, current.time_s, 'Awaiting approval freezes simulation time');
    await page.screenshot({path:path.join(out,'camera_confirmation.png'),fullPage:true});
    await page.locator('.vision-card').screenshot({path:path.join(out,'robot_camera_panel.png')});
    const cloud = await (await page.request.get(base+'/api/vision/algorithm')).json();
    assert.equal(cloud.available, true);
    assert.equal(cloud.object_ground_truth_consumed, false);
    assert.equal(cloud.surface_completion, false);
    assert.equal(cloud.sensor.profile, current.config.sensor_profile);
    assert.equal(cloud.capture_time_s, current.vision.observation.capture_time_s);
    assert.equal(cloud.observation.source, 'measured');
    assert(cloud.counts.target_points > 0);
    assert(cloud.counts.display_points <= 3000);
    assert.equal(cloud.observation.capture_time_s, cloud.capture_time_s);
    await page.locator('#algorithm-context').uncheck();
    await page.locator('#algorithm-fit').click();
    await page.locator('.vision-card').screenshot({path:path.join(out,'algorithm_target_points.png')});
    await page.locator('#view-rgb').click();
    assert.equal(await page.locator('#vision-frame').isVisible(), true);
    await page.locator('#view-algorithm').click();
    await page.setViewportSize({width:390, height:844});
    await page.waitForTimeout(300);
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await page.locator('.vision-card').screenshot({path:path.join(out,'algorithm_mobile.png')});
    fs.writeFileSync(path.join(out,'algorithm_view.json'), JSON.stringify(cloud,null,2));
    fs.writeFileSync(path.join(out,'state.json'),JSON.stringify(current,null,2));
    assert.deepEqual(errors, []);
    const result = {passed:true, page_errors:errors, state:current.status,
      time_s:current.time_s, second_step_approved:false, robot_camera_width:320,
      synchronized_frame_and_detection:true, same_frame_algorithm_cloud:true,
      target_points:cloud.counts.target_points, mobile_overflow:false,
      fixed_left_entry:true, random_axes:policy.random_axes,
      spawn_mode:current.config.spawn_mode, sensor_profile:current.config.sensor_profile};
    fs.writeFileSync(path.join(out,'acceptance.json'),JSON.stringify(result,null,2));
    console.log(JSON.stringify(result));
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode=1; });
