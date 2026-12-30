/* Independent waist limit display; all requests intercepted, no live service. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require('../.tools/browser/node_modules/playwright-core');
const staticDir = path.resolve(__dirname, '../src/g1_move/static');
const state = {status: 'ready', stage: 'natural', time_s: 0, tracking_time_s: 0, playback: 'paused',
  config: {mode: 'coordinated', profile: 'geometric', motion_speed_scale: 5, grasp_tcp_height_m: .08,
    shoulder_gap_m: .25, column_raise_m: .15, belt_height_offset_m: .085, belt_speed_m_s: .15,
    direction: 1, lane_offset_m: 0, observation_side: 'left', automatic_spawn: true, arrival_delay_s: 12,
    occlusion_prediction_max_s: 20},
  limits: {}, camera: {azimuth: 135, elevation: -14, distance: 2.65, lookat: [.1, 0, .63]},
  summary: {}, comparison: {status: 'idle'}, collision: {passed: true},
  preparation: {progress: 0, target_reached: false, duration_s: 8.69, speed_scale: 5},
  approval: {required: true, pending: false, approved: false},
  vision: {status: 'not_detected', detected: false, track_confirmed: false}, vision_render: {available: false},
  perception_gate: {motion_allowed: false, reason: 'preparation_not_complete'},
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
      body: '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="480"/>'});
    if (pathname === '/api/bootstrap') return route.fulfill({json: {token: 'waist-ui-test', state}});
    if (pathname === '/api/state') return route.fulfill({json: state});
    if (request.method() === 'POST') posts.push(request.postDataJSON());
    if (pathname === '/api/command') {
      const payload = request.postDataJSON();
      assert.equal(payload.action, 'configure');
      // Mirror the runtime's existing current-config merge, including keys absent from the form.
      state.config = {...state.config, ...payload.config};
      state.limits = {};
      state.stage = 'natural';
      state.approval = {required: true, pending: false, approved: false};
      return route.fulfill({json: state});
    }
    return route.fulfill({status: 404, json: {error: 'Unexpected isolated request'}});
  });
  let tick = 0;
  const present = async patch => {
    Object.assign(state, patch, {time_s: ++tick});
    await page.waitForFunction(time => document.getElementById('time-label').textContent === `t = ${time.toFixed(2)} s`, tick);
  };
  const labels = () => page.locator('#motion_speed_scale option').allTextContents();
  try {
    await page.goto('http://conveyor-waist-speed.test/simulation');
    await page.waitForFunction(() => document.getElementById('connection').textContent === '本机连接');
    assert.deepEqual(await labels(), [
      '档位 1 · 臂 0.150 / 腰 0.075 rad/s', '档位 3 · 臂 0.450 / 腰 0.225 rad/s',
      '档位 5 · 臂 0.750 / 腰 0.375 rad/s']);
    assert((await page.locator('#motion-speed-applied').textContent()).includes('臂 0.750 / 腰 0.375 rad/s · 腰部单独 1×'));
    assert.equal(await page.locator('[name="waist_speed_scale"]').count(), 0);
    assert.equal(posts.length, 0);
    cases.push('legacy missing waist multiplier defaults to one without an extra control');

    await present({config: {...state.config, waist_speed_scale: 2}, stage: 'orienting'});
    assert.deepEqual(await labels(), [
      '档位 1 · 臂 0.150 / 腰 0.150 rad/s', '档位 3 · 臂 0.450 / 腰 0.450 rad/s',
      '档位 5 · 臂 0.750 / 腰 0.750 rad/s']);
    assert((await page.locator('#motion-speed-applied').textContent()).includes('臂 0.750 / 腰 0.750 rad/s · 腰部单独 2×'));
    assert((await page.locator('#motion-speed-stage').textContent()).includes('腰部限速 0.750 rad/s'));
    assert((await page.locator('#playback-speed-note').textContent()).includes('第一步播放 5×；等待来料与第二步播放 1×'));
    assert.equal(posts.length, 0);
    cases.push('waist-only 2x updates every tier and fallback while arm caps and playback stay unchanged');

    await present({limits: {arm_speed_rad_s: .63, waist_speed_rad_s: .61, observation_waist_speed_rad_s: .47}});
    assert((await page.locator('#motion-speed-applied').textContent()).includes('臂 0.630 / 腰 0.610 rad/s'));
    assert((await page.locator('#motion-speed-stage').textContent()).includes('腰部限速 0.470 rad/s'));
    cases.push('explicit backend limits take precedence over calculated fallback values');

    const applied = await page.locator('#motion-speed-applied').textContent();
    await page.locator('#motion_speed_scale').selectOption('3');
    await page.locator('#belt_height_offset_m').fill('0.06');
    await page.waitForResponse(response => new URL(response.url()).pathname === '/api/state');
    assert.equal(await page.locator('#motion-speed-applied').textContent(), applied);
    assert.equal(posts.length, 0);
    const response = page.waitForResponse(response => new URL(response.url()).pathname === '/api/command');
    await page.locator('#config-form button[type=submit]').click(); await response;
    await page.waitForFunction(() => document.getElementById('motion-speed-applied').textContent.includes('档位 3'));
    assert.equal(posts.length, 1);
    assert.equal(posts[0].config.motion_speed_scale, 3);
    assert.equal(posts[0].config.belt_height_offset_m, .06);
    assert.equal(Object.hasOwn(posts[0].config, 'waist_speed_scale'), false);
    assert.equal(state.config.waist_speed_scale, 2);
    assert((await page.locator('#motion-speed-applied').textContent()).includes('臂 0.450 / 腰 0.450 rad/s · 腰部单独 2×'));
    assert((await page.locator('#motion-speed-note').textContent()).includes('动画播放独立为第一步 5×、第二步 1×'));
    cases.push('editing other settings preserves server-owned waist 2x through the current-config merge');

    await present({config: {...state.config, waist_speed_scale: 1}});
    assert((await page.locator('#motion-speed-applied').textContent()).includes('臂 0.450 / 腰 0.225 rad/s · 腰部单独 1×'));
    assert.equal((await labels())[2], '档位 5 · 臂 0.750 / 腰 0.375 rad/s');
    await page.setViewportSize({width: 390, height: 844});
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    assert.equal(posts.length, 1);
    assert.deepEqual(errors, []);
    cases.push('later returned config refreshes labels and the 390px layout remains contained');
    console.log(JSON.stringify({passed: cases.length, cases, real_service_connections: 0,
      commands: posts.map(row => row.action)}, null, 2));
  } finally {await browser.close();}
})().catch(error => {console.error(error); process.exitCode = 1;});
