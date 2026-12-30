/* Two-entry UI acceptance: all requests intercepted, no camera/model/service. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require('../.tools/browser/node_modules/playwright-core');
const staticDir = path.resolve(__dirname, '../src/g1_move/static');
const svg = '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="480"><rect width="640" height="480" fill="#233b36"/><rect x="210" y="240" width="70" height="70" fill="#ef812e"/><text x="320" y="405" text-anchor="middle" fill="#fff" font-size="18">ISOLATED UI FIXTURE</text></svg>';
const sim = {
  status: 'ready', stage: 'natural', stage_label: '双臂自然下垂', time_s: 0,
  tracking_time_s: 0, cube_visible: false, playback: 'paused',
  config: {mode: 'coordinated', profile: 'geometric', motion_speed_scale: 5,
    grasp_tcp_height_m: .08, shoulder_gap_m: .25, column_raise_m: .15,
    belt_height_offset_m: .085, belt_speed_m_s: .15, direction: 1, lane_offset_m: 0,
    observation_side: 'left', automatic_spawn: true, arrival_delay_s: 12},
  camera: {azimuth: 135, elevation: -14, distance: 2.65, lookat: [.1, 0, .63]},
  summary: {}, comparison: {status: 'idle'}, collision: {passed: true},
  preparation: {progress: 0, target_reached: false, duration_s: 8.69, speed_scale: 5},
  approval: {required: true, pending: false, approved: false},
  vision: {status: 'searching', detected: false, track_confirmed: false},
  vision_render: {available: true}, environment: {spawned: false, clock_s: 0, entry_side: 'robot_left'},
  observation: {side: 'left', waist_target_rad: 0, ready: false},
  perception_gate: {motion_allowed: false, reason: 'preparation_not_complete'},
  diagnostics: {events: [], telemetry: []},
};

(async () => {
  const browser = await chromium.launch({executablePath: '/usr/bin/google-chrome', headless: true,
    args: ['--no-sandbox', '--disable-dev-shm-usage', '--disable-gpu']});
  const page = await browser.newPage({viewport: {width: 1440, height: 1100}});
  const posts = [], errors = [], cases = [];
  const layoutEvidence = {};
  const imageLayout = () => page.evaluate(() => {
    const camera = document.querySelector('.vision-frame-wrap').getBoundingClientRect();
    const scene = document.querySelector('#camera-viewport').getBoundingClientRect();
    return {camera: {top: camera.top, bottom: camera.bottom, width: camera.width},
      scene: {top: scene.top, bottom: scene.bottom, width: scene.width},
      overlap: Math.min(camera.bottom, scene.bottom) - Math.max(camera.top, scene.top)};
  });
  page.on('pageerror', error => errors.push(error.message));
  await page.route('**/*', async route => {
    const request = route.request(), url = new URL(request.url()), pathname = url.pathname;
    if (request.method() !== 'GET') posts.push({path: pathname, method: request.method()});
    const assets = {'/entry': 'workbench.html', '/simulation': 'conveyor.html', '/live': 'vision_live.html',
      '/conveyor.js': 'conveyor.js', '/conveyor.css': 'conveyor.css',
      '/vision_live.js': 'vision_live.js', '/vision_live.css': 'vision_live.css'};
    if (assets[pathname]) return route.fulfill({body: fs.readFileSync(path.join(staticDir, assets[pathname])),
      contentType: pathname.endsWith('.js') ? 'text/javascript' : pathname.endsWith('.css') ? 'text/css' : 'text/html'});
    if (['/frame.jpg', '/vision.jpg'].includes(pathname)) return route.fulfill({contentType: 'image/svg+xml', body: svg});
    if (pathname === '/api/bootstrap') return route.fulfill({json: {token: 'isolated-entry-token', state: sim}});
    if (pathname === '/api/state') return route.fulfill({json: sim});
    if (pathname === '/api/live/status') return route.fulfill({json: {state: 'stopped', csrf_token: 'isolated-entry-token',
      geometry_revision: 1, geometry_settings: {models: [], matching_enabled: false, boundary_enabled: false},
      last_result: null, metrics: {}, recordings: [], recording: null}});
    return route.fulfill({status: 404, json: {error: 'unexpected mocked request'}});
  });
  try {
    await page.goto('http://127.0.0.1:8775/entry');
    assert.equal(await page.locator('script').count(), 0);
    assert.equal(await page.locator('.entry-option.recommended h2').textContent(), '仿真验收');
    assert.equal(await page.getByRole('link', {name: '进入仿真验收 →'}).getAttribute('href'), '/simulation');
    assert.equal(await page.getByRole('link', {name: '进入真机视觉 →'}).getAttribute('href'), 'http://127.0.0.1:8773/live');
    assert.equal(posts.length, 0);
    await page.screenshot({path: '/tmp/vision-entry-desktop.png', fullPage: true});
    cases.push('entry page recommends simulation and navigation alone sends no commands');

    await page.getByRole('link', {name: '进入仿真验收 →'}).click();
    await page.waitForFunction(() => document.getElementById('connection').textContent === '本机连接');
    assert.equal(page.url(), 'http://127.0.0.1:8775/simulation');
    assert.equal(await page.locator('.mode-nav [aria-current="page"]').textContent(), '仿真验收');
    assert.equal(await page.locator('.mode-nav a').count(), 2);
    assert((await page.locator('#start').textContent()).includes('第一步'));
    assert((await page.locator('#approve-tracking').textContent()).includes('第二步'));
    assert.equal(await page.locator('#approve-tracking').isVisible(), false);
    assert.equal(await page.locator('.sequence-strip li').count(), 4); // Preserve detailed phase diagnostics.
    assert((await page.locator('.vision-card h2').textContent()).includes('仿真'));
    assert((await page.locator('#vision-frame').getAttribute('alt')).includes('MuJoCo'));
    assert.equal(await page.locator('.primary > .sequence-card + .viewport-card').count(), 1);
    assert.equal(await page.locator('.sidebar > .control-card + .vision-card + .settings-card').count(), 1);
    await page.waitForFunction(() => document.getElementById('vision-frame').naturalWidth === 640);
    layoutEvidence.desktopNatural = await imageLayout();
    assert(layoutEvidence.desktopNatural.overlap > 0, JSON.stringify(layoutEvidence.desktopNatural));
    assert(layoutEvidence.desktopNatural.camera.width > 250);
    assert.equal(posts.length, 0);
    await page.locator('.vision-card').screenshot({path: '/tmp/vision-entry-simulation-camera.png'});
    cases.push('simulation preserves two primary actions, phase diagnostics and adjacent labeled camera window');

    Object.assign(sim, {status: 'awaiting_approval', stage: 'awaiting_approval', time_s: 12.31,
      approval: {required: true, pending: true, approved: false},
      vision: {status: 'confirmed', detected: true, track_confirmed: true},
      environment: {spawned: true, clock_s: 12.31, entry_side: 'robot_left'},
      perception_gate: {motion_allowed: false, reason: 'camera_confirmed_awaiting_approval'}});
    await page.waitForFunction(() => !document.getElementById('approve-tracking').hidden);
    assert.equal(await page.locator('#approve-tracking').isDisabled(), false);
    assert.equal(await page.locator('#start').isDisabled(), true);
    assert.equal(posts.length, 0);
    layoutEvidence.desktopApproval = await imageLayout();
    assert(layoutEvidence.desktopApproval.overlap > 0, JSON.stringify(layoutEvidence.desktopApproval));
    await page.evaluate(() => window.scrollTo(0, 460));
    await page.screenshot({path: '/tmp/vision-entry-simulation-layout.png'});
    cases.push('second-step approval remains explicit and unchanged');

    await page.locator('.mode-nav').getByRole('link', {name: '真机视觉'}).click();
    await page.waitForFunction(() => document.getElementById('stateLabel').textContent === '观察已停止');
    assert.equal(page.url(), 'http://127.0.0.1:8773/live');
    assert.equal(await page.locator('.mode-nav [aria-current="page"]').textContent(), '真机视觉');
    assert.equal(await page.locator('.mode-nav').getByRole('link', {name: '仿真验收'}).getAttribute('href'), 'http://127.0.0.1:8775/simulation');
    assert((await page.locator('.intro').textContent()).includes('实体 D435'));
    assert.equal(posts.length, 0);
    cases.push('real-camera page has a distinct active entry, hardware requirement and no automatic capture');

    await page.setViewportSize({width: 390, height: 844});
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    await page.locator('.mode-nav').getByRole('link', {name: '仿真验收'}).click();
    await page.waitForFunction(() => document.getElementById('connection').textContent === '本机连接');
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    assert.equal(await page.locator('.mode-nav a').count(), 2);
    assert.equal(await page.locator('#approve-tracking').isVisible(), true);
    assert.equal(await page.locator('#approve-tracking').isDisabled(), false);
    layoutEvidence.mobile = await page.evaluate(() => {
      const selectors = ['.sequence-card', '.control-card', '.vision-card', '.viewport-card', '.settings-card'];
      return {scrollWidth: document.documentElement.scrollWidth, innerWidth,
        cards: selectors.map(selector => {
          const bounds = document.querySelector(selector).getBoundingClientRect();
          return {selector, top: bounds.top, bottom: bounds.bottom, width: bounds.width};
        })};
    });
    for (let i = 1; i < layoutEvidence.mobile.cards.length; i++)
      assert(layoutEvidence.mobile.cards[i].top >= layoutEvidence.mobile.cards[i - 1].bottom);
    await page.locator('.vision-card').screenshot({path: '/tmp/vision-entry-simulation-camera-mobile.png'});
    await page.goto('http://127.0.0.1:8775/entry');
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    assert.equal(await page.locator('.entry-option.recommended .local-tag').isVisible(), true);
    await page.screenshot({path: '/tmp/vision-entry-mobile.png', fullPage: true});
    assert.deepEqual(posts, []); assert.deepEqual(errors, []);
    cases.push('all three pages remain usable at 390px; entry switching sends zero automatic POSTs');
    console.log(JSON.stringify({passed: cases.length, cases, real_service_connections: 0, layoutEvidence,
      screenshots: ['/tmp/vision-entry-desktop.png', '/tmp/vision-entry-simulation-camera.png',
        '/tmp/vision-entry-simulation-layout.png', '/tmp/vision-entry-simulation-camera-mobile.png',
        '/tmp/vision-entry-mobile.png']}, null, 2));
  } finally {await browser.close();}
})().catch(error => {console.error(error); process.exitCode = 1;});
