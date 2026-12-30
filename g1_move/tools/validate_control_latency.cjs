/* Browser-only fake board: every request is intercepted; no robot/service access. */
const fs = require('fs'), path = require('path'), assert = require('assert/strict');
const {chromium} = require('../.tools/browser/node_modules/playwright-core');
const staticRoot = path.resolve(__dirname, '../src/g1_move/static');
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
const deferred = () => { let resolve; const promise = new Promise(r => resolve = r); return {promise, resolve}; };
const png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jCkQAAAAASUVORK5CYII=', 'base64');
const clone = value => JSON.parse(JSON.stringify(value));
async function fixture(browser, hooks = {}) {
  const context = await browser.newContext({viewport: {width: 1500, height: 1080}});
  const axis = {name: 'torso_Joint', label: '测试腰部', group: 'body', unit: 'rad', min: -.3, max: .3, velocity: .075, home: 0};
  const state = {mode: 'hardware', hardware_enabled: true, backend_state: 'ARMED', hardware_ready: true, feedback_fresh: true,
    holding: true, control_released: false, measured_stopped: true, lowstate_age: .002, sample_monotonic: 1,
    axes: [axis], status: 'locked', reason: '隔离假板端', epoch: 0, owner: null, lease: null,
    positions: {torso_Joint: 0}, commanded_positions: {torso_Joint: 0}, render: {available: true, age_s: 0, error: null}};
  const requests = [], forbidden = []; let lastSeq = 0;
  function sampled() { state.sample_monotonic += .001; return clone(state); }
  await context.route('**/*', async route => {
    const url = new URL(route.request().url());
    if (url.hostname !== 'latency-audit.invalid') { forbidden.push(String(url)); return route.abort('blockedbyclient'); }
    if (url.pathname === '/api/bootstrap') return route.fulfill({json: {token: 'fake-test-token', axes: [axis], state: sampled(), model: {}}});
    if (url.pathname === '/api/state') {
      const response = sampled(); if (hooks.state) await hooks.state(response, state);
      return route.fulfill({json: response});
    }
    if (url.pathname === '/frame.jpg') return route.fulfill({contentType: 'image/png', body: png});
    if (url.pathname === '/api/command') {
      const p = route.request().postDataJSON(); requests.push({at: Date.now(), ...p});
      if (hooks.before) await hooks.before(p, state);
      let error = null;
      if (p.action === 'stop') Object.assign(state, {owner: null, lease: null, epoch: state.epoch + 1, status: 'locked'});
      else if (p.action === 'enable') {
        if (state.owner || p.epoch !== state.epoch) error = '控制权已失效';
        else { Object.assign(state, {owner: p.client_id, lease: 'fake-lease', epoch: state.epoch + 1, status: 'ready'}); lastSeq = 0; }
      } else if (p.client_id !== state.owner || p.lease !== state.lease || p.epoch !== state.epoch) error = '控制权已失效';
      else if (p.seq <= lastSeq) error = '过期或乱序命令已拒绝';
      else {
        lastSeq = p.seq;
        if (p.action === 'jog' || p.action === 'home') state.status = p.action === 'jog' ? 'jogging' : 'homing';
        if (p.action === 'halt') state.status = 'ready';
      }
      const response = error ? {error, state: sampled()} : sampled();
      if (hooks.after) await hooks.after(p, response, state);
      return route.fulfill({status: error ? 400 : 200, json: response});
    }
    const filename = url.pathname === '/' ? 'control.html' : url.pathname.slice(1);
    if (!['control.html', 'control.js', 'control.css'].includes(filename)) { forbidden.push(String(url)); return route.abort('blockedbyclient'); }
    return route.fulfill({contentType: filename.endsWith('html') ? 'text/html' : filename.endsWith('js') ? 'application/javascript' : 'text/css', body: fs.readFileSync(path.join(staticRoot, filename))});
  });
  const page = await context.newPage(); await page.goto('http://latency-audit.invalid/');
  await page.waitForFunction(() => !document.querySelector('#enableButton').disabled);
  await page.click('#enableButton');
  await page.waitForFunction(() => !document.querySelector('#jogPlus').disabled);
  async function press() { const b = await page.locator('#jogPlus').boundingBox(); await page.mouse.move(b.x + b.width / 2, b.y + b.height / 2); const at = Date.now(); await page.mouse.down(); return at; }
  return {page, context, state, requests, press, close: async () => { await context.close(); assert.deepEqual(forbidden, [], 'all traffic must stay in the fake router'); }};
}
(async () => {
  const browser = await chromium.launch({executablePath: '/usr/bin/google-chrome', headless: true, args: ['--no-sandbox', '--disable-gpu']});
  const results = [];
  const only = process.argv[2];
  async function test(name, fn) { if (only && !name.includes(only)) return; try { const detail = await fn(); results.push({name, passed: true, ...detail}); } catch (error) { results.push({name, passed: false, error: String(error)}); } }
  await test('first motion bypasses delayed heartbeat reply', async () => {
    const heartbeat = deferred(), jog = deferred(); let first = true;
    const f = await fixture(browser, {after: async p => { if (p.action === 'heartbeat' && first) { first = false; heartbeat.resolve(); await wait(250); } if (p.action === 'jog') jog.resolve(Date.now()); }});
    try { await heartbeat.promise; const at = await f.press(); const latency = (await jog.promise) - at; await f.page.mouse.up(); assert.ok(latency < 100, `first jog waited ${latency} ms for heartbeat reply`); return {input_to_request_ms: latency, injected_heartbeat_delay_ms: 250}; } finally { await f.close(); }
  });
  await test('late rejected heartbeat cannot stop new motion', async () => {
    const heartbeat = deferred(), rejected = deferred(); let first = true;
    const f = await fixture(browser, {before: async p => { if (p.action === 'heartbeat' && first) { first = false; heartbeat.resolve(); await wait(250); } }, after: async (p, response) => { if (p.action === 'heartbeat' && response.error) rejected.resolve(); }});
    try { await heartbeat.promise; await f.press(); await Promise.race([rejected.promise, wait(1000).then(() => { throw new Error('old heartbeat was not overtaken'); })]); await wait(80); assert.equal(f.state.status, 'jogging'); assert.equal(f.requests.filter(p => p.action === 'stop').length, 0); await f.page.mouse.up(); } finally { await f.close(); }
  });
  await test('rejected old operator cannot stop a newer owner', async () => {
    const heartbeat = deferred(), release = deferred(); let first = true, frozen = null;
    const f = await fixture(browser, {state: async response => { if (frozen) Object.assign(response, clone(frozen)); }, before: async p => { if (p.action === 'heartbeat' && first) { first = false; heartbeat.resolve(); await release.promise; } }});
    try {
      await heartbeat.promise; frozen = clone(f.state);
      Object.assign(f.state, {owner: 'new-operator', lease: 'new-lease', epoch: f.state.epoch + 2, status: 'ready'});
      release.resolve(); await wait(150);
      assert.equal(f.state.owner, 'new-operator');
      assert.equal(f.requests.filter(p => p.action === 'stop').length, 0, 'old operator stopped the newer owner');
      assert.equal(await f.page.locator('#jogPlus').isDisabled(), true);
    } finally { release.resolve(); await f.close(); }
  });
  for (const action of ['release', 'stop']) await test(`${action} bypasses delayed motion reply and late reply stays inactive`, async () => {
    const accepted = deferred(); let first = true;
    const f = await fixture(browser, {after: async p => { if (p.action === 'jog' && first) { first = false; accepted.resolve(); await wait(300); } }});
    try { await f.press(); await accepted.promise; const at = Date.now(); if (action === 'release') await f.page.mouse.up(); else await f.page.keyboard.press('Escape'); await wait(70); const intent = f.requests.find(p => p.action === (action === 'release' ? 'halt' : 'stop')); assert.ok(intent && intent.at - at < 100, 'urgent action waited for jog reply'); await wait(340); assert.equal(f.state.status, action === 'release' ? 'ready' : 'locked'); assert.equal(f.requests.filter(p => p.action === 'jog').length, 1, 'late reply restarted input'); return {urgent_request_ms: intent.at - at}; } finally { await f.close(); }
  });
  await test('older hardware state cannot overwrite newer command feedback', async () => {
    const oldRead = deferred(), releaseRead = deferred(); let capture = false;
    const f = await fixture(browser, {state: async response => { if (capture) { capture = false; oldRead.resolve(response); await releaseRead.promise; } }, after: async (p, response, state) => { if (p.action === 'jog') { state.positions.torso_Joint = response.positions.torso_Joint = .2; state.commanded_positions.torso_Joint = response.commanded_positions.torso_Joint = .2; } }});
    try { capture = true; await oldRead.promise; await f.press(); await f.page.waitForFunction(() => document.querySelector('#selectedValue').textContent.startsWith('11.5')); releaseRead.resolve(); await wait(30); assert.ok((await f.page.locator('#selectedValue').textContent()).startsWith('11.5'), 'late GET rolled position back'); await f.page.mouse.up(); } finally { releaseRead.resolve(); await f.close(); }
  });
  await test('target travel limit is reported without claiming measured arrival', async () => {
    const f = await fixture(browser, {after: async (p, response, state) => { if (p.action === 'jog') { state.commanded_positions.torso_Joint = response.commanded_positions.torso_Joint = .3; } }});
    try { await f.press(); await wait(70); const detail = await f.page.locator('#statusDetail').textContent(); assert.match(detail, /当前行程边界/); assert.match(detail, /目标/); assert.equal(f.state.positions.torso_Joint, 0); await f.page.mouse.up(); } finally { await f.close(); }
  });
  await test('latched fault details survive settling and release without automatic ARM', async () => {
    const f = await fixture(browser);
    try {
      Object.assign(f.state, {owner: null, lease: null, epoch: f.state.epoch + 1, status: 'locked', backend_state: 'RECOVERY_REQUIRED', hardware_ready: false,
        last_fault: {id: 'isolated-fault', kind: 'tracking_error', captured_at_utc: '2026-10-19T03:20:00+00:00', joint: 'torso_Joint',
          q_rad: .48, commanded_q_rad: .64, error_rad: .16, threshold_rad: .15, persistence: {status: 'saved'}}});
      await f.page.waitForFunction(() => document.querySelector('#faultDetail')?.textContent.includes('36.7°'));
      const detail = await f.page.locator('#faultDetail').textContent();
      assert.match(detail, /测试腰部/); assert.match(detail, /27.5°/); assert.match(detail, /9.2°/); assert.match(detail, /8.6°/); assert.match(detail, /已保存/);
      await f.page.screenshot({path: path.resolve(__dirname, '../runs/shoulder_fault_ui.png'), fullPage: true});
      Object.assign(f.state, {backend_state: 'DISARMED', control_released: true, holding: false, reason: '已释放'});
      f.state.positions.torso_Joint = .64;
      await f.page.waitForFunction(() => document.querySelector('#releaseState').textContent === '已释放控制');
      assert.equal(await f.page.locator('#faultDetail').textContent(), detail, 'settling or DISARM overwrote first fault');
      assert.equal(f.requests.filter(p => p.action === 'arm').length, 0);
      f.state.last_fault.persistence = {status: 'error', error: 'disk unavailable'};
      await f.page.waitForFunction(() => document.querySelector('#faultDetail').textContent.includes('保存失败'));
      assert.doesNotMatch(await f.page.locator('#faultDetail').textContent(), /已保存/);
    } finally { await f.close(); }
  });
  await browser.close();
  const report = {scope: 'isolated browser fake routes; no real robot or live service requests', results};
  if (!results.length) throw new Error('No matching isolated test');
  fs.writeFileSync(path.resolve(__dirname, only ? '../runs/control_latency_selected_acceptance.json' : '../runs/control_latency_acceptance.json'), JSON.stringify(report, null, 2) + '\n');
  console.log(JSON.stringify(report, null, 2)); if (results.some(result => !result.passed)) process.exitCode = 1;
})().catch(error => { console.error(error); process.exit(1); });
