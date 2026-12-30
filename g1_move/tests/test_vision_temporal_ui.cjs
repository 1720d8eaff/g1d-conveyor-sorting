/* Isolated browser checks: every URL is mocked; no camera or live service. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require('../.tools/browser/node_modules/playwright-core');
const staticDir = path.resolve(__dirname, '../src/g1_move/static');
const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
const svg = '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="480"><rect width="640" height="480" fill="#dfe7dc"/></svg>';

function snapshot(options = {}) {
  const frame = {
    sample_id: options.sample || 'temporal:1', source_session: 'temporal',
    image_url: '/api/live/image?id=' + (options.sample || 'temporal:1'),
    received_age_s: options.age ?? .05,
    // Deliberately unrelated clocks: the UI must never subtract these from performance.now().
    timestamp_s: 1_800_000_000, source_timestamp_s: -8_000_000,
    width: 640, height: 480, processing_ms: 20, geometry_revision: 1,
    localizations: [{id: 'cube', track_id: 'object_1', state: options.trackState || 'observed',
      measurement_source: options.measurementSource || 'geometry',
      center_camera_m: options.nullCenter ? null : [.123, .045, .5],
      pixel_center: [320, 240], point_count: 100,
      prediction: {state: 'available', position_camera_m: [9, 8, 7], measurement_source: 'prediction', execution_allowed: false}}],
    geometry: {points: [], colors: [], boxes: [], clusters: []}, visual_blockers: [], diagnostics: {},
  };
  if (!options.legacy) frame.freshness = {
    state: options.freshnessState || 'fresh', receive_age_s: options.freshnessAge ?? options.age ?? .05,
    max_age_s: options.maxAge ?? 1, current_observation_valid: options.backendValid ?? true,
    total_age_known: false, source_age_s: null, reason: 'isolated_test',
  };
  if (options.capturePrediction) {
    frame.timing = {capture_timestamp_s: 10};
    frame.localizations[0].capture_prediction = {
      state: 'available', position_camera_m: [.456, .067, .5], measurement_source: 'prediction',
      time_basis: 'current_frame_capture_time', target_timestamp_s: options.predictionTimestamp ?? 10,
      horizon_s: 1.8, model_position_radius_99_m: .02, execution_allowed: false,
    };
  }
  return {state: 'running', csrf_token: 'isolated-token', geometry_revision: 1,
    geometry_settings: {schema_version: 1, matching_enabled: false, boundary_enabled: false, models: []},
    metrics: {capture_fps: 15, processing_fps: 5}, recordings: [], recording: null, last_result: frame};
}

async function fixture(browser, plans, options = {}) {
  const page = await browser.newPage({viewport: {width: 1200, height: 900}});
  const f = {page, requests: 0, completed: 0, errors: [], mutations: []};
  if (options.jsonDelayMs) await page.addInitScript(delay => {
    const originalFetch = window.fetch;
    window.fetch = async (...args) => {
      const response = await originalFetch(...args);
      if (String(args[0]).includes('/api/live/status')) {
        const originalJson = response.json.bind(response);
        response.json = async () => {
          const value = await originalJson();
          await new Promise(resolve => setTimeout(resolve, delay));
          return value;
        };
      }
      return response;
    };
  }, options.jsonDelayMs);
  page.on('pageerror', error => f.errors.push(error.message));
  await page.route('**/*', async route => {
    const request = route.request(), pathname = new URL(request.url()).pathname;
    const assets = {'/live': 'vision_live.html', '/vision_live.js': 'vision_live.js', '/vision_live.css': 'vision_live.css'};
    if (assets[pathname]) return route.fulfill({body: fs.readFileSync(path.join(staticDir, assets[pathname])),
      contentType: pathname.endsWith('.js') ? 'text/javascript' : pathname.endsWith('.css') ? 'text/css' : 'text/html'});
    if (request.method() !== 'GET') f.mutations.push(pathname);
    if (pathname === '/api/live/image') return route.fulfill({contentType: 'image/svg+xml', body: svg});
    if (pathname === '/api/live/status') {
      const plan = plans[Math.min(f.requests++, plans.length - 1)], state = snapshot(plan);
      // Build the snapshot before delaying its delivery, reproducing a stalled response.
      if (plan.delay) await pause(plan.delay);
      if (page.isClosed()) return;
      await route.fulfill({json: state}); f.completed++;
      return;
    }
    return route.fulfill({status: 404, json: {error: 'unexpected isolated URL'}});
  });
  await page.goto('http://isolated-vision-temporal.test/live');
  await page.waitForFunction(() => S.shown !== null);
  return f;
}

async function readings(f) {
  return f.page.evaluate(() => ({fresh: fresh(), age: age(), usable: usable(localizations()[0]),
    text: document.getElementById('positionRows').textContent,
    sample: S.shown.result.sample_id, backend: S.shown.result.freshness || null}));
}

(async () => {
  const browser = await chromium.launch({executablePath: '/usr/bin/google-chrome', headless: true,
    args: ['--no-sandbox', '--disable-dev-shm-usage', '--disable-gpu']});
  const passed = [];
  const check = async (name, plans, verify, options) => {
    const f = await fixture(browser, plans, options);
    try {await verify(f); assert.deepEqual(f.errors, []); assert.deepEqual(f.mutations, []); passed.push(name);}
    finally {await f.page.close();}
  };
  try {
    await check('normal observation stays usable without mixing source/server/browser clocks', [{}], async f => {
      const value = await readings(f);
      assert(value.fresh && value.usable); assert(value.age >= .05 && value.age < 1);
      assert(value.text.includes('123.0')); assert(!value.text.includes('9000.0'));
    });
    await check('new snapshot delayed in transit is already expired on first display', [{delay: 1150}], async f => {
      const value = await readings(f);
      assert(value.age >= 1.15); assert(!value.fresh && !value.usable);
      assert(value.text.includes('过期 / 历史')); assert(!value.text.includes('123.0'));
    });
    await check('response JSON completion time is also charged to frame age', [{}], async f => {
      const value = await readings(f); assert(value.age >= 1.15); assert(!value.usable);
    }, {jsonDelayMs: 1150});
    await check('freshness.receive_age_s is conservatively combined with legacy age', [{age: .02, freshnessAge: 1.2}], async f => {
      const value = await readings(f); assert(value.age >= 1.2); assert(!value.usable);
    });
    for (const state of ['stale', 'unavailable']) {
      await check(`backend ${state} veto cannot be undone by a short local age`, [{freshnessState: state, backendValid: false, nullCenter: true}], async f => {
        const value = await readings(f); assert(value.age < 1); assert(!value.fresh && !value.usable);
        assert(!value.text.includes('123.0')); assert(!value.text.includes('9000.0'));
      });
    }
    await check('explicit backend observation denial wins even if state says fresh', [{backendValid: false}], async f => {
      assert(!(await readings(f)).usable);
    });
    await check('backend may shorten the existing one-second limit', [{age: .3, maxAge: .2}], async f => {
      assert(!(await readings(f)).usable);
    });
    await check('backend cannot extend the existing one-second limit', [{age: 1.1, maxAge: 3}], async f => {
      assert(!(await readings(f)).usable);
    });
    await check('same-frame responses cannot reset its age or resurrect expired coordinates', [{}, {delay: 1150}, {}], async f => {
      await f.page.waitForFunction(() => age() > 1.1);
      assert(!(await readings(f)).usable);
      while (f.completed < 3) await pause(25);
      await f.page.waitForFunction(() => !pollPending);
      const value = await readings(f); assert(value.age > 1.1); assert(!value.usable);
      assert(!value.text.includes('123.0'));
    });
    await check('backend retraction replaces same-frame metadata and stays rejected', [{}, {freshnessState: 'stale', backendValid: false, nullCenter: true}, {}], async f => {
      await f.page.waitForFunction(() => S.shown.backendRejected === true);
      while (f.completed < 3) await pause(25);
      const value = await readings(f); assert(!value.usable); assert(!value.text.includes('123.0'));
    });
    await check('legacy payloads retain age gating', [{legacy: true}], async f => {
      assert((await readings(f)).usable);
    });
    for (const plan of [{trackState: 'missing'}, {measurementSource: 'prediction'}]) {
      await check('missing/predicted coordinates never become current measured positions ' + JSON.stringify(plan), [plan], async f => {
        const value = await readings(f); assert(value.fresh); assert(!value.usable);
        assert(!value.text.includes('123.0')); assert(!value.text.includes('9000.0'));
      });
    }
    await check('reflection prediction is separate from unavailable measured XYZ',
      [{trackState: 'missing', nullCenter: true, capturePrediction: true}], async f => {
        const value = await readings(f);
        assert(value.fresh && !value.usable);
        assert(value.text.includes('预测 456.0 / 67.0 / 500.0 mm'));
        assert(value.text.includes('失测 1.80 s'));
        assert(value.text.includes('模型误差半径 20.0 mm'));
        assert(!value.text.includes('9000.0'));
        const cells = await f.page.locator('#positionRows tr:first-child td').allTextContents();
        assert.deepEqual(cells.slice(2, 5), ['—', '—', '—']);
        await f.page.waitForFunction(() => age() > 1.1);
        const expired = await readings(f);
        assert(!expired.fresh && !expired.text.includes('预测 456.0'));
      });
    await check('capture prediction from a different source timestamp stays hidden',
      [{trackState: 'missing', nullCenter: true, capturePrediction: true, predictionTimestamp: 9.9}], async f => {
        assert(!(await readings(f)).text.includes('预测 456.0'));
      });
    console.log(JSON.stringify({passed: passed.length, cases: passed, real_service_connections: 0}, null, 2));
  } finally {await browser.close();}
})().catch(error => {console.error(error); process.exitCode = 1;});
