// Run against the local deployment server. Onsite form checks use a disposable root.
const { chromium } = require('../.tools/browser/node_modules/playwright-core');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { spawn } = require('node:child_process');
const ROOT = path.resolve(__dirname, '..');
const URL = process.env.DEPLOYMENT_TEST_URL || 'http://127.0.0.1:8772';
const OUT = path.join(ROOT, 'runs/deployment_ui_verification');
fs.mkdirSync(OUT, { recursive: true });
const checks = [], pageErrors = [];
let browser, sandboxServer;
const scratch = fs.mkdtempSync(path.join(os.tmpdir(), 'g1-deployment-ui-'));
const configBefore = new Map(fs.readdirSync(path.join(ROOT, 'config')).filter(f => f.endsWith('.json')).map(f => [f, fs.readFileSync(path.join(ROOT, 'config', f))]));
const done = label => { checks.push(label); process.stdout.write('PASS ' + label + '\n'); };
const select = (page, stage) => page.locator(`#stageList [data-stage-id="${stage}"]`).click();
async function action(page, id) {
  const response = page.waitForResponse(r => r.url().endsWith('/api/deployment/action') && r.request().method() === 'POST');
  await page.locator(`.operation-form[data-action-id="${id}"] button[type="submit"]`).click();
  const result = await response;
  assert.equal(result.status(), 200);
  const data = await result.json();
  await page.waitForFunction(id => document.querySelector('#operationFeedback pre')?.textContent && !document.querySelector(`.operation-form[data-action-id="${id}"] button[type="submit"]`)?.disabled, id);
  return data;
}
async function newPage() {
  const page = await browser.newPage({ viewport: { width: 1440, height: 1050 }, locale: 'zh-CN' });
  page.on('pageerror', error => pageErrors.push(error.message));
  await page.route('**/*', route => /^http:\/\/(127\.0\.0\.1|localhost):/.test(route.request().url()) ? route.continue() : route.abort());
  return page;
}
async function waitServer(url) {
  for (let i = 0; i < 100; i++) {
    try { if ((await fetch(url + '/api/deployment')).ok) return; } catch {}
    await new Promise(resolve => setTimeout(resolve, 100));
  }
  throw Error('isolated deployment server did not start');
}
(async () => {
  browser = await chromium.launch({ executablePath: '/usr/bin/google-chrome', headless: true, args: ['--no-sandbox', '--disable-dev-shm-usage'] });
  const page = await newPage();
  await page.goto(URL);
  await page.waitForSelector('#stageList [data-stage-id="software"]');
  const original = await (await fetch(URL + '/api/deployment')).json();
  assert.equal(original.stages.length, 10);
  assert.equal(original.execution_allowed, false);
  assert.equal(await page.locator('#recordSubmit').isDisabled(), !original.session);
  done('ten modules load with truthful offline / onsite progress');
  await page.screenshot({ path: path.join(OUT, 'overview.png'), fullPage: false });

  await select(page, 'software');
  const constraint = await action(page, 'inspect_constraints');
  assert.equal(constraint.status, 'needs_review');
  assert.match(await page.locator('#operationFeedback').innerText(), /0\.078/);
  assert.match(await page.locator('#operationFeedback').innerText(), /0\.07/);
  assert.equal(await page.locator('#operationFeedback .constraint-failed').count(), 1);
  await page.locator('#operationFeedback').screenshot({ path: path.join(OUT, 'constraint-conflict.png') });
  done('actual configuration coverage mismatch and source are displayed');
  const replay = await action(page, 'task_replay');
  assert.equal(replay.status, 'completed_simulated');
  assert.equal((await (await fetch(URL + '/api/deployment')).json()).summary.complete, original.summary.complete);
  done('real SortingTask replay succeeds without passing an onsite stage');

  await select(page, 'safety_stop');
  const monitor = await action(page, 'monitor_replay');
  assert.equal(monitor.status, 'replan_required');
  assert.match(await page.locator('#operationFeedback').innerText(), /需要重新规划/);
  done('scene-change replay reports replan required rather than a successful deployment');
  await select(page, 'hand_camera_calibration');
  const snapshotForm = page.locator('.operation-form[data-action-id="inspect_snapshot"]');
  assert.equal(await snapshotForm.locator('input[type="file"]').count(), 0);
  await snapshotForm.locator('[name="input_path"]').fill('runs/field_preparation_20261024/historical_rgbd');
  const snapshotReview = await action(page, 'inspect_snapshot');
  assert.equal(snapshotReview.result.input_valid, true);
  assert.equal(snapshotReview.result.identity.serial_match, true);
  assert.equal(snapshotReview.result.capture.fresh_capture_verified, false);
  assert.equal(snapshotReview.result.deployment_pass, false);
  assert(snapshotReview.result.issues.some(issue => issue.code === 'tcp_missing'));
  assert.match(await page.locator('#operationFeedback').innerText(), /T_grasp_tcp/);
  assert.match(await page.locator('#operationFeedback').innerText(), /历史照片不能代替当天观测/);
  await page.locator('#operationFeedback').screenshot({ path: path.join(OUT, 'snapshot-preflight.png') });
  done('real saved D435 snapshot is inspected with historical provenance and missing TCP visible');
  const tcp = await action(page, 'fit_tcp');
  assert.equal(tcp.result.kind, 'tcp_calibration_candidate');
  assert.equal(tcp.result.holdout.count, 1);
  const hand = await action(page, 'fit_hand');
  assert.equal(hand.result.kind, 'hand_profile_candidate');
  const geometry = await action(page, 'check_hand');
  assert.equal(geometry.status, 'blocked');
  assert.equal(geometry.result.collision_count, 3);
  assert.match(await page.locator('#operationFeedback').innerText(), /palm_and_thumb_envelope/);
  await page.locator('#operationFeedback').screenshot({ path: path.join(OUT, 'hand-collision.png') });
  done('TCP and hand fits run; geometry shows colliding component and obstacle');

  await select(page, 'scene_payload_registration');
  await page.locator('.operation-form[data-action-id="diagnose_report"] [name="input_path"]').fill('runs/field_preparation_20261024/snapshot_preflight_pipeline/prepared/scene_report.json');
  const sceneReview = await action(page, 'diagnose_report');
  assert.equal(sceneReview.result.status, 'blocked');
  assert.equal(sceneReview.result.metrics.eligible_support_planes, 8);
  assert.match(await page.locator('#operationFeedback').innerText(), /选择有歧义/);
  assert.match(await page.locator('#operationFeedback').innerText(), /面内平移/);
  done('real Open3D report exposes ambiguous support planes and incomplete table registration');
  await select(page, 'feedback_precision');
  await page.locator('.operation-form[data-action-id="diagnose_report"] [name="input_path"]').fill('runs/shoulder_held_passive_20261019_01.analysis.json');
  const shoulderReview = await action(page, 'diagnose_report');
  assert.equal(shoulderReview.result.status, 'blocked');
  assert.equal(shoulderReview.result.metrics.stationary_hold_count, 0);
  assert.match(await page.locator('#operationFeedback').innerText(), /不是硬件保护限值/);
  assert.match(await page.locator('#operationFeedback').innerText(), /命令记录数/);
  await page.locator('#operationFeedback').screenshot({ path: path.join(OUT, 'shoulder-analysis.png') });
  done('saved shoulder analysis displays measured data quality and separates analysis filters from protection');
  const comparison = await action(page, 'compare_constraint');
  assert.equal(comparison.result.original_passes, false);
  assert.equal(comparison.result.candidate_passes, true);
  assert.equal(comparison.result.provenance, 'synthetic');
  assert.match(await page.locator('#operationFeedback .comparison-source').innerText(), /合成数据/);
  assert.equal(comparison.result.deployment_pass, false);
  await page.locator('#operationFeedback').screenshot({ path: path.join(OUT, 'constraint-comparison.png') });
  done('candidate comparison shows synthetic source and preserves failure and protections');

  const importInput = page.locator('.operation-form[data-action-id="compare_constraint"] input[type="file"]');
  const imported = page.waitForResponse(r => r.url().endsWith('/api/deployment/import'));
  await importInput.setInputFiles({ name: 'malformed-constraints.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify({ diagnosis: { constraints: ['bad'] } })) });
  assert.equal((await imported).status(), 200);
  await page.waitForFunction(() => document.querySelector('.operation-form[data-action-id="compare_constraint"] [name="input_path"]').value.startsWith('runs/deployment_console/imports/'));
  const failed = await action(page, 'compare_constraint');
  assert.equal(failed.status, 'failed');
  assert.match(await page.locator('#operationFeedback').innerText(), /约束必须/);
  assert.equal(await page.locator('#operationFeedback .operation-result.failed').count(), 1);
  done('JSON import and malformed-input failure show a concrete reason and save a report');

  await page.locator('#recordSection').evaluate(el => el.open = true);
  await page.locator('#recordForm [name="note"]').fill('草稿：同步周期需复核');
  await page.waitForTimeout(5200);
  assert.equal(await page.locator('#recordForm [name="note"]').inputValue(), '草稿：同步周期需复核');
  await select(page, 'software'); await select(page, 'feedback_precision');
  assert.equal(await page.locator('#recordForm [name="note"]').inputValue(), '草稿：同步周期需复核');
  done('draft survives automatic refresh and switching modules');
  await page.route('**/api/deployment', route => route.abort('connectionrefused'));
  await page.locator('#refreshButton').click();
  await page.waitForFunction(() => !document.querySelector('#connectionAlert').hidden);
  assert.equal(await page.locator('.action-button').first().isDisabled(), true);
  assert.equal(await page.locator('#recordForm [name="note"]').inputValue(), '草稿：同步周期需复核');
  await page.unroute('**/api/deployment');
  await page.locator('#refreshButton').click();
  await page.waitForFunction(() => document.querySelector('#connectionAlert').hidden);
  done('connection loss is visible, disables actions and preserves the draft');
  await page.locator('#experimentSearch').fill('b771861c');
  await page.locator('#experimentList .experiment-row').first().click();
  assert.match(await page.locator('#inspectorContent').innerText(), /更新间隔超限|update interval/);
  assert.match(await page.locator('#inspectorContent').innerText(), /未知/);
  await page.locator('#inspectorDialog').screenshot({ path: path.join(OUT, 'historical-failure.png') });
  await page.locator('[data-close="inspectorDialog"]').click();
  done('historical failure has inner cause, unknown unrecorded values, and raw evidence');

  await page.setViewportSize({ width: 390, height: 844 });
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: path.join(OUT, 'mobile.png'), fullPage: false });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1), true);
  done('mobile viewport has no page-level horizontal overflow');

  fs.cpSync(path.join(ROOT, 'config'), path.join(scratch, 'config'), { recursive: true });
  for (const name of fs.readdirSync(path.join(ROOT, 'runs'))) {
    const candidate = path.join(ROOT, 'runs', name, 'integration/acceptance.json');
    if (name.startsWith('prehardware') && fs.existsSync(candidate)) {
      fs.mkdirSync(path.join(scratch, 'runs', name, 'integration'), { recursive: true });
      fs.copyFileSync(candidate, path.join(scratch, 'runs', name, 'integration/acceptance.json'));
    }
  }
  const isolatedUrl = 'http://127.0.0.1:18772';
  sandboxServer = spawn(path.join(ROOT, 'g1-move'), ['--root', scratch, 'deploy', '--port', '18772'], { cwd: ROOT, stdio: 'pipe' });
  await waitServer(isolatedUrl);
  const isolated = await newPage(); await isolated.goto(isolatedUrl);
  await isolated.waitForSelector('#stageList [data-stage-id="hardware_identity"]');
  await isolated.locator('#sessionButton').click();
  await isolated.locator('#sessionForm [name="robot_id"]').fill('UI-TEST-NOT-A-REAL-ROBOT');
  await isolated.locator('#sessionForm [name="station_id"]').fill('isolated temporary fixture');
  await isolated.locator('#sessionForm [name="note"]').fill('浏览器测试夹具，不是现场证据');
  const sessionResponse = isolated.waitForResponse(r => r.url().endsWith('/api/deployment/session'));
  await isolated.locator('#sessionSubmit').click(); assert.equal((await sessionResponse).status(), 200);
  await isolated.waitForFunction(() => !document.querySelector('#sessionDialog').open);
  await select(isolated, 'hardware_identity');
  const template = await action(isolated, 'evidence_template');
  assert.equal(template.result.provenance, 'unverified');
  assert.equal(template.result.outcome, 'pending');
  await isolated.locator('#recordSection').evaluate(el => el.open = true);
  await isolated.locator('#recordForm [name="result"]').selectOption('failed');
  await isolated.locator('#recordForm [name="operator"]').fill('UI test only');
  await isolated.locator('#recordForm [name="note"]').fill('测试错误：设备编号未核对；未连接机器人。');
  const recordResponse = isolated.waitForResponse(r => r.url().endsWith('/api/deployment/record'));
  await isolated.locator('#recordSubmit').click(); assert.equal((await recordResponse).status(), 200);
  await isolated.waitForFunction(() => document.querySelector('#stageStatus').textContent === '需要排查');
  assert.match(await isolated.locator('#experimentList').innerText(), /设备编号未核对/);
  await isolated.screenshot({ path: path.join(OUT, 'isolated-failed-stage.png'), fullPage: false });
  const snapshot = await (await fetch(isolatedUrl + '/api/deployment')).json();
  const stage = snapshot.stages.find(s => s.id === 'hardware_identity');
  const denied = await fetch(isolatedUrl + '/api/deployment/record', { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-CSRF-Token': snapshot.csrf_token }, body: JSON.stringify({ stage_id: stage.id, result: 'passed', operator: 'UI test only', note: 'synthetic must not pass', artifact_path: 'config/examples/grasp_task/success.json', session_id: snapshot.session.id, criteria: Object.fromEntries(stage.criteria.map(c => [c.id, true])) }) });
  assert.equal(denied.status, 400);
  done('isolated session, template and failure recording work; synthetic evidence cannot pass');

  const final = await (await fetch(URL + '/api/deployment')).json();
  assert.equal(final.session?.id, original.session?.id);
  assert.equal(final.summary.complete, original.summary.complete);
  for (const [name, bytes] of configBefore) assert.equal(Buffer.compare(fs.readFileSync(path.join(ROOT, 'config', name)), bytes), 0);
  assert.deepEqual(pageErrors, []);
  done('active configuration and real session unchanged; no browser JavaScript errors');
  fs.writeFileSync(path.join(OUT, 'result.json'), JSON.stringify({ passed: true, checks, browser_errors: pageErrors, hardware_commands_sent: 0, execution_allowed: false, real_project_progress: final.summary, screenshots: fs.readdirSync(OUT).filter(f => f.endsWith('.png')) }, null, 2));
})().catch(error => { console.error(error); process.exitCode = 1; }).finally(async () => {
  if (browser) await browser.close();
  if (sandboxServer) { sandboxServer.kill('SIGINT'); await new Promise(resolve => sandboxServer.once('exit', resolve)); }
  fs.rmSync(scratch, { recursive: true, force: true });
});
