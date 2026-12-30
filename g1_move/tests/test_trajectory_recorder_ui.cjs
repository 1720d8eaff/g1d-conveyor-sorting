/* Data-recorder UI contract tests: no browser, robot, or additional packages. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const script = fs.readFileSync(path.join(__dirname, '../src/g1_move/static/conveyor_recording.js'), 'utf8');
const html = fs.readFileSync(path.join(__dirname, '../src/g1_move/static/conveyor.html'), 'utf8');

async function boot(initial, pathname = '/hardware') {
  const nodes = new Map(), requests = [], timers = new Map();
  let nextTimer = 0, value = initial, postError = null;
  function element(id = '') {
    if (!nodes.has(id)) nodes.set(id, {
      textContent: '', value: '', hidden: false, disabled: false, listeners: {}, children: [],
      addEventListener(name, callback) {this.listeners[name] = callback;},
      replaceChildren(...children) {this.children = children;},
      removeAttribute(name) {delete this[name];},
    });
    return nodes.get(id);
  }
  const context = {
    document: {getElementById: element, createElement: () => ({textContent: '', value: ''})},
    window: {location: {pathname}, addEventListener() {}}, AbortController,
    setTimeout(callback, delay) {const id = ++nextTimer; timers.set(id, {callback, delay}); return id;},
    clearTimeout(id) {timers.delete(id);},
    fetch: async (url, options = {}) => {
      requests.push({url, options});
      if (url === '/api/control-token') return {ok: true, json: async () => ({token: 'page-token'})};
      if (options.method === 'POST') {
        if (postError) return {ok: false, status: 400, json: async () => ({error: postError})};
        const body = JSON.parse(options.body);
        if (body.action === 'annotate') value = {...value, recent: value.recent.map(row => row.id === body.episode_id ? {...row, label: body.label, note: body.note} : row)};
        if (body.action === 'save') value = {...value, recent: value.recent.map(row => row.id === body.episode_id ? {...row, label: body.label, note: body.note, persisted: true, status: 'finished'} : row)};
        if (body.action === 'discard') value = {...value, recent: value.recent.filter(row => row.id !== body.episode_id)};
        if (body.action === 'start') value = {...value, recording: true, active: {id: 'new-episode', label: 'unlabeled', note: '', status: 'recording', persisted: false, sample_count: 0}};
        if (body.action === 'stop') value = {...value, recording: false, recent: [{...value.active, status: 'finishing'}, ...value.recent], active: null};
        return {ok: true, json: async () => ({...value, accepted: true})};
      }
      return {ok: true, json: async () => value};
    },
  };
  vm.runInNewContext(script, context);
  await new Promise(resolve => setImmediate(resolve));
  const node = id => element('hardware-recording' + (id ? '-' + id : ''));
  return {
    node, requests,
    setValue(next) {value = next;},
    failPost(error) {postError = error;},
    render(next) {value = next; context.window.G1HardwareRecording.render(next);},
    async click(id) {await node(id).listeners.click();},
    async edit(id, next) {node(id).value = next; await node(id).listeners[id === 'note' ? 'input' : 'change']();},
    async poll() {const entry = [...timers.values()].find(timer => timer.delay === 1500); assert(entry); await entry.callback();},
  };
}

(async () => {
  assert.match(html, /src="\/conveyor_recording.js"/);
  assert.match(html, /id="hardware-recording-note"[^>]*maxlength="2000"/);
  assert.match(html, /结束暂存只结束数据采集，不保存文件，也不停止机器人/);
  assert.match(html, /id="hardware-recording-start"[^>]*>开始暂存/);
  assert.match(html, /点击“保存本轮数据到本地”才会写入文件/);
  assert.match(html, /关闭后台会丢失未保存的数据/);
  assert.doesNotMatch(html, /第一步开始自动记录/);
  assert.doesNotMatch(html, /允许本轮记录并保存/);
  const original = {id: 'run-a', label: 'unlabeled', note: '', status: 'finished', persisted: true, sample_count: 120, duration_s: 12.5};
  const snapshot = {available: true, recording: false, active: null, recent: [original], rate_hz: 10, directory: '/tmp/recordings'};
  let ui = await boot(snapshot, '/simulation');
  assert.equal(ui.requests.length, 0, 'simulation must not call recorder APIs');

  ui = await boot(snapshot);
  assert.equal(ui.node('label').value, 'unlabeled');
  assert.equal(ui.node('save').disabled, false);
  assert.match(ui.node('selection').textContent, /已保存标注：未标注/);
  assert.equal(ui.requests.filter(request => request.options.method === 'POST').length, 0, 'never infer or persist outcome automatically');
  assert.match(ui.node('status').textContent, /等待下一轮暂存/);
  for (const stage of ['preparing', 'prepared', 'grasping', 'completed', 'stopped']) {
    ui.render({...snapshot, workflow: {stage, busy: stage === 'grasping'}});
    await ui.poll();
  }
  assert.equal(ui.requests.filter(request => request.options.method === 'POST').length, 0, 'page hydration, polling and workflow changes must never save data');

  await ui.edit('label', 'failure');
  await ui.edit('note', '食指碰到方块上表面，推偏后抓空。\n右偏约 2 cm。');
  await ui.poll();
  assert.equal(ui.node('label').value, 'failure', 'poll must preserve unsaved result');
  assert.equal(ui.node('note').value, '食指碰到方块上表面，推偏后抓空。\n右偏约 2 cm。', 'poll must preserve unsaved Chinese notes');
  assert.match(ui.node('note-hint').textContent, /失败备注入口/);
  await ui.click('save');
  let post = ui.requests.filter(request => request.options.method === 'POST').at(-1);
  assert.equal(post.url, '/api/hardware-recording');
  assert.equal(post.options.headers['X-Control-Token'], 'page-token');
  assert.deepEqual(JSON.parse(post.options.body), {action: 'annotate', episode_id: 'run-a', label: 'failure', note: '食指碰到方块上表面，推偏后抓空。\n右偏约 2 cm。'});
  assert.match(ui.node('message').textContent, /已保存/);
  assert.match(ui.node('selection').textContent, /已保存标注：失败/);

  await ui.edit('note', '未保存的新备注 <img src=x onerror=alert(1)>');
  ui.failPost('模拟磁盘写入失败');
  await ui.click('save');
  assert.equal(ui.node('note').value, '未保存的新备注 <img src=x onerror=alert(1)>');
  assert.match(ui.node('error').textContent, /模拟磁盘写入失败/);
  assert.match(ui.node('error').textContent, /仍保留/);
  ui.failPost(null);
  await ui.poll();
  assert.equal(ui.node('note').value, '未保存的新备注 <img src=x onerror=alert(1)>');

  const other = {id: 'run b/?', status: 'interrupted', persisted: true, label: 'failure', note: '相机断连', sample_count: 33};
  ui.render({...snapshot, recent: [original, other]});
  await ui.edit('episode', other.id);
  assert.equal(ui.node('note').value, '相机断连');
  assert.equal(ui.node('label').value, 'failure');
  assert.equal(ui.node('csv').href, '/api/hardware-recording/download?id=run%20b%2F%3F&kind=trajectory.csv');
  assert.equal(ui.node('jsonl').href, '/api/hardware-recording/download?id=run%20b%2F%3F&kind=samples.jsonl');
  assert.equal(ui.node('metadata').href, '/api/hardware-recording/download?id=run%20b%2F%3F&kind=metadata.json');
  await ui.edit('episode', original.id);
  assert.equal(ui.node('note').value, '未保存的新备注 <img src=x onerror=alert(1)>', 'selection must preserve a previous draft');

  ui = await boot(snapshot);
  await ui.click('start');
  post = ui.requests.filter(request => request.options.method === 'POST').at(-1);
  assert.deepEqual(JSON.parse(post.options.body), {action: 'start'});
  assert.equal(ui.node('start').disabled, true);
  assert.equal(ui.node('stop').disabled, false);
  assert.equal(ui.node('save').disabled, true);
  assert.equal(ui.node('note').disabled, true);
  assert.equal(ui.node('downloads').hidden, true);
  assert.equal(ui.node('episode').value, 'new-episode');
  await ui.click('stop');
  post = ui.requests.filter(request => request.options.method === 'POST').at(-1);
  assert.deepEqual(JSON.parse(post.options.body), {action: 'stop'});
  assert.equal(post.url, '/api/hardware-recording', 'stop recorder must never call hardware stop');
  assert(ui.requests.every(request => !/hardware-stop|hardware-grasp|hardware-preaction/.test(request.url)));
  assert.equal(ui.node('save').disabled, true, 'finishing is not yet annotatable');
  assert.equal(ui.node('start').disabled, true, 'wait for memory capture finalization');
  const pending = {id: 'new-episode', status: 'pending_save', persisted: false, label: 'unlabeled', note: '', sample_count: 23};
  ui.render({...snapshot, recent: [pending, original]});
  assert.equal(ui.node('save').disabled, false);
  assert.equal(ui.node('label').value, 'unlabeled', 'finished motion must still need manual label');
  assert.equal(ui.node('save').textContent, '保存本轮数据到本地');
  assert.equal(ui.node('downloads').hidden, true, 'unsaved data must not have download links');
  assert.equal(ui.node('csv').href, undefined);
  assert.match(ui.node('status').textContent, /待你选择保存/);
  const postsAfterEnd = ui.requests.filter(request => request.options.method === 'POST').length;
  await ui.poll();
  assert.equal(ui.requests.filter(request => request.options.method === 'POST').length, postsAfterEnd, 'finishing and polling must not save memory data');
  await ui.edit('label', 'failure'); await ui.edit('note', '碰到方块后抓空，保留这轮数据');
  await ui.click('save');
  post = ui.requests.filter(request => request.options.method === 'POST').at(-1);
  assert.deepEqual(JSON.parse(post.options.body), {action: 'save', episode_id: 'new-episode', label: 'failure', note: '碰到方块后抓空，保留这轮数据'});
  assert.equal(ui.node('downloads').hidden, false);
  assert.equal(ui.node('save').textContent, '保存标注');
  assert.match(ui.node('message').textContent, /已保存到本地/);

  ui = await boot({...snapshot, recent: [pending, original]});
  assert.equal(ui.node('episode').value, 'new-episode');
  assert.equal(ui.node('save').disabled, false);
  assert.equal(ui.node('discard').hidden, false);
  assert.equal(ui.node('downloads').hidden, true);
  assert.equal(ui.requests.filter(request => request.options.method === 'POST').length, 0, 'refreshing a pending run must neither save nor discard it');
  await ui.edit('label', 'failure'); await ui.edit('note', '保存失败时仍应保留备注');
  ui.failPost('本地磁盘写入失败');
  await ui.click('save');
  assert.equal(ui.node('note').value, '保存失败时仍应保留备注');
  assert.equal(ui.node('downloads').hidden, true);
  assert.equal(ui.node('discard').hidden, false);
  ui.failPost(null);
  await ui.click('discard');
  post = ui.requests.filter(request => request.options.method === 'POST').at(-1);
  assert.deepEqual(JSON.parse(post.options.body), {action: 'discard', episode_id: 'new-episode'});
  assert.equal(ui.node('episode').value, 'run-a');
  assert.match(ui.node('message').textContent, /已丢弃.*没有保存到本地/);

  ui = await boot({...snapshot, recent: [{...pending, status: 'saving'}]});
  assert.equal(ui.node('save').disabled, true);
  assert.equal(ui.node('discard').disabled, true);
  assert.equal(ui.node('downloads').hidden, true);

  const active = {id: 'memory-next', status: 'recording', persisted: false, label: 'unlabeled', note: '', sample_count: 2};
  ui.render({...snapshot, recording: true, active});
  assert.equal(ui.node('episode').value, 'memory-next', 'show an ongoing RAM capture without saving it');
  assert.match(ui.node('readout').textContent, /已在内存暂存 2 条.*10 Hz/);
  assert.match(ui.node('status').textContent, /内存暂存中.*未保存/);

  ui = await boot(snapshot);
  await ui.edit('label', 'failure'); await ui.edit('note', '还在填写失败原因');
  ui.render({...snapshot, recording: true, active});
  assert.equal(ui.node('episode').value, 'run-a', 'a different memory trial must not overwrite a pending annotation');
  assert.equal(ui.node('note').value, '还在填写失败原因');
  ui.render({...snapshot, available: false, error: '<script>bad</script>'});
  assert.equal(ui.node('save').disabled, true);
  assert.equal(ui.node('error').textContent, '<script>bad</script>');
  assert.doesNotMatch(script, /innerHTML/, 'all user-provided notes and errors must be rendered as plain text');
  console.log('trajectory recorder UI checks passed');
})().catch(error => {console.error(error); process.exitCode = 1;});
