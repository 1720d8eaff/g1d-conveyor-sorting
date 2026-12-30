/* Exercise the real UI presenter with a tiny DOM; no browser/service/model. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const dir = path.resolve(__dirname, '../src/g1_move/static');
const source = fs.readFileSync(path.join(dir, 'conveyor.js'), 'utf8');
const presenter = source.match(/function updateClosureGate\(state\) \{[\s\S]*?\n\}/)?.[0];
assert(presenter);
const html = fs.readFileSync(path.join(dir, 'conveyor.html'), 'utf8');
const elements = new Map();
const context = {Number, state: {}, fmt: (v, digits) => Number(v).toFixed(digits),
  $: id => {
    assert(html.includes(`id="${id}"`), `Missing UI element ${id}`);
    if (!elements.has(id)) elements.set(id, {textContent: ''});
    return elements.get(id);
  }};
vm.createContext(context);
vm.runInContext(presenter, context);
const render = state => {context.state = state; vm.runInContext('updateClosureGate(state)', context);};
const text = id => elements.get(id).textContent;
const state = {status: 'running', stage: 'tracking', playback: 'playing', approval: {approved: true},
  hand_physics: {relative_speed_m_s: .001}, capture: {closure_gate: null}};
render(state);
assert.match(text('closure-gate-sample'), /尚无.*采样/);
assert.equal(text('closure-gate-speed'), '—');
state.capture.closure_gate = {sample_time_s: 13.2, age_s: 0, current_sample: true,
  position_error_m: .0088, position_threshold_m: .01, orientation_error_deg: .43, orientation_threshold_deg: 10,
  control_relative_speed_m_s: .0313, control_relative_speed_threshold_m_s: .02,
  continuous_alignment_s: 0, alignment_hold_s: .25, requested_close: false,
  relative_speed_source: 'visual_track_minus_tcp_velocity', control_source: 'visual',
  unmet_reasons: ['control_relative_speed', 'alignment_duration']};
render(state);
assert.equal(text('closure-gate-speed'), '31.3 / 20.0 mm/s');
assert.equal(text('closure-gate-duration'), '0 / 250 ms');
assert.match(text('closure-gate-reason'), /仍未闭手：控制相对速度超限；连续对准时间不足/);
assert.match(text('closure-gate-speed-label'), /视觉 \/ TCP/);
assert.match(text('closure-gate-sample'), /本步检查.*13.20/);
for (const patch of [{status: 'blocked'}, {stage: 'vision_lost'}, {playback: 'paused'}]) {
  render({...state, ...patch});
  assert.match(text('closure-gate-sample'), /历史最后采样.*当前不可据此执行/);
  assert.match(text('closure-gate-reason'), /该采样时未闭手/);
  assert.equal(text('closure-gate-speed'), '31.3 / 20.0 mm/s');
}
render({...state, capture: {closure_gate: {...state.capture.closure_gate, requested_close: true}}});
assert.match(text('closure-gate-reason'), /已请求闭合/);
render({...state, capture: {closure_gate: null}});
assert.equal(text('closure-gate-speed'), '—');
assert.match(text('closure-gate-sample'), /尚无.*采样/);
assert(html.includes('接触物理相对速度（手 / 方块）'));
assert(source.includes('updateClosureGate(state);'));
console.log('PASS closure gate UI: missing sample, true control speed, hold timer, blocked/lost/paused history, requested close, reset');
