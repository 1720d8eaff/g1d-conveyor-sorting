/* Same-frame RGB-D handoff with fake HTTP/images; no hardware service is accessed. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const script = fs.readFileSync('src/g1_move/static/conveyor_hardware_observation.js', 'utf8');
const tick = () => new Promise(resolve => setImmediate(resolve));

async function boot(pathname = '/hardware') {
  const nodes = new Map(), requests = [], images = [], timers = new Map(), drawLabels = [], rgbCalls = [];
  let next, failure = null, now = 0, roiReply = null, deferredObservation = null;
  const drawing = new Proxy({}, {get: (_, key) => key === 'fillText' ? label => drawLabels.push(label) : () => {}});
  const rgbDrawing = new Proxy({}, {get: (_, method) => (...args) => rgbCalls.push({method, args})});
  function element(key) {
    if (!nodes.has(key)) nodes.set(key, {textContent: '', hidden: false, checked: false, attributes: {}, listeners: {},
      getContext: () => key === 'hardware-observation-rgb-overlay' ? rgbDrawing : drawing,
      getBoundingClientRect() {return this.rect || {left: 0, top: 0, width: 400, height: 300};},
      setPointerCapture() {}, releasePointerCapture() {},
      setAttribute(name, value) {this.attributes[name] = value;}, removeAttribute(name) {delete this.attributes[name];},
      replaceChildren(...children) {this.children = children;}, addEventListener(type, fn) {this.listeners[type] = fn;}});
    return nodes.get(key);
  }
  const window = {location: {pathname}, addEventListener() {}};
  const context = {window, document: {hidden: false, getElementById: element, querySelector: element,
    createElement: () => ({textContent: ''}), addEventListener() {}},
    Image: class {constructor() {images.push(this);}}, AbortController,
    performance: {now: () => now},
    setTimeout: (fn, ms) => {timers.set(ms, fn); return ms;}, clearTimeout() {},
    fetch: async (url, options) => {
      requests.push({url, options});
      if (url === '/api/control-token') return {ok:true, json:async () => ({token:'roi-test-token'})};
      if (url === '/api/hardware-recognition-roi') return {ok:true, json:async () => roiReply};
      if (failure) throw failure;
      if (deferredObservation) {const deferred = deferredObservation; deferredObservation = null; return deferred;}
      const value = next;
      return {ok: true, json: async () => value};
    }};
  const view = (sample, changes = {}) => ({available: true, current: true, sample_id: sample, source_session: 'session', receive_age_s: .1,
    geometry: {frame: 'torso_link', points: [[.4, .1, -.1]], colors: [[1, .9, 0]], clusters: []},
    localizations: [{id: 'cube', track_id: 'track-1', center_torso_m: [.4, .1, -.1], center_camera_m: [9, 9, 9]}], ...changes});
  next = view('session:1');
  vm.runInNewContext(script, context); await tick();
  return {node: element, requests, images, timers, window, drawLabels, rgbCalls, view,
    replyRoi: value => {roiReply = value;},
    holdObservation: value => {let release; deferredObservation = new Promise(resolve => {release = () => resolve({ok:true,json:async () => value});}); return release;},
    startPoll: () => (timers.get(200) || timers.get(500))?.(),
    poll: async value => {next = value; await (timers.get(200) || timers.get(500))?.(); await tick();},
    load: () => {images.at(-1).onload();}, fail: async () => {failure = new Error('camera offline'); await timers.get(500)?.(); await tick();},
    advance: value => {now = value; timers.get(250)?.();},
    text: key => element(key).textContent};
}

(async () => {
  const s = await boot();
  assert.equal(s.requests.length, 1);
  assert.equal(s.requests[0].url, '/api/hardware-observation');
  assert.equal(s.images[0].src, '/hardware-observation.jpg?id=session%3A1');
  assert.equal(s.node('hardware-observation-rgb').src, undefined, 'cloud/RGB not advanced before matching RGB loads');
  s.load();
  assert.equal(s.node('hardware-observation-rgb').src, '/hardware-observation.jpg?id=session%3A1');
  assert.match(s.text('hardware-observation-frame'), /session:1.*torso_link/);
  assert.match(s.node('hardware-observation-objects').children[0].textContent, /0\.400 \/ 0\.100 \/ -0\.100/);
  assert.doesNotMatch(s.node('hardware-observation-objects').children[0].textContent, /9\.000/);
  await s.poll(s.view('session:2'));
  assert.match(s.text('hardware-observation-frame'), /session:1/);
  assert.match(s.node('hardware-observation-rgb').src, /session%3A1/);
  s.load();
  assert.match(s.text('hardware-observation-frame'), /session:2/);
  assert.match(s.node('hardware-observation-rgb').src, /session%3A2/);
  const telemetry = {source_session: 'session', sample_id: 'session:2', frame_id: 'torso_link',
    target_position_m: [.4, .1, -.1], predicted_position_m: [.42, .1, -.1], tcp_position_m: [.4, .1, 0]};
  s.window.G1HardwareObservation.setTelemetry({...telemetry, frame_id: 'base_link'});
  assert.match(s.text('hardware-observation-target'), /等待执行器/);
  s.window.G1HardwareObservation.setTelemetry(telemetry);
  assert.match(s.text('hardware-observation-target'), /预测 0\.420.*TCP 0\.400/);
  assert(s.drawLabels.includes('TCP') && s.drawLabels.includes('执行预测'));
  const forecasts = {frame_id:'torso_link', source_seq:2, model:'constant_velocity', display_only:true,
    points:[1,3,5,8].map(horizon_s => ({horizon_s, position_m:[.4+.04*horizon_s,.1,-.1], uncertainty_m:.002*horizon_s,status:'ok'}))};
  s.window.G1HardwareObservation.setTelemetry({...telemetry, source_seq:2, display_predictions:forecasts});
  assert.equal(s.node('hardware-forecast-horizon').value, '1');
  assert.match(s.text('hardware-forecast-status'), /1 s.*0\.440.*2 mm.*仅显示/);
  const requestCount = s.requests.length;
  s.node('hardware-forecast-horizon').value = '8';
  s.node('hardware-forecast-horizon').listeners.change();
  assert.match(s.text('hardware-forecast-status'), /8 s.*0\.720.*16 mm/);
  assert.equal(s.requests.length, requestCount, 'display horizon must not send HTTP requests');
  assert(s.drawLabels.includes('+8 s · 仅显示'));
  s.window.G1HardwareObservation.setTelemetry({...telemetry, sample_id:'session:1', source_seq:2, display_predictions:forecasts});
  assert.match(s.text('hardware-forecast-status'), /无可用预测.*同帧/);
  s.window.G1HardwareObservation.setTelemetry({...telemetry, source_seq:2, display_predictions:{...forecasts,
    points:[{horizon_s:8, position_m:[.72,.1,-.1], uncertainty_m:.01,status:'unavailable'}]}});
  assert.match(s.text('hardware-forecast-status'), /无可用预测/);
  assert.doesNotMatch(s.text('hardware-forecast-status'), /0\.720/);
  s.window.G1HardwareObservation.setTelemetry({...telemetry, source_seq:3, display_predictions:forecasts});
  assert.match(s.text('hardware-forecast-status'), /同帧/);
  s.window.G1HardwareObservation.setTelemetry({...telemetry, source_seq:2, display_predictions:{...forecasts,display_only:false}});
  assert.match(s.text('hardware-forecast-status'), /无可用预测/);
  s.window.G1HardwareObservation.setTelemetry({...telemetry, source_seq:2, display_predictions:forecasts});
  const motionPreview = {source_session:'session', sample_id:'session:3', source_seq:3, frame_id:'torso_link',
    receive_age_s:.1, current:true, visual_speed_cm_s:3.7, prediction_speed_cm_s:4,
    velocity_source:'manual', direction_status:'observed', direction_vector:[0,-1,0],
    display_predictions:{...forecasts, source_seq:3}};
  assert.equal(typeof s.window.G1HardwareObservation.setMotionPreview, 'function');
  s.drawLabels.length = 0;
  s.window.G1HardwareObservation.setTelemetry(null);
  s.window.G1HardwareObservation.setMotionPreview(motionPreview);
  assert.match(s.text('hardware-motion-visual-speed'), /3\.7 cm\/s/);
  assert.match(s.text('hardware-motion-prediction-speed'), /4\.0 cm\/s.*手动/);
  assert.match(s.text('hardware-motion-direction'), /观测.*0\.00.*-1\.00/);
  assert.match(s.text('hardware-motion-source'), /session:3.*torso_link.*0\.10 s/);
  s.window.G1HardwareObservation.setMotionPreview({...motionPreview, direction_status:'manual',
    manual_direction:'robot_left', direction_reference_frame:'AGV_link', direction_vector:[1,0,0]});
  assert.match(s.text('hardware-motion-direction'), /手填.*左.*AGV_link.*1\.00/);
  assert.match(s.text('hardware-motion-source'), /不随转腰/);
  s.window.G1HardwareObservation.setMotionPreview(motionPreview);
  assert.match(s.text('hardware-forecast-status'), /8 s.*0\.720.*session:3/);
  assert(!s.drawLabels.includes('+8 s · 仅显示'), 'independent preview may show numbers but never overlay a different cloud frame');
  await s.poll(s.view('session:3'));
  s.load();
  assert(s.drawLabels.includes('+8 s · 仅显示'), 'matching observation preview may overlay before any arm execution');
  s.window.G1HardwareObservation.setTelemetry({...telemetry, motion_preview:{...motionPreview, prediction_speed_cm_s:6,
    display_predictions:{...motionPreview.display_predictions, points:[{horizon_s:8,status:'ok',position_m:[.88,.1,-.1],uncertainty_m:.01}]}}});
  assert.match(s.text('hardware-motion-prediction-speed'), /6\.0 cm\/s/);
  assert.match(s.text('hardware-forecast-status'), /0\.880/);
  s.window.G1HardwareObservation.setTelemetry(null);
  s.window.G1HardwareObservation.setMotionPreview({...motionPreview, direction_status:'waiting', direction_vector:null,
    reason:'waiting_motion_direction', display_predictions:{...motionPreview.display_predictions, points:[]}});
  assert.match(s.text('hardware-motion-direction'), /等待可靠方向/);
  assert.match(s.text('hardware-forecast-status'), /无可用预测.*方向/);
  s.window.G1HardwareObservation.setMotionPreview(motionPreview);
  s.advance(600);
  s.window.G1HardwareObservation.setMotionPreview(motionPreview);
  s.advance(1500);
  assert.match(s.text('hardware-forecast-status'), /无可用预测/);
  assert.match(s.text('hardware-motion-visual-speed'), /过期/);
  assert.doesNotMatch(s.text('hardware-motion-visual-speed'), /3\.7/);
  assert.match(s.text('hardware-observation-status'), /历史分析帧/);
  assert.match(s.text('hardware-observation-target'), /等待执行器/);
  assert.match(s.node('hardware-observation-objects').children[0].textContent, /本帧位置不可用/);
  await s.fail();
  assert.equal(s.node('hardware-observation-rgb').hidden, true);
  assert.match(s.text('hardware-observation-status'), /camera offline/);
  assert(s.requests.every(row => !row.options.method || row.options.method === 'GET'));
  const late = await boot();
  await late.poll({available: false});
  late.load();
  assert.equal(late.node('hardware-observation-rgb').hidden, true, 'late RGB must not revive a stopped stream');
  const simulation = await boot('/simulation');
  assert.equal(simulation.requests.length, 0);
  const detection = await boot();
  const targetFrame = (id, changes={}) => detection.view(id, {
    width:640, height:480, source_seq:Number(id.split(':').at(-1)), observation_kind:'target_detection',
    geometry:{frame:'camera_optical_frame',points:[[.12,-.08,.65]],colors:[[1,.9,0]],clusters:[]},
    detection:{status:'ready'}, candidates:[], localizations:[{id:'yellow-target', object_class:'黄色目标',
      sample_id:id, state:'observed', selected_target:true, pixel_bounds:[160,120,320,240],
      center_camera_m:[.12,-.08,.65], center_torso_m:[9,9,9]}], ...changes});
  await detection.poll(targetFrame('session:2'));
  detection.load();
  await detection.poll(targetFrame('session:2')); detection.load();
  assert(detection.timers.has(200), 'target detection polls at 200ms without changing legacy polling');
  assert.equal(detection.node('hardware-observation-rgb-overlay').hidden, false);
  assert(detection.rgbCalls.some(x=>x.method==='strokeRect' && JSON.stringify(x.args)===JSON.stringify([100,75,100,75])), 'RGB bounds scale from 640x480 into 400x300');
  assert.match(detection.node('hardware-observation-objects').children[0].textContent, /黄色目标.*X.*0\.120.*Y.*-0\.080.*Z.*0\.650.*相机/);
  assert.doesNotMatch(detection.node('hardware-observation-objects').children[0].textContent, /9\.000/);
  assert.match(detection.text('hardware-observation-detection'), /定位成功/);
  detection.node('hardware-observation-rgb').rect={width:400,height:400};
  detection.rgbCalls.length=0; detection.advance(100);
  assert(detection.rgbCalls.some(x=>x.method==='strokeRect' && JSON.stringify(x.args)===JSON.stringify([100,125,100,75])), 'letterboxed image adds 50px y offset');
  await detection.poll(targetFrame('session:3',{localizations:[{...targetFrame('session:3').localizations[0],
    object_color:'green',object_class:'绿色目标',pixel_bounds:[320,240,480,360]}]}));
  detection.rgbCalls.length=0; detection.advance(110);
  assert(!detection.rgbCalls.some(x=>x.method==='strokeRect' && x.args[0]===200), 'new boxes wait for matching RGB load');
  detection.load();
  assert(detection.rgbCalls.some(x=>x.method==='strokeRect' && x.args[0]===200));
  assert.match(detection.text('hardware-observation-detection'), /绿色目标定位成功/);
  await detection.poll(targetFrame('session:4',{localizations:[{...targetFrame('session:4').localizations[0],sample_id:'session:99'}]}));
  detection.rgbCalls.length=0; detection.load();
  assert(!detection.rgbCalls.some(x=>x.method==='strokeRect'), 'localization from a different frame must not be shown');
  assert.doesNotMatch(detection.node('hardware-observation-objects').children.map(x=>x.textContent).join(' '), /0\.120/);
  await detection.poll(targetFrame('session:5',{detection:{status:'waiting',reason:'深度点不足',failure_stage:'depth'},
    localizations:[], candidates:[{id:'yellow-candidate',pixel_bounds:[160,120,320,240],accepted:false,reason:'深度点不足'}]}));
  detection.rgbCalls.length=0; detection.load();
  assert(detection.rgbCalls.some(x=>x.method==='setLineDash' && x.args[0]?.length===2), 'failed candidates use dashed bounds');
  assert(detection.rgbCalls.some(x=>x.method==='fillText' && x.args[0].includes('深度点不足')));
  assert.match(detection.text('hardware-observation-detection'), /未完成.*深度点不足/);
  assert.doesNotMatch(detection.node('hardware-observation-objects').children.map(x=>x.textContent).join(' '), /X =|0\.120/);
  await detection.poll(targetFrame('session:6',{detection:{status:'waiting',reason_code:'multiple_supported_objects'},
    localizations:[], candidates:[{id:'candidate-1',pixel_bounds:[160,120,320,240],accepted:true,reason:'multiple_supported_objects'}]}));
  detection.rgbCalls.length=0; detection.load();
  assert(detection.rgbCalls.some(x=>x.method==='strokeRect'), 'geometrically accepted candidates are still shown while whole detection waits for disambiguation');
  assert(detection.rgbCalls.some(x=>x.method==='fillText' && x.args[0].includes('待确认')));
  assert.match(detection.text('hardware-observation-detection'), /多个.*目标/);
  await detection.poll(targetFrame('session:7')); detection.load();
  detection.advance(700); await detection.poll(targetFrame('session:7'));
  detection.rgbCalls.length=0; detection.advance(1200);
  assert.equal(detection.node('hardware-observation-rgb-overlay').hidden, true, 'stale/repeated frames must not keep current boxes');
  assert(!detection.rgbCalls.some(x=>x.method==='strokeRect'));
  assert.doesNotMatch(detection.node('hardware-observation-objects').children.map(x=>x.textContent).join(' '), /0\.120/);
  assert.match(detection.text('hardware-observation-detection'), /历史帧/);
  const roi = await boot(); roi.load();
  const settings = {roi:null,image_size:null,camera_serial:null,revision:0};
  const roiFrame = (id, recognition_roi=settings, changes={}) => roi.view(id, {width:640,height:480,
    camera_serial:'camera-123',recognition_roi,observation_kind:'target_detection',detection:{status:'ready'}, ...changes});
  await roi.poll(roiFrame('session:2')); roi.load();
  const edit = roi.node('hardware-recognition-roi-edit'), save = roi.node('hardware-recognition-roi-save'), clearRoi = roi.node('hardware-recognition-roi-clear');
  assert.equal(edit.disabled, true, 'ROI stays locked until executor availability is known');
  roi.window.G1HardwareObservation.setEditingState({available:true,busy:false});
  assert.equal(edit.disabled, false);
  assert.equal(save.disabled, true, 'saving requires a completed draft');
  roi.node('hardware-observation-rgb').rect={left:20,top:30,width:400,height:400};
  const overlay = roi.node('hardware-observation-rgb-overlay');
  const pointer = (type,x,y) => overlay.listeners[type]({clientX:x,clientY:y,pointerId:1,button:0,preventDefault(){}});
  edit.listeners.click();
  pointer('pointerdown',120,40); pointer('pointerup',220,230);
  assert.equal(save.disabled,true,'letterbox padding cannot start a selection');
  pointer('pointerdown',120,155); pointer('pointerup',120,155);
  assert.equal(save.disabled,true,'zero-area selections cannot be saved');
  edit.listeners.click(); pointer('pointerdown',120,155); pointer('pointermove',220,230); pointer('pointercancel',220,230);
  assert.equal(save.disabled,true,'cancelled pointer drags cannot be saved');
  edit.listeners.click();
  pointer('pointerdown',220,230); pointer('pointermove',120,155); pointer('pointerup',120,155);
  assert.equal(save.disabled,false);
  assert(roi.rgbCalls.some(x=>x.method==='setLineDash' && JSON.stringify(x.args[0])==='[6,4]'), 'draft is dashed');
  const savedSettings={roi:[160,120,320,240],image_size:[640,480],camera_serial:'camera-123',revision:1};
  roi.replyRoi({accepted:true,recognition_roi:savedSettings,hardware_commands_sent:0});
  await roi.poll(roiFrame('session:3')); const lateImage = roi.images.at(-1);
  const releaseOld = roi.holdObservation(roiFrame('session:4'));
  const oldPoll = roi.startPoll(); await tick();
  roi.window.G1HardwareObservation.setMotionPreview({...motionPreview,recognition_roi_revision:0});
  await save.listeners.click();
  const roiRequest=roi.requests.find(row=>row.url==='/api/hardware-recognition-roi');
  assert.equal(roiRequest.options.method,'POST');
  assert.equal(roiRequest.options.headers['X-Control-Token'],'roi-test-token');
  assert.deepEqual(JSON.parse(roiRequest.options.body), {roi:[160,120,320,240],image_size:[640,480],camera_serial:'camera-123',source_session:'session'}, 'letterbox and element offsets map to original pixels');
  assert.equal(roi.node('hardware-observation-rgb').hidden,true, 'saving invalidates the displayed target frame');
  assert.match(roi.text('hardware-forecast-status'), /无可用预测/);
  lateImage.onload(); releaseOld(); await oldPoll; await tick();
  assert.equal(roi.node('hardware-observation-rgb').hidden,true,'inflight old image and HTTP responses cannot revive saved frame');
  const imageCount = roi.images.length;
  await roi.poll(roiFrame('session:5'));
  assert.equal(roi.images.length,imageCount,'new HTTP responses with older ROI revision are also rejected');
  await roi.poll(roiFrame('session:6',savedSettings)); roi.rgbCalls.length=0; roi.load();
  assert(roi.rgbCalls.some(x=>x.method==='strokeRect' && JSON.stringify(x.args)==='[100,125,100,75]'), 'applied ROI uses the image rectangle');
  assert(roi.rgbCalls.filter(x=>x.method==='fillRect').length>=4,'outside region is shaded');
  roi.window.G1HardwareObservation.setMotionPreview({...motionPreview,recognition_roi_revision:0});
  assert.match(roi.text('hardware-forecast-status'), /无可用预测/, 'old revision predictions remain cleared');
  roi.window.G1HardwareObservation.setEditingState({available:true,busy:true});
  assert(edit.disabled && save.disabled && clearRoi.disabled,'all editing is locked during hardware work');
  const posts=roi.requests.filter(row=>row.options.method==='POST').length;
  await clearRoi.listeners.click();
  assert.equal(roi.requests.filter(row=>row.options.method==='POST').length,posts);
  roi.window.G1HardwareObservation.setEditingState({available:true,busy:false});
  roi.advance(1500);
  assert(edit.disabled && save.disabled && clearRoi.disabled,'stale frames cannot define a recognition area');
  await roi.poll(roiFrame('session:7',savedSettings)); roi.load();
  roi.replyRoi({accepted:false,reason:'正在执行动作，无法修改识别区'});
  await clearRoi.listeners.click();
  assert.match(roi.text('hardware-recognition-roi-status'),/正在执行动作/);
  assert.equal(roi.node('hardware-observation-rgb').hidden,false,'rejected saves retain the current frame');
  roi.replyRoi({accepted:true,recognition_roi:{...settings,revision:2},hardware_commands_sent:0});
  await clearRoi.listeners.click();
  assert.deepEqual(JSON.parse(roi.requests.filter(row=>row.url==='/api/hardware-recognition-roi').at(-1).options.body),
    {roi:null,image_size:[640,480],camera_serial:'camera-123',source_session:'session'});
  const reload = await boot(); reload.load();
  await reload.poll(reload.view('session:6',{width:640,height:480,camera_serial:'camera-123',recognition_roi:savedSettings})); reload.load();
  reload.window.G1HardwareObservation.setMotionPreview({...motionPreview,recognition_roi_revision:0});
  assert.match(reload.text('hardware-forecast-status'),/无可用预测/,'page reload adopts the current ROI revision before showing predictions');
  reload.window.G1HardwareObservation.setMotionPreview({...motionPreview,recognition_roi_revision:1});
  assert.match(reload.text('hardware-motion-visual-speed'),/3\.7 cm\/s/,'same revision previews remain available');
  const axes = await boot(); axes.load();
  const axesFrame = (id, changes={}) => axes.view(id, {width:640,height:480,camera_serial:'D435',
    observation_kind:'target_detection',detection:{status:'ready'},localizations:[],
    coordinate_axes:{available:true,sample_id:id,camera_serial:'D435',projection_frame:'camera_optical_frame',
      torso_frame:'torso_link',torso_available:true,rotation_camera_from_torso:[[0,1,0],[-1,0,0],[0,0,1]],
      calibration_status:'inherited_unverified',display_only:true,direction_guide:true}, ...changes});
  await axes.poll(axesFrame('session:2')); axes.load();
  const axisSelect=axes.node('hardware-coordinate-frame');
  assert.equal(axisSelect.value,'AGV_link');
  assert.match(axes.text('hardware-coordinate-axis-status'),/固定基座方向暂不可用/);
  axisSelect.value='camera_optical_frame'; axisSelect.listeners.change();
  assert.match(axes.text('hardware-coordinate-axis-status'),/相机.*X 向右.*Y 向下.*Z 向画面内/);
  assert(axes.rgbCalls.some(x=>x.method==='fillText' && x.args[0]==='+Z 内 ⊗'), 'optical depth remains visible even with zero XY projection');
  const baseFrame=axesFrame('session:base');
  Object.assign(baseFrame.coordinate_axes,{base_frame:'AGV_link',base_available:true,rotation_camera_from_base:[[1,0,0],[0,1,0],[0,0,1]]});
  axisSelect.value='AGV_link'; await axes.poll(baseFrame); axes.rgbCalls.length=0; axes.load();
  assert.match(axes.text('hardware-coordinate-axis-status'),/固定基座方向.*跨带宽.*沿带.*不随转腰/);
  assert(axes.rgbCalls.some(x=>x.method==='fillText' && x.args[0]==='+X 远'));
  const axesRequests=axes.requests.length;
  axisSelect.value='torso_link'; axes.rgbCalls.length=0; axisSelect.listeners.change();
  assert.equal(axes.requests.length,axesRequests,'axis selection is display-only and sends no requests');
  assert.match(axes.text('hardware-coordinate-axis-status'),/机身.*随腰.*固定基座.*外参未核验.*XYZ 仍使用相机/);
  assert(axes.rgbCalls.some(x=>x.method==='lineTo' && x.args[0]===48 && x.args[1]===40), 'torso +X maps to optical -Y, not +Y');
  assert(axes.rgbCalls.some(x=>x.method==='lineTo' && x.args[0]===78 && x.args[1]===70), 'torso +Y maps to optical +X');
  const mismatched=axesFrame('session:3'); mismatched.coordinate_axes.sample_id='session:1';
  await axes.poll(mismatched); axes.load();
  assert.match(axes.text('hardware-coordinate-axis-status'),/暂不可用.*相机/);
  const wrongCamera=axesFrame('session:4'); wrongCamera.coordinate_axes.camera_serial='other-camera';
  await axes.poll(wrongCamera); axes.load();
  assert.match(axes.text('hardware-coordinate-axis-status'),/暂不可用.*相机/);
  const outward=axesFrame('session:5'); outward.coordinate_axes.rotation_camera_from_torso=[[-1,0,0],[0,1,0],[0,0,-1]];
  await axes.poll(outward); axes.rgbCalls.length=0; axes.load();
  assert(axes.rgbCalls.some(x=>x.method==='fillText' && x.args[0]==='+Z 上 ⊙'), 'toward-viewer depth uses the outward symbol');
  axes.rgbCalls.length=0; axes.advance(1500);
  assert.equal(axes.node('hardware-observation-rgb-overlay').hidden,true,'stale frames clear axes as well as target bounds');
  assert.match(axes.text('hardware-coordinate-axis-status'),/等待.*隐藏/);
  assert(!axes.rgbCalls.some(x=>x.method==='fillText'),'stale axes cannot remain drawn');
  console.log('Same-frame real RGB-D UI passed; fake HTTP and images only');
})();
