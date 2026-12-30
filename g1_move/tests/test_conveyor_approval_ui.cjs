/* Real browser UI checks; every URL is intercepted, no simulator or robot. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require('../.tools/browser/node_modules/playwright-core');
const staticDir = path.join(__dirname, '../src/g1_move/static');
const clone = value => JSON.parse(JSON.stringify(value));
const sample = i => ({time_s:i/10,tracking_time_s:i/10,stage:'tracking',status:'running',position_error_m:.04+i*.0001,orientation_error_deg:6,waist_angle_rad:-.03,waist_desired_angle_rad:-.12,bodyfront_error_deg:12});
const state = {status:'ready',stage:'natural',stage_label:'双臂自然下垂',time_s:0,tracking_time_s:0,cube_visible:false,
  config:{mode:'coordinated',profile:'constrained',motion_speed_scale:3,grasp_tcp_height_m:.08,shoulder_gap_m:.25,column_raise_m:.15,belt_height_offset_m:.085,belt_speed_m_s:.04,direction:1,lane_offset_m:0},
  limits:{arm_speed_rad_s:.45,waist_speed_rad_s:.225,motion_speed_scale:3,preparation_arm_speed_rad_s:.75,speed_scale_scope:'tracking_and_lift'},
  camera:{azimuth:135,elevation:-14,distance:2.65,lookat:[.1,0,.63]},comparison:{status:'idle'},summary:{},geometry:{belt_surface_height_m:.834},collision:{passed:true},preparation:{progress:0,target_reached:false,duration_s:8.69,speed_scale:5},playback:'paused',
  approval:{required:true,pending:false,approved:false},diagnostics:{events:[],telemetry:[]}};
(async()=>{
  const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--no-sandbox','--disable-gpu']});
  const page=await browser.newPage({viewport:{width:1440,height:1200}});
  page.setDefaultTimeout(3000);
  const posts=[], errors=[], cases=[];
  page.on('pageerror',error=>errors.push(error.message));
  await page.route('**/*',async route=>{
    const req=route.request(), pathname=new URL(req.url()).pathname;
    if(['/','/conveyor.js','/conveyor.css'].includes(pathname)) {
      const name=pathname==='/'?'conveyor.html':pathname.slice(1);
      return route.fulfill({contentType:name.endsWith('.js')?'application/javascript':name.endsWith('.css')?'text/css':'text/html',body:fs.readFileSync(path.join(staticDir,name))});
    }
    if(pathname==='/frame.jpg')return route.fulfill({contentType:'image/svg+xml',body:'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="720"><rect width="960" height="720" fill="#223333"/></svg>'});
    if(pathname==='/api/bootstrap')return route.fulfill({json:{token:'isolated-ui-test',state:clone(state)}});
    if(pathname==='/api/state')return route.fulfill({json:clone(state)});
    if(req.method()==='POST')posts.push({path:pathname,payload:req.postDataJSON()});
    if(pathname==='/api/command') {
      const action=req.postDataJSON().action;
      if(action==='approve_comparison')state.comparison={status:'running',progress:.1};
      if(action==='approve_tracking')Object.assign(state,{stage:'tracking',stage_label:'跟踪并尝试',status:'running',playback:'playing',approval:{required:true,pending:false,approved:true}});
      if(action==='configure') {
        state.config={...state.config,...req.postDataJSON().config};
        state.limits={...state.limits,motion_speed_scale:state.config.motion_speed_scale,arm_speed_rad_s:.15*state.config.motion_speed_scale,waist_speed_rad_s:.075*state.config.motion_speed_scale};
      }
      if(['configure','reset'].includes(action)) Object.assign(state,{stage:'natural',stage_label:'双臂自然下垂',status:'ready',time_s:0,tracking_time_s:0,cube_visible:false,playback:'paused',approval:{required:true,pending:false,approved:false},preparation:{progress:0,target_reached:false},collision:{passed:true}});
      return route.fulfill({json:clone(state)});
    }
    if(pathname==='/api/camera')return route.fulfill({json:req.postDataJSON()});
    return route.fulfill({status:404,json:{error:'Unexpected route '+pathname}});
  });
  try {
    await page.goto('http://conveyor-approval.test/');
    await page.waitForFunction(()=>document.getElementById('connection').textContent==='本机连接');
    assert((await page.locator('#cube-state').textContent()).includes('未出场'));
    assert.equal(await page.locator('#belt_height_offset_m').inputValue(),'0.085');
    assert((await page.locator('#geometry-line').textContent()).includes('0.834 m'));
    assert.equal(posts.length,0);cases.push('initial hidden cube and no automatic commands');
    assert.equal(await page.locator('#motion_speed_scale').inputValue(),'3');
    assert.deepEqual(await page.locator('#motion_speed_scale option').evaluateAll(options=>options.map(o=>o.value)),['1','3','5']);
    assert((await page.locator('#motion-speed-applied').textContent()).includes('档位 3'));
    assert((await page.locator('#motion-speed-applied').textContent()).includes('0.450'));
    assert((await page.locator('#motion-speed-applied').textContent()).includes('0.225'));
    assert((await page.locator('#motion-speed-stage').textContent()).includes('0.750'));
    assert((await page.locator('#motion-speed-stage').textContent()).includes('腰固定'));
    assert((await page.locator('#motion-speed-note').textContent()).includes('8.69'));
    assert((await page.locator('#motion-speed-note').textContent()).includes('动画播放独立为第一步 5×、第二步 1×'));
    assert.equal(await page.locator('label[for="motion_speed_scale"]').textContent(),'跟踪关节速度上限');
    assert((await page.locator('#motion-speed-note').textContent()).includes('档位设置转腰观察的腰部限速及第二步跟踪、抬升的关节限速'));
    assert((await page.locator('label[for="profile"]').textContent()).includes('范围'));
    cases.push('bootstrap synchronizes joint-limit tier separately from 5x/1x animation playback');
    Object.assign(state.preparation,{duration_s:9.25,speed_scale:4});state.limits.preparation_arm_speed_rad_s=.62;
    await page.waitForFunction(()=>document.getElementById('motion-speed-note').textContent.includes('9.25'));
    assert((await page.locator('#motion-speed-note').textContent()).includes('示教臂速 0.620 rad/s'));
    assert((await page.locator('#motion-speed-stage').textContent()).includes('0.620'));
    assert((await page.locator('#motion-speed-applied').textContent()).includes('档位 3'));
    Object.assign(state.preparation,{duration_s:8.69,speed_scale:5});state.limits.preparation_arm_speed_rad_s=.75;
    await page.waitForFunction(()=>document.getElementById('motion-speed-note').textContent.includes('8.69'));
    cases.push('preparation duration and arm cap follow returned state while playback remains independently labeled');
    // Missing legacy hand fields must not look like measured motion or a valid hand camera target.
    assert((await page.locator('#hand-model').textContent()).includes('G1-D + RH56H1'));
    assert.equal(await page.locator('#hand-progress').textContent(),'—');
    assert.equal(await page.locator('#hand-closure').isVisible(),false);
    assert((await page.locator('#hand-geometry-state').textContent()).includes('等待数据'));
    assert.equal(await page.locator('[data-camera="hand"]').isDisabled(),true);
    cases.push('legacy state without hand telemetry stays unknown and disables hand closeup');
    state.hand_model={name:'G1-D + RH56H1',articulation:'approximate_joint_animation',kinematics_verified:false,contact_dynamics:false};
    state.hand={close_fraction:.375,target_width_m:.045,phase:'closing',hold_elapsed_s:0,ready_to_capture:false};
    state.tcp_position_m=[.28,.19,.93];
    await page.waitForFunction(()=>document.getElementById('hand-progress').textContent==='37.5%');
    assert.equal(await page.locator('#hand-closure').getAttribute('value'),'37.5');
    assert((await page.locator('#hand-target-width').textContent()).includes('45.0 mm'));
    assert((await page.locator('#hand-phase').textContent()).includes('闭合'));
    assert((await page.locator('#hand-model-note').textContent()).includes('近似'));
    assert((await page.locator('#hand-model-note').textContent()).includes('未验证'));
    assert((await page.locator('#hand-target-note').textContent()).includes('不代表实测开口'));
    assert.equal(posts.length,0);cases.push('hand progress and commanded width are shown without inventing measured grasp proof');
    state.hand={close_fraction:1,target_width_m:.045,phase:'holding',hold_elapsed_s:.18,ready_to_capture:false};
    await page.waitForFunction(()=>document.getElementById('hand-phase').textContent.includes('保持'));
    assert((await page.locator('#hand-hold').textContent()).includes('0.18 s'));
    assert((await page.locator('#capture-state').textContent()).includes('闭合保持'));
    assert((await page.locator('#hand-ready').textContent()).includes('未完成'));
    state.hand={close_fraction:1,target_width_m:.045,phase:'held',hold_elapsed_s:.3,ready_to_capture:true};
    state.capture={captured:false,hand_geometry:{geometry_ready:false,finger_min_distances_m:{index:.002,middle:.009,thumb:.003},minimum_hand_cube_distance_m:.001,maximum_finger_gap_m:.005,maximum_geometry_overlap_m:.002}};
    await page.waitForFunction(()=>document.getElementById('hand-ready').textContent.includes('已完成'));
    assert((await page.locator('#hand-ready').textContent()).includes('闭合保持'));
    assert((await page.locator('#hand-geometry-state').textContent()).includes('未满足'));
    assert((await page.locator('#hand-geometry-distances').textContent()).includes('中指 9.0 mm'));
    assert((await page.locator('#capture-state').textContent()).includes('尚未捕获'));
    assert(!(await page.locator('#hand-ready').textContent()).includes('可捕获'));
    assert((await page.locator('#hand-model-note').textContent()).includes('接触抓持未验证'));
    cases.push('closed hold completion does not imply finger enclosure or capture');
    state.capture.hand_geometry={geometry_ready:false,reason:'Fingers have not closed yet'};
    await page.waitForFunction(()=>document.getElementById('hand-geometry-state').textContent.includes('待闭合'));
    assert.equal(await page.locator('#hand-geometry-distances').isVisible(),false);
    state.capture.hand_geometry={geometry_ready:true,finger_min_distances_m:{index:.002,middle:.004,thumb:.003},minimum_hand_cube_distance_m:-.001,maximum_finger_gap_m:.005,maximum_geometry_overlap_m:.002};
    await page.waitForFunction(()=>document.getElementById('hand-geometry-state').textContent==='指间几何：满足');
    assert((await page.locator('#hand-geometry-distances').textContent()).includes('整手最小 −1.0 mm'));
    assert((await page.locator('#hand-geometry-note').textContent()).includes('全局捕获判据'));
    assert((await page.locator('#capture-state').textContent()).includes('尚未捕获'));
    cases.push('finger geometry shows wait and signed distances while global capture remains separate');
    await page.locator('[data-camera="hand"]').click();
    await page.waitForTimeout(200);
    assert.equal(posts.length,1);assert.equal(posts[0].path,'/api/camera');
    assert.deepEqual(posts[0].payload,{azimuth:135,elevation:-15,distance:.6,lookat:[.28,.19,.93]});
    assert.equal(state.stage,'natural');assert.equal(state.approval.approved,false);
    state.tcp_position_m=[.3,.1,1.02];
    await page.waitForTimeout(350);
    assert.equal(posts.length,1); // Closeup is an explicit one-shot view; no automatic camera following.
    await page.locator('[data-camera="reset"]').click();await page.waitForTimeout(200);
    assert.deepEqual(posts.at(-1).payload,{azimuth:135,elevation:-14,distance:2.65,lookat:[.1,0,.63]});
    posts.length=0;cases.push('hand closeup and reset only change camera, leaving robot and approval untouched');
    Object.assign(state,{stage:'awaiting_approval',stage_label:'等待批准第二步',status:'awaiting_approval',time_s:30,cube_visible:true,preparation:{progress:1,target_reached:true},approval:{required:true,pending:true,approved:false},comparison:{status:'awaiting_approval',progress:.5}});
    await page.waitForFunction(()=>!document.getElementById('approve-tracking').hidden);
    assert.equal(await page.locator('#start').isDisabled(),true);assert.equal(await page.locator('#step').isDisabled(),true);
    assert((await page.locator('#run-reason').textContent()).includes('等待你批准'));
    assert.equal(await page.locator('#metric-progress').textContent(),'待批准');
    assert((await page.locator('#cube-state').textContent()).includes('机器人左端'));
    assert(!((await page.locator('#stage-description').textContent()).includes('持续跟踪')));
    assert.equal(posts.length,0);cases.push('awaiting approval freezes normal controls and explains stationary left-end spawn');
    await page.locator('#approve-comparison').click();
    await page.waitForFunction(()=>document.getElementById('approve-comparison').hidden);
    assert.deepEqual(posts.map(p=>p.payload.action),['approve_comparison']);
    assert.equal(await page.locator('#approve-tracking').isVisible(),true);cases.push('comparison approval is separate from main episode');
    await page.locator('#approve-tracking').click();
    await page.waitForFunction(()=>document.getElementById('approve-tracking').hidden);
    assert.deepEqual(posts.map(p=>p.payload.action),['approve_comparison','approve_tracking']);cases.push('main approval sends only explicit approve_tracking');
    assert((await page.locator('#motion-speed-stage').textContent()).includes('第二步'));
    assert((await page.locator('#motion-speed-stage').textContent()).includes('0.450'));
    Object.assign(state,{status:'blocked',stage:'tracking',playback:'paused',time_s:31.94,tracking_time_s:1.94,
      collision:{passed:false,motion_blocked:true,rejected_proposal:true,world_collisions:[{link:'left_wrist_pitch_link',obstacle:'work_table',penetration_m:.0023}],self_collisions:[{links:['baselineA','baselineB'],penetration_m:.05}],new_or_worsened_self_collisions:[]},
      diagnostics:{events:[{id:1,time_s:30,tracking_time_s:0,level:'info',code:'approved',message:'第二步已获批准',details:{}},{id:2,time_s:31.94,tracking_time_s:1.94,level:'error',code:'collision_blocked',message:'动作提案已拒绝',details:{link:'left_wrist_pitch_link',obstacle:'work_table',penetration_m:.0023}}],telemetry:Array.from({length:610},(_,i)=>sample(i))}});
    await page.waitForFunction(()=>document.getElementById('run-reason').textContent.includes('left_wrist_pitch_link'));
    const blocked=await page.locator('#run-reason').textContent();
    assert(blocked.includes('work_table'));assert(blocked.includes('2.3 mm'));assert(blocked.includes('拒绝'));assert(blocked.includes('重置'));
    assert(!(await page.locator('#stage-description').textContent()).includes('持续跟踪'));
    assert.equal(await page.locator('#start').isDisabled(),true);cases.push('blocked proposal shows exact collision and penetration instead of running copy');
    const detail=page.locator('#diagnostic-events details').last();await detail.locator('summary').click();
    assert((await detail.textContent()).includes('penetration_m'));
    await page.waitForTimeout(650);assert.equal(await detail.getAttribute('open'),'');
    assert((await page.locator('#telemetry-count').textContent()).includes('600'));
    assert.equal(await page.locator('a[href="/api/logs"]').count(),1);cases.push('event details remain open across polls, telemetry bounded to 600 and logs downloadable');
    state.collision={passed:false,motion_blocked:true,world_collisions:[],self_collisions:[{links:['baselineA','baselineB'],penetration_m:.05}],new_or_worsened_self_collisions:[{links:['left_forearm','torso'],penetration_m:.0031}]};
    await page.waitForFunction(()=>document.getElementById('run-reason').textContent.includes('left_forearm'));
    assert(!(await page.locator('#run-reason').textContent()).includes('baselineA'));cases.push('new self collision takes precedence over initial overlap');
    state.collision={passed:false,motion_blocked:true,world_collisions:[{link:'raw_false_positive',obstacle:'work_table',penetration_m:.05}],motion_world_collisions:[],new_or_worsened_self_collisions:[],mesh_blocking_collisions:[{hand:'left_hand',obstacle:'work_table',minimum_distance_m:.0012}]};
    await page.waitForFunction(()=>document.getElementById('run-reason').textContent.includes('网格间隙'));
    const narrowed=await page.locator('#run-reason').textContent();
    assert(narrowed.includes('1.2 mm'));assert(narrowed.includes('2 mm'));assert(!narrowed.includes('raw_false_positive'));
    assert(!(await page.locator('#collision-state').textContent()).includes('raw_false_positive'));cases.push('mesh clearance decision supersedes rejected raw sphere false positive');
    await page.setViewportSize({width:390,height:844});await page.waitForTimeout(150);
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));cases.push('mobile layout contains long diagnostic rows');
    await page.locator('#belt_height_offset_m').fill('.06');
    const tableConfigResponse=page.waitForResponse(response=>new URL(response.url()).pathname==='/api/command');
    await page.locator('#config-form button[type=submit]').click();
    await tableConfigResponse;
    await page.waitForFunction(()=>document.getElementById('motion-speed-stage').textContent.includes('第一步'));
    assert.equal(posts.at(-1).payload.action,'configure');assert.equal(posts.at(-1).payload.config.belt_height_offset_m,.06);cases.push('table height follows API default and sends explicit configured offset');
    assert.deepEqual(errors,[]);assert.equal(posts.length,3);
    assert.equal(posts.at(-1).payload.config.motion_speed_scale,3);
    for(const scale of [1,5]) {
      Object.assign(state,{stage:'tracking',status:'running',playback:'paused',approval:{required:true,pending:false,approved:true}});
      await page.waitForFunction(()=>document.getElementById('motion-speed-stage').textContent.includes('第二步'));
      const appliedText=await page.locator('#motion-speed-applied').textContent(), count=posts.length;
      await page.locator('#motion_speed_scale').selectOption(String(scale));
      await page.waitForResponse(response=>new URL(response.url()).pathname==='/api/state');
      assert.equal(posts.length,count,'Unapplied selector changes must not send commands');
      assert.equal(await page.locator('#motion-speed-applied').textContent(),appliedText);
      const response=page.waitForResponse(response=>new URL(response.url()).pathname==='/api/command');
      await page.locator('#config-form button[type=submit]').click();await response;
      await page.waitForFunction(scale=>document.getElementById('motion-speed-applied').textContent.includes(`档位 ${scale}`),scale);
      assert.equal(posts.at(-1).payload.config.motion_speed_scale,scale);
      assert.equal(typeof posts.at(-1).payload.config.motion_speed_scale,'number');
      assert.equal(state.approval.approved,false);assert.equal(state.stage,'natural');
      assert.equal(await page.locator('#approve-tracking').isVisible(),false);
      assert((await page.locator('#motion-speed-stage').textContent()).includes('0.750'));
    }
    await page.locator('#motion_speed_scale').selectOption('3');
    const resetResponse=page.waitForResponse(response=>new URL(response.url()).pathname==='/api/command');
    await page.locator('#reset').click();await resetResponse;
    await page.waitForFunction(()=>document.getElementById('motion_speed_scale').value==='5');
    assert.equal(state.approval.approved,false);
    assert.equal(posts.at(-1).payload.action,'reset');
    cases.push('1/3/5 scale payloads are numeric; draft changes stay unapplied and configure/reset use server state while revoking approval');
    await page.setViewportSize({width:1440,height:1400});await page.waitForTimeout(150);
    await page.screenshot({path:'/tmp/conveyor-approval-ui.png',fullPage:true});
    await page.locator('.hand-action').screenshot({path:'/tmp/conveyor-hand-geometry-ui.png'});
    console.log(JSON.stringify({passed:cases.length,cases,page_errors:errors,explicit_commands:posts.map(p=>p.payload.action)},null,2));
  } finally {await browser.close();}
})().catch(error=>{console.error(error);process.exit(1)});
