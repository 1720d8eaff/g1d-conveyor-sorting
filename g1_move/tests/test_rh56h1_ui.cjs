/* Read-only RH56H1 telemetry checks in a real browser. All requests intercepted. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('../.tools/browser/node_modules/playwright-core');
const staticDir = path.join(__dirname, '../src/g1_move/static');
let stateRequestFails = false;
const state = {
  status:'awaiting_approval', stage:'awaiting_approval', stage_label:'等待批准第二步',
  time_s:8.69, tracking_time_s:0, cube_visible:true, playback:'paused',
  config:{mode:'coordinated',profile:'constrained',grasp_tcp_height_m:.08,shoulder_gap_m:.25,column_raise_m:.15,belt_height_offset_m:.085,belt_speed_m_s:.04,direction:1,lane_offset_m:0},
  camera:{azimuth:135,elevation:-14,distance:2.65,lookat:[.1,0,.63]},
  approval:{required:true,pending:true,approved:false}, preparation:{progress:1,target_reached:true},
  collision:{passed:true},comparison:{status:'idle'},diagnostics:{events:[],telemetry:[]},
  hand_model:{name:'G1-D + RH56H1',kinematics_verified:false,contact_dynamics:false},
  hand:{close_fraction:0,target_width_m:.07,phase:'open',hold_elapsed_s:0,ready_to_capture:false}
};
(async()=>{
  const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--no-sandbox','--disable-gpu']});
  const page=await browser.newPage({viewport:{width:1440,height:1200}});
  page.setDefaultTimeout(2500);
  const errors=[],posts=[],cases=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.route('**/*',async route=>{
    const request=route.request(), pathname=new URL(request.url()).pathname;
    if(['/','/conveyor.js','/conveyor.css'].includes(pathname)){
      const name=pathname==='/'?'conveyor.html':pathname.slice(1);
      return route.fulfill({body:fs.readFileSync(path.join(staticDir,name)),contentType:name.endsWith('.js')?'application/javascript':name.endsWith('.css')?'text/css':'text/html'});
    }
    if(pathname==='/frame.jpg') return route.fulfill({body:'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="720"/>',contentType:'image/svg+xml'});
    if(pathname==='/api/bootstrap') return route.fulfill({json:{token:'isolated-hand-ui',state}});
    if(pathname==='/api/state') return stateRequestFails ? route.fulfill({status:503,json:{error:'Simulated feedback unavailable'}}) : route.fulfill({json:state});
    if(request.method()==='POST') posts.push({path:pathname,body:request.postDataJSON()});
    return route.fulfill({status:404,json:{error:'Unexpected route '+pathname}});
  });
  try {
    await page.goto('http://rh56h1-ui.test/');
    await page.waitForFunction(()=>document.getElementById('connection').textContent==='本机连接');
    assert.equal(await page.locator('#motion_speed_scale').inputValue(),'1');
    assert((await page.locator('#motion-speed-applied').textContent()).includes('档位 1'));
    assert((await page.locator('#motion-speed-note').textContent()).includes('8.69'));
    assert((await page.locator('#motion-speed-note').textContent()).includes('5×'));
    // Missing fields must not manufacture six zero-valued encoder/force readings.
    assert.equal(await page.locator('#hand-interface').count(),1,'Missing read-only hand interface panel');
    assert((await page.locator('#hand-feedback-state').textContent()).includes('等待'));
    assert.equal(await page.locator('#hand-channel-rows tr').count(),6);
    assert.equal(await page.locator('#hand-channel-rows [data-field="actual_angles"]').allTextContents().then(v=>v.every(x=>x==='—')),true);
    assert.equal(await page.locator('#hand-physics').isVisible(),false);
    cases.push('legacy states keep feedback unknown without claiming physics');

    state.hand_interface={model:'RH56H1',profile:'H1_V1.2',transport:'in_process_sim',angle_unit:'0.1_degree',
      channel_order:['pinky','ring','middle','index','thumb_flexion','thumb_abduction'],
      target_angles:[1690,-1,1491,1307,1350,880],actual_angles:[1687,null,1486,1311,1350,881],
      speeds:[2000,0,1200,1500,900,15],force_limits_g:[200,null,350,400,250,null],forces_g:[0,null,18.2,40,1.5,null],
      status_codes:[2,null,1,3,0,null],error_codes:[0,null,0,0,0,null],feedback_fresh:true,feedback_age_s:.012,hardware_connected:false};
    state.hand_physics={enabled:true,model_joint_count:10,actuator_count:6,cube_free_body:true,object_welded:false,contact_count:3,
      opposing_contact:true,normal_force_n:2.75,relative_speed_m_s:.003,slip_detected:false,parameters_verified:false};
    state.hand_model.contact_dynamics=true;
    await page.waitForFunction(()=>document.getElementById('hand-feedback-state').textContent.includes('新鲜'));
    const index=page.locator('#hand-channel-rows tr[data-channel="index"]');
    assert.equal(await index.locator('[data-field="target_angles"]').textContent(),'1307');
    assert.equal(await index.locator('[data-field="actual_angles"]').textContent(),'1311');
    assert.equal(await index.locator('[data-field="speeds"]').textContent(),'1500');
    assert((await index.locator('[data-field="status_codes"]').textContent()).includes('力控到位'));
    assert((await page.locator('#hand-channel-rows tr[data-channel="ring"] [data-field="target_angles"]').textContent()).includes('保持'));
    assert.equal(await page.locator('#hand-channel-rows tr[data-channel="thumb_abduction"] [data-field="forces_g"]').textContent(),'—');
    assert((await page.locator('#hand-interface-meta').textContent()).includes('H1_V1.2'));
    assert((await page.locator('#hand-interface-note').textContent()).includes('0.1°'));
    assert((await page.locator('#hand-interface-note').textContent()).includes('仿真反馈'));
    assert((await page.locator('#hand-feedback-age').textContent()).includes('12.0 ms'));
    assert((await page.locator('#hand-hardware-state').textContent()).includes('未连接'));
    assert.equal(await page.locator('#approve-tracking').isVisible(),true);
    assert.equal(await page.locator('#start').isDisabled(),true);
    assert.equal(posts.length,0);
    cases.push('six channels preserve raw H1 units, nulls, negative hold sentinel and approval');

    state.hand_interface.active=false;state.hand_interface.feedback_fresh=false;
    await page.waitForFunction(()=>document.getElementById('hand-feedback-state').textContent.includes('待第二步激活'));
    assert(!(await page.locator('#hand-interface').getAttribute('class')).includes('stale'));
    assert((await page.locator('#hand-interface-note').textContent()).includes('H1 FORCE_ACT 标定待核实'));
    assert((await page.locator('.hand-channel-table thead').textContent()).includes('反馈接触等效 gf'));
    state.hand_interface.active=true;state.hand_interface.feedback_fresh=true;
    await page.waitForFunction(()=>document.getElementById('hand-feedback-state').textContent.includes('新鲜'));
    cases.push('inactive preparation feedback is waiting for stage two, with explicit equivalent-force units');

    state.comparison={status:'complete',results:[{mode:'coordinated',outcome:'lifted_contact',final_state:{contact_dynamics_enabled:true,capture:{captured:true,lift_height_m:.05}}}]};
    await page.waitForFunction(()=>document.getElementById('comparison').textContent.includes('接触仿真'));
    assert(!(await page.locator('#comparison').textContent()).includes('代理'));
    cases.push('contact comparison uses compact backend dynamics flag without claiming proxy capture');

    assert((await page.locator('#hand-physics-model').textContent()).includes('10'));
    assert((await page.locator('#hand-contact-state').textContent()).includes('3'));
    assert((await page.locator('#hand-contact-state').textContent()).includes('对向'));
    assert((await page.locator('#hand-contact-force').textContent()).includes('2.75 N'));
    assert((await page.locator('#hand-contact-speed').textContent()).includes('3.0 mm/s'));
    assert((await page.locator('#hand-object-constraint').textContent()).includes('无焊接'));
    assert((await page.locator('#hand-model-note').textContent()).includes('接触动力学'));
    assert(!(await page.locator('#simulation-mode-note').textContent()).includes('无手指接触'));
    assert(!(await page.locator('#simulation-notice-copy').textContent()).includes('附着'));
    cases.push('physical contact branch shows force, slip and free-body constraints without proxy copy');

    state.hand_interface.grasp_control={phase:'contact_seating',pause_lift_requested:false,
      channels:{middle:{phase:'slow_search'},index:{phase:'contact_seating'},thumb_flexion:{phase:'contact_seating'}}};
    await page.waitForFunction(()=>document.getElementById('hand-grasp-action').textContent.includes('接触后低速座稳'));
    assert((await page.locator('#hand-finger-actions').textContent()).includes('中指：慢速搜触'));
    assert((await page.locator('#hand-finger-actions').textContent()).includes('拇指屈曲：接触后低速座稳'));
    state.hand_interface.grasp_control.phase='bounded_recovery';state.hand_interface.grasp_control.pause_lift_requested=true;
    await page.waitForFunction(()=>document.getElementById('hand-grasp-action').textContent.includes('暂缓抬升'));
    assert.equal(posts.length,0);
    cases.push('per-finger phases and slip pause are visible without issuing commands');

    state.hand_interface.feedback_fresh=false;state.hand_interface.feedback_age_s=.75;
    state.hand_interface.error_codes[3]=4;state.hand_interface.status_codes[3]=5;
    state.hand_physics.slip_detected=true;
    await page.waitForFunction(()=>document.getElementById('hand-feedback-state').textContent.includes('陈旧'));
    assert((await page.locator('#hand-interface').getAttribute('class')).includes('stale'));
    assert((await page.locator('#hand-feedback-age').textContent()).includes('750.0 ms'));
    assert((await index.locator('[data-field="status_codes"]').textContent()).includes('电流保护'));
    assert.equal(await index.locator('[data-field="error_codes"]').textContent(),'4');
    assert((await index.getAttribute('class')).includes('fault'));
    assert((await page.locator('#hand-slip-state').textContent()).includes('检测到滑移'));
    assert.equal(posts.length,0);
    cases.push('stale feedback and fault or slip warnings remain read-only');

    Object.assign(state,{status:'running',stage:'lifting',playback:'playing',approval:{required:true,pending:false,approved:true},capture:{captured:true,lift_height_m:.025}});
    state.hand.phase='captured';
    await page.waitForFunction(()=>document.getElementById('stage-description').textContent.includes('接触'));
    assert(!(await page.locator('#stage-description').textContent()).includes('相对位姿'));
    assert(!(await page.locator('#capture-state').textContent()).includes('相对位姿'));
    assert(!(await page.locator('#capture-state').textContent()).includes('几何捕获'));
    Object.assign(state,{status:'finished',stage:'done',playback:'paused',terminal_reason:'lifted_contact'});
    await page.waitForFunction(()=>document.getElementById('reason-title').textContent.includes('接触抬升'));
    state.terminal_reason='contact_lost';
    await page.waitForFunction(()=>document.getElementById('reason-title').textContent.includes('接触丢失'));
    cases.push('physical capture and terminal reasons do not claim welded following');

    state.hand_interface.actual_angles=[null,null,null,null,null,null];
    state.hand_interface.feedback_age_s=null;state.hand_interface.feedback_fresh=null;
    state.hand_physics.normal_force_n=null;state.hand_physics.relative_speed_m_s=null;state.hand_physics.opposing_contact=null;state.hand_physics.slip_detected=null;
    await page.waitForFunction(()=>document.getElementById('hand-contact-force').textContent==='—');
    assert.equal(await page.locator('#hand-contact-speed').textContent(),'—');
    assert.equal(await page.locator('#hand-feedback-age').textContent(),'—');
    assert((await page.locator('#hand-feedback-state').textContent()).includes('未知'));
    assert(!(await page.locator('#hand-slip-state').textContent()).includes('未检测'));
    cases.push('missing physical readings never turn into zero or no-slip claims');

    state.hand_interface.feedback_fresh=true;state.hand_interface.feedback_age_s=.01;
    await page.waitForFunction(()=>document.getElementById('hand-feedback-state').textContent.includes('新鲜'));
    stateRequestFails=true;
    await page.waitForFunction(()=>document.getElementById('connection').textContent==='连接中断');
    assert((await page.locator('#hand-interface').getAttribute('class')).includes('stale'));
    assert((await page.locator('#hand-feedback-state').textContent()).includes('连接中断'));
    assert(!(await page.locator('#hand-feedback-state').textContent()).includes('新鲜'));
    stateRequestFails=false;
    await page.waitForFunction(()=>document.getElementById('hand-feedback-state').textContent.includes('新鲜'));
    cases.push('service failure cannot leave an old encoder frame labelled fresh');

    await page.setViewportSize({width:390,height:844});await page.waitForTimeout(200);
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    const scroll=await page.locator('.hand-channel-scroll').evaluate(el=>{el.scrollLeft=1000;return el.scrollLeft;});
    assert(scroll>0);
    assert.equal(await page.locator('#belt_speed_cm_s').getAttribute('min'),'2');
    assert.equal(await page.locator('#belt_speed_cm_s').getAttribute('max'),'20');
    assert.equal(posts.length,0);assert.deepEqual(errors,[]);
    cases.push('mobile table scrolls internally, speed range and read-only behavior remain intact');
    await page.setViewportSize({width:1440,height:1200});
    await page.locator('#hand-interface').screenshot({path:'/tmp/rh56h1-interface-ui.png'});
    console.log(JSON.stringify({passed:cases.length,cases,page_errors:errors,commands:posts},null,2));
  } finally {await browser.close();}
})().catch(error=>{console.error(error);process.exit(1)});
