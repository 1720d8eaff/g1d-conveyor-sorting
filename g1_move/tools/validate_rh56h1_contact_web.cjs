// Real browser acceptance for the contact model on the isolated local service.
// Never run this approval test against the user's 8774/8775 episodes.
const {chromium} = require('../.tools/browser/node_modules/playwright-core');
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');

(async () => {
  const base = (process.env.G1_CONVEYOR_URL || 'http://127.0.0.1:8776').replace(/\/$/, '');
  const target = new URL(base);
  assert(['127.0.0.1', 'localhost'].includes(target.hostname) && target.protocol === 'http:' && target.port === '8776',
    'Only the isolated local simulation on port 8776 may receive test approval');
  const stamp = new Date().toISOString().replace(/[-:]/g, '').replace(/\.\d+Z$/, 'Z');
  const out = path.resolve(process.argv[2] || `runs/rh56h1_contact_browser_${stamp}`);
  const finalizeReset = process.env.G1_CONVEYOR_FINALIZE_RESET === '1';
  if(finalizeReset) assert(process.argv[2], 'Reset recovery requires the original successful episode evidence directory');
  fs.mkdirSync(out, {recursive:true});
  console.log(JSON.stringify({artifacts:out,base}));
  const save = (name, value) => fs.writeFileSync(path.join(out, name), JSON.stringify(value,null,2));
  const browser = await chromium.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--no-sandbox','--disable-gpu']});
  const page = await browser.newPage({viewport:{width:1440,height:1100}});
  page.setDefaultTimeout(20000);
  const checks=[], errors=[];
  page.on('pageerror', error => errors.push(String(error)));
  const state = async () => {
    const response = await page.request.get(base+'/api/state');
    assert.equal(response.status(),200);
    return response.json();
  };
  const nextState = async (timeout=30000) => {
    const response = await page.waitForResponse(r=>r.url()===base+'/api/state' && r.request().method()==='GET', {timeout});
    assert.equal(response.status(),200);
    const current = await response.json();
    assert(!current.service_error,current.service_error);
    return current;
  };
  const waitState = async (label,predicate,timeout=360000) => {
    const deadline=Date.now()+timeout;
    let nextNotice=0;
    while(Date.now()<deadline) {
      const current=await nextState(Math.min(30000,deadline-Date.now()));
      if(predicate(current)) return current;
      if(Date.now()>=nextNotice) {
        console.log(JSON.stringify({waiting:label,time_s:current.time_s,tracking_time_s:current.tracking_time_s,
          stage:current.stage,status:current.status,hand:current.hand?.phase,contacts:current.hand_physics?.contact_count}));
        nextNotice=Date.now()+10000;
      }
    }
    throw new Error('Timed out: '+label);
  };
  const command = async selector => {
    const [response]=await Promise.all([
      page.waitForResponse(r=>r.url()===base+'/api/command' && r.request().method()==='POST'),page.click(selector)]);
    assert.equal(response.status(),200,await response.text());
    return response.json();
  };
  const cameraAction = async action => {
    const before=await page.evaluate(()=>window.acceptanceFrameCount);
    const [response]=await Promise.all([
      page.waitForResponse(r=>r.url()===base+'/api/camera' && r.request().method()==='POST'),action()]);
    assert.equal(response.status(),200);
    // Wait for fresh image loads rather than assuming rendering finishes in a fixed delay.
    await page.waitForFunction(count=>window.acceptanceFrameCount>=count+2 && document.getElementById('frame').naturalWidth>0,before);
    return response.json();
  };
  const view = name => cameraAction(()=>page.click(`[data-camera="${name}"]`));
  const freezeFields=['time_s','tracking_time_s','joint_positions','cube_position_m','approval','hand'];
  const frozenForPolls = async (reference,count=3) => {
    for(let i=0;i<count;i++) {
      const current=await nextState();
      for(const key of freezeFields) assert.deepEqual(current[key],reference[key],`Paused/gated ${key} changed`);
    }
  };
  try {
    await page.goto(base);
    await page.waitForFunction(()=>document.getElementById('connection').textContent==='本机连接' && document.getElementById('frame').naturalWidth>0);
    await page.evaluate(()=>{window.acceptanceFrameCount=0;document.getElementById('frame').addEventListener('load',()=>window.acceptanceFrameCount++);});
    if(finalizeReset) {
      // Preserve the first failure and successful grasp evidence. Never repeat or
      // silently claim the original episode passed its failed reset operation.
      const previous=JSON.parse(fs.readFileSync(path.join(out,'failure.json')));
      const report=JSON.parse(fs.readFileSync(path.join(out,'report.json')));
      const terminal=JSON.parse(fs.readFileSync(path.join(out,'terminal.json')));
      assert(previous.error.includes('snapshot time precedes latest feedback'));
      assert.equal(previous.checks.length,6);
      assert.equal(terminal.terminal_reason,'lifted_contact');
      assert.equal(report.schema_version,5);
      const before=await state();
      const reset=await command('#reset');
      assert.equal(reset.stage,'natural');assert.equal(reset.time_s,0);assert.equal(reset.tracking_time_s,0);
      assert.equal(reset.approval.approved,false);assert.equal(reset.approval.pending,false);
      assert.equal(reset.cube_visible,false);assert.equal(reset.capture.captured,false);assert.equal(reset.hand_interface.active,false);
      assert.equal(reset.hand_interface.hardware_connected,false);assert.equal(reset.hand_physics.object_welded,false);
      await frozenForPolls(reset);
      await page.waitForFunction(()=>document.getElementById('hand-feedback-state').textContent.includes('待第二步激活'));
      assert(!(await page.locator('#hand-interface').getAttribute('class')).includes('stale'));
      assert.deepEqual(errors,[]);assert.deepEqual(previous.page_errors,[]);
      save('reset.json',reset);
      await page.screenshot({path:path.join(out,'reset_after_fix.png'),fullPage:true});
      const trace=report.episode_trace;
      const arm=Object.keys(trace[0].joint_positions).filter(n=>/^(left|right)_(shoulder|elbow|wrist)/.test(n));
      let maxArm=0,maxWaist=0,maxLag=0;
      for(let i=0;i<trace.length;i++) {
        const s=trace[i];
        s.hand_interface.actual_angles.forEach((v,j)=>{if(Number.isFinite(v)) maxLag=Math.max(maxLag,Math.abs(v-s.hand_interface.target_angles[j]));});
        if(i && s.time_s>trace[i-1].time_s) {
          const p=trace[i-1],dt=s.time_s-p.time_s;
          for(const n of arm) maxArm=Math.max(maxArm,Math.abs(s.joint_positions[n]-p.joint_positions[n])/dt);
          maxWaist=Math.max(maxWaist,Math.abs(s.joint_positions.torso_Joint-p.joint_positions.torso_Joint)/dt);
        }
      }
      const result={at:new Date().toISOString(),base,artifacts:out,passed:previous.checks.length+1,
        checks:[...previous.checks,'after backend reset fix: browser reset succeeds, clears approval/capture and leaves inactive hand feedback'],
        page_errors:errors,hardware_enabled:false,physical_grasp_verified:false,schema_version:report.schema_version,
        outcome:terminal.terminal_reason,lift_height_m:terminal.capture.lift_height_m,preparation_time_s:terminal.preparation.duration_s,
        tracking_time_s:terminal.tracking_time_s,trace_samples:trace.length,max_arm_speed_rad_s:maxArm,max_waist_speed_rad_s:maxWaist,
        max_command_feedback_gap_raw:maxLag,max_contact_count:Math.max(...trace.map(s=>s.hand_physics.contact_count)),
        max_contact_normal_force_n:Math.max(...trace.map(s=>s.hand_physics.normal_force_n)),
        reset_recovery:{original_attempt_failed:true,first_failure_artifact:'failure.json',
          episode_rerun:false,after_fix_before_reset:{stage:before.stage,time_s:before.time_s,approval:before.approval},
          same_terminal_episode:before.time_s===terminal.time_s && before.stage===terminal.stage,
          note:'Grasp evidence was preserved before fixing reset; recovered reset is a separate browser check. Backend regression must cover nonzero prior feedback time.'}};
      save('acceptance.json',result);console.log(JSON.stringify(result,null,2));
      return;
    }
    const initial=await state();
    assert.equal(initial.stage,'natural','Start from a fresh independent episode; the validator never silently resets a previous result');
    assert.equal(initial.time_s,0);assert.equal(initial.cube_visible,false);assert.equal(initial.tracking_time_s,0);
    assert.equal(initial.hardware_enabled,false);assert.equal(initial.physical_grasp_verified,false);
    assert.equal(initial.approval.approved,false);assert.equal(initial.hand_interface.active,false);
    assert.equal(initial.hand_interface.hardware_connected,false);
    assert.equal(initial.hand_model.original_cad_preserved,true);assert.equal(initial.hand_model.kinematics_verified,false);
    assert.equal(initial.hand_model.contact_dynamics,true);
    assert.equal(initial.hand_physics.model_joint_count,10);assert.equal(initial.hand_physics.actuator_count,6);
    assert.equal(Object.keys(initial.joint_positions).filter(n=>n.startsWith('left_h1_')).length,10);
    assert.equal(initial.hand_interface.channel_order.length,6);
    assert.equal(initial.hand_physics.cube_free_body,true);assert.equal(initial.hand_physics.object_welded,false);
    assert.equal(initial.config.belt_speed_m_s,.04);
    assert.equal(await page.locator('#belt_speed_cm_s').getAttribute('min'),'2');
    assert.equal(await page.locator('#belt_speed_cm_s').getAttribute('max'),'20');
    assert((await page.locator('#hand-feedback-state').textContent()).includes('待第二步激活'));
    assert(!(await page.locator('#hand-interface').getAttribute('class')).includes('stale'));
    assert((await page.locator('#hand-interface-note').textContent()).includes('H1 FORCE_ACT 标定待核实'));
    assert(await page.locator('#config-form').evaluate(form=>form.checkValidity()));
    save('initial.json',initial);
    checks.push('natural initial state; hidden cube; original H1 CAD; 10 simulated joints / 6 drives; inactive stage-two feedback; 2–20 cm/s form');

    for(const preset of ['side','top','front']) {
      await view(preset);assert.equal((await state()).render.error,null);
    }
    const beforeCamera=(await state()).camera;
    const viewport=page.locator('#camera-viewport');
    await viewport.scrollIntoViewIfNeeded();
    const box=await viewport.boundingBox(), x=box.x+box.width/2, y=box.y+box.height/2;
    await cameraAction(async()=>{await page.mouse.move(x,y);await page.mouse.down();await page.mouse.move(x+65,y+20,{steps:6});await page.mouse.up();});
    const orbit=(await state()).camera;assert.notEqual(orbit.azimuth,beforeCamera.azimuth);
    await cameraAction(async()=>{await page.mouse.move(x,y);await page.mouse.down({button:'right'});await page.mouse.move(x+35,y-20,{steps:6});await page.mouse.up({button:'right'});});
    assert.notDeepEqual((await state()).camera.lookat,orbit.lookat);
    await cameraAction(()=>page.mouse.wheel(0,-120));
    assert((await state()).camera.distance<orbit.distance);
    assert.deepEqual((await state()).joint_positions,initial.joint_positions);
    await view('reset');
    checks.push('front/side/top presets and real pointer orbit/pan/zoom/reset preserve robot state');

    await command('#start');
    const waiting=await waitState('full original taught preparation',s=>{
      assert.notEqual(s.status,'blocked',s.block_reason);
      return s.status==='awaiting_approval';
    });
    assert(Number.isFinite(initial.preparation.duration_s) && initial.preparation.duration_s>0);
    assert(Math.abs(waiting.time_s-initial.preparation.duration_s)<1e-8);
    assert.equal(waiting.preparation.duration_s,initial.preparation.duration_s);
    assert.equal(waiting.preparation.point_count,245);assert.equal(waiting.preparation.target_reached,true);
    assert.equal(waiting.tracking_time_s,0);assert.equal(waiting.cube_visible,true);assert.equal(waiting.playback,'paused');
    assert.equal(waiting.spawn.entry_side,'robot_left');assert(waiting.spawn.direction_world[1]<0);
    assert(waiting.cube_position_m[1]>waiting.geometry.initial_torso_position_m[1]);
    assert.deepEqual(waiting.approval,{required:true,pending:true,approved:false});
    await page.waitForFunction(()=>!document.getElementById('approve-tracking').hidden);
    assert(await page.locator('#start').isDisabled());assert(await page.locator('#step').isDisabled());
    assert((await page.locator('#hand-feedback-state').textContent()).includes('待第二步激活'));
    const token=(await (await page.request.get(base+'/api/bootstrap')).json()).token;
    for(const action of ['start','step']) {
      const rejected=await page.request.post(base+'/api/command',{headers:{'Content-Type':'application/json','X-Control-Token':token,Origin:base},data:{action}});
      assert.equal(rejected.status(),400,`Unapproved ${action} must be rejected`);
    }
    await frozenForPolls(waiting);
    save('waiting_for_approval.json',await state());
    await page.screenshot({path:path.join(out,'waiting_for_approval.png'),fullPage:true});
    checks.push(`all ${waiting.preparation.duration_s} s / 245 taught points completed; stationary left-end cube; disabled buttons and server reject start/step before approval`);

    const approved=await command('#approve-tracking');
    assert.equal(approved.approval.approved,true);
    assert(approved.diagnostics.events.some(e=>e.code==='tracking_approved_by_user'));
    save('approved.json',approved);
    await waitState('actuator motion with separate command and feedback',s=>{
      assert(!['blocked','finished'].includes(s.status),`Episode ended before pause: ${s.terminal_reason||s.block_reason}`);
      const h=s.hand_interface;
      return h.active && h.target_angles.some((v,i)=>v!==initial.hand_interface.target_angles[i]) &&
        h.actual_angles.some((v,i)=>Number.isFinite(v) && Math.abs(v-h.target_angles[i])>=2);
    });
    const paused=await command('#pause');
    assert(paused.tracking_time_s>0);assert.equal(paused.playback,'paused');
    await frozenForPolls(paused);
    assert(paused.hand_interface.actual_angles.some((v,i)=>v!==paused.hand_interface.target_angles[i]));
    save('contact_motion_paused.json',paused);
    await view('hand');
    assert.deepEqual((await state()).camera.lookat,paused.tcp_position_m);
    assert.deepEqual((await state()).joint_positions,paused.joint_positions);
    await page.locator('#frame').screenshot({path:path.join(out,'closing_near.png')});
    await page.locator('#hand-interface').screenshot({path:path.join(out,'closing_interface.png')});
    checks.push('browser approval starts second stage; actual actuator feedback differs from targets; pause freezes time, cube and all joints; closeup changes only camera');

    await command('#start');
    const terminal=await waitState('free-body contact lift completion',s=>['blocked','finished'].includes(s.status));
    save('terminal.json',terminal);
    assert.equal(terminal.status,'finished',terminal.block_reason);
    assert.equal(terminal.task_outcome||terminal.terminal_reason,'lifted_contact');
    assert(terminal.capture.lift_height_m>=.049 && terminal.capture.lift_height_m<=.06);
    assert.equal(terminal.hand_physics.cube_free_body,true);assert.equal(terminal.hand_physics.object_welded,false);
    assert.equal(terminal.capture.object_attachment,false);
    assert(terminal.hand_physics.contact_count>0);assert.equal(terminal.hand_physics.opposing_contact,true);
    assert.equal(terminal.hand_physics.parameters_verified,false);
    assert.equal(terminal.hardware_enabled,false);assert.equal(terminal.physical_grasp_verified,false);
    await page.waitForFunction(()=>document.getElementById('reason-title').textContent.includes('接触抬升'));
    assert(!(await page.locator('#capture-state').textContent()).includes('相对位姿'));
    await view('hand');
    await page.locator('#frame').screenshot({path:path.join(out,'lifted_near.png')});
    await page.locator('#hand-interface').screenshot({path:path.join(out,'lifted_interface.png')});
    await page.screenshot({path:path.join(out,'lifted_full.png'),fullPage:true});
    await view('front');
    await page.locator('#frame').screenshot({path:path.join(out,'lifted_overview.png')});
    checks.push('free-body cube lifts 5 cm through opposing physical contacts, without object weld or attachment; unverified hardware/parameters remain explicit');

    const report=await (await page.request.get(base+'/api/report')).json();
    const logs=await (await page.request.get(base+'/api/logs')).json();
    const csv=await (await page.request.get(base+'/api/report.csv')).text();
    save('report.json',report);save('logs.json',logs);fs.writeFileSync(path.join(out,'trace.csv'),csv);
    assert.equal(report.schema_version,5);assert.equal(report.hardware_enabled,false);assert.equal(report.physical_grasp_verified,false);
    for(const column of ['hand_interface','hand_physics','joint_positions','approval']) assert(csv.includes(column));
    assert(logs.events.some(e=>e.code==='tracking_approved_by_user'));assert(logs.events.some(e=>e.code==='command_rejected'));
    const trace=report.episode_trace;assert(trace.length>0);
    const first=trace[0], right=Object.keys(initial.joint_positions).filter(n=>n.startsWith('right_'));
    const arm=Object.keys(first.joint_positions).filter(n=>/^(left|right)_(shoulder|elbow|wrist)/.test(n));
    const gateIndex=trace.findIndex(s=>s.stage==='awaiting_approval');
    const approvalIndex=trace.findIndex(s=>s.approval.approved);
    const motionIndex=trace.findIndex(s=>s.tracking_time_s>0);
    assert(gateIndex>0 && approvalIndex>gateIndex && motionIndex>approvalIndex);
    const taught=JSON.parse(fs.readFileSync(path.join(__dirname,'../config/conveyor_taught_trajectory.json')));
    taught.joint_names.forEach((name,i)=>assert(Math.abs(trace[gateIndex].joint_positions[name]-taught.points.at(-1).positions_rad[i])<1e-10));
    let maxArm=0,maxWaist=0,maxAngleLag=0,maxContacts=0,maxForce=0;
    for(let i=0;i<trace.length;i++) {
      const row=trace[i];
      for(const name of right) assert.equal(row.joint_positions[name],initial.joint_positions[name],`${name} changed`);
      assert.equal(row.hand_physics.cube_free_body,true);assert.equal(row.hand_physics.object_welded,false);
      assert.equal(row.hand_physics.model_joint_count,10);assert.equal(row.hand_physics.actuator_count,6);
      assert.equal(row.hand_interface.hardware_connected,false);assert.equal(row.hand_interface.actual_angles.length,6);
      if(['natural','preparing'].includes(row.stage)) {
        assert.equal(row.cube_visible,false);assert.equal(row.approval.approved,false);assert.equal(row.tracking_time_s,0);
      }
      if(row.tracking_time_s>0) assert.equal(row.approval.approved,true);
      row.hand_interface.actual_angles.forEach((v,j)=>{if(Number.isFinite(v)) maxAngleLag=Math.max(maxAngleLag,Math.abs(v-row.hand_interface.target_angles[j]));});
      maxContacts=Math.max(maxContacts,row.hand_physics.contact_count);maxForce=Math.max(maxForce,row.hand_physics.normal_force_n);
      if(i>0) {
        const previous=trace[i-1],dt=row.time_s-previous.time_s;
        if(dt>1e-9) {
          const preparing=row.tracking_time_s===0;
          const armLimit=Number.isFinite(row.arm_speed_limit_rad_s) ? row.arm_speed_limit_rad_s :
            preparing ? initial.limits.preparation_arm_speed_rad_s ?? initial.limits.arm_speed_rad_s : initial.limits.arm_speed_rad_s;
          const waistLimit=Number.isFinite(row.waist_speed_limit_rad_s) ? row.waist_speed_limit_rad_s :
            preparing ? 0 : initial.limits.waist_speed_rad_s;
          for(const name of arm) {
            const speed=Math.abs(row.joint_positions[name]-previous.joint_positions[name])/dt;
            maxArm=Math.max(maxArm,speed);
            assert(speed<=armLimit+1e-7,`${row.stage} ${name} speed ${speed} exceeds ${armLimit} rad/s`);
          }
          const waistSpeed=Math.abs(row.joint_positions.torso_Joint-previous.joint_positions.torso_Joint)/dt;
          maxWaist=Math.max(maxWaist,waistSpeed);
          assert(waistSpeed<=waistLimit+1e-7,`${row.stage} waist speed ${waistSpeed} exceeds ${waistLimit} rad/s`);
        }
      }
    }
    assert(maxAngleLag>0);assert(maxContacts>0);assert(maxForce>0);
    assert(trace.some(s=>s.capture.captured && s.hand_physics.opposing_contact));
    assert(terminal.diagnostics.telemetry.length<=600);
    await page.waitForFunction(()=>document.querySelector('#diagnostic-events li') && document.getElementById('position-chart').width>0 && document.getElementById('waist-chart').width>0);
    assert.deepEqual(errors,[]);
    checks.push('schema 5 JSON/CSV and logs preserve six-channel/contact records; all right-arm joints frozen and original arm/waist speed limits respected');
    const reset=await command('#reset');
    assert.equal(reset.stage,'natural');assert.equal(reset.time_s,0);assert.equal(reset.tracking_time_s,0);
    assert.equal(reset.approval.approved,false);assert.equal(reset.approval.pending,false);
    assert.equal(reset.cube_visible,false);assert.equal(reset.capture.captured,false);assert.equal(reset.hand_interface.active,false);
    await page.waitForFunction(()=>document.getElementById('hand-feedback-state').textContent.includes('待第二步激活'));
    save('reset.json',reset);
    checks.push('browser reset revokes approval, hides cube, resets capture and returns hand interface to inactive');
    const result={at:new Date().toISOString(),base,artifacts:out,passed:checks.length,checks,page_errors:errors,
      hardware_enabled:false,physical_grasp_verified:false,schema_version:report.schema_version,
      outcome:terminal.task_outcome||terminal.terminal_reason,lift_height_m:terminal.capture.lift_height_m,
      preparation_time_s:waiting.time_s,tracking_time_s:terminal.tracking_time_s,trace_samples:trace.length,
      max_arm_speed_rad_s:maxArm,max_waist_speed_rad_s:maxWaist,max_command_feedback_gap_raw:maxAngleLag,
      max_contact_count:maxContacts,max_contact_normal_force_n:maxForce};
    save('acceptance.json',result);console.log(JSON.stringify(result,null,2));
  } catch(error) {
    const failureName=finalizeReset?'reset_recovery_failure':'failure';
    await page.screenshot({path:path.join(out,failureName+'.png'),fullPage:true}).catch(()=>{});
    save(failureName+'.json',{error:String(error),stack:error.stack,checks,page_errors:errors,state:await state().catch(()=>null)});
    throw error;
  } finally {await browser.close();}
})().catch(error=>{console.error(error);process.exit(1);});
