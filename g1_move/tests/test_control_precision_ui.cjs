/* Isolated browser tests. Every URL is intercepted; no robot or real service. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require('../.tools/browser/node_modules/playwright-core');
const root = path.resolve(__dirname, '..');
const staticDir = path.join(root, 'src/g1_move/static');
const outDir = path.join(root, 'runs/precision_owner_integration_20261019');
const clone = x => JSON.parse(JSON.stringify(x));
const profile = {profile_id:'reviewed-a', description:'空手左肩小幅承重切换',delta_tau_nm:.5,ff_rate_nm_s:.2,q_reference_delta_rad:-.0125,entry_kind:'reviewed',allow_restore:false};
const parts = ['shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw'];
const joints = ['torso_Joint','Yaw_Joint',...['left','right'].flatMap(side=>parts.map(part=>`${side}_${part}_joint`))];
function state(available = true) {
  const positions=Object.fromEntries(joints.map(name=>[name,.04])); positions.lift=.15;
  return {mode:'hardware',hardware_enabled:true,status:'locked',reason:'隔离测试；未连接机器人',epoch:3,sample_monotonic:100,owner:null,lease:null,
    backend_state:'ARMED',holding:true,control_released:false,feedback_fresh:true,hardware_ready:true,lowstate_age:.002,operation:null,positions,
    commanded_positions:{...positions},axes:joints.map(name=>({name,label:name==='torso_Joint'?'腰部俯仰':name==='Yaw_Joint'?'腰部旋转':name,group:name.startsWith('left')?'left':name.startsWith('right')?'right':'body',unit:'rad',min:-.5,max:.5,velocity:.075,home:.04})),
    render:{available:true,age_s:0,error:null},precision_profile:available?clone(profile):null,
    precision_experiment:{active:false,requires_recovery:false,phase:'idle',commits:0,entry:{qualified:true}}};
}
async function fixture(browser, available=true) {
  const page=await browser.newPage({viewport:{width:1440,height:1400}});
  const f={page,s:state(available),posts:[],pending:false,release:null,failState:false,errors:[]};
  page.on('pageerror',error=>f.errors.push(error.message));
  page.on('dialog',dialog=>dialog.dismiss());
  await page.route('**/*',async route=>{
    const req=route.request();const url=new URL(req.url());const p=url.pathname;
    if (['/','/control.js','/control.css'].includes(p)) {
      const file=p==='/'?'control.html':p.slice(1);
      return route.fulfill({status:200,contentType:file.endsWith('.js')?'application/javascript':file.endsWith('.css')?'text/css':'text/html',body:fs.readFileSync(path.join(staticDir,file))});
    }
    if(p==='/frame.jpg') return route.fulfill({status:200,contentType:'image/svg+xml',body:'<svg xmlns="http://www.w3.org/2000/svg" width="800" height="350"><rect width="800" height="350" fill="#eaf0ee"/><text x="400" y="180" text-anchor="middle" fill="#547775" font-size="25">隔离测试画面 · 无机器人连接</text></svg>'});
    if(req.method()==='POST')f.posts.push({path:p,payload:req.postDataJSON()});
    if(p==='/api/bootstrap')return route.fulfill({json:{token:'isolated-test-token',axes:f.s.axes,state:clone(f.s),model:{}}});
    if(p==='/api/state') {
      if(f.failState)return route.fulfill({status:503,json:{error:'isolated network failure'}});
      f.s.sample_monotonic+=.001;return route.fulfill({json:clone(f.s)});
    }
    if(p==='/api/precision/begin') {
      f.s.sample_monotonic+=.001;f.s.precision_experiment.active=true;f.s.precision_experiment.phase='partial_transfer';
      const reply=clone(f.s);
      if(f.pending)await new Promise(resolve=>f.release=resolve);
      return route.fulfill({json:reply}).catch(()=>{});
    }
    if(p==='/api/command' && req.postDataJSON().action==='stop') {
      f.s.epoch+=1;f.s.sample_monotonic+=.001;f.s.precision_experiment.active=false;f.s.precision_experiment.requires_recovery=true;f.s.precision_experiment.phase='invalidated';f.s.backend_state='RECOVERY_REQUIRED';
      return route.fulfill({json:clone(f.s)});
    }
    if(p==='/api/camera')return route.fulfill({json:{}});
    return route.fulfill({status:404,json:{error:'unexpected isolated route '+p}});
  });
  await page.goto('http://isolated-precision.test/');
  await page.waitForFunction(()=>document.getElementById('framePlaceholder').hidden);
  return f;
}
async function begin(f) {
  await f.page.locator('#precisionReady').check();
  await f.page.waitForFunction(()=>!document.getElementById('precisionBegin').disabled);
  await f.page.locator('#precisionBegin').click();
  await f.page.waitForFunction(()=>document.getElementById('precisionBegin').disabled);
}
async function stopped(f) {
  for(let i=0;i<60 && !f.posts.some(p=>p.path==='/api/command'&&p.payload.action==='stop');i++)await new Promise(r=>setTimeout(r,20));
  assert(f.posts.some(p=>p.path==='/api/command'&&p.payload.action==='stop'),'expected STOP request');
  await f.page.waitForFunction(()=>document.getElementById('enableButton').disabled);
  assert.equal(await f.page.locator('#homeButton').isDisabled(),true);
  assert(!f.posts.some(p=>p.path==='/api/arm'||p.path==='/api/disarm'||p.path.includes('restore')));
  assert.deepEqual(f.errors,[]);
}
(async()=>{
  const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--no-sandbox','--disable-gpu']});
  const completed=[];
  try {
    if(process.argv.includes('--upper-timing-only')) {
      const f=await fixture(browser);
      f.s.backend_state='RECOVERY_REQUIRED';
      Object.assign(f.s.precision_experiment,{active:false,requires_recovery:true,phase:'faulted',commits:10,reason:'update interval exceeds limit: dt_s=0.063123456, max_dt_s=0.050000000, evaluation_monotonic=100.063123456, previous_accepted_monotonic=100.000000000'});
      f.s.sample_monotonic+=1;
      await f.page.waitForFunction(()=>document.getElementById('precisionOutcomeReason').textContent.includes('本次 63.1 毫秒，上限 50 毫秒'));
      assert.equal(await f.page.locator('#precisionBegin').isDisabled(),true);
      assert.equal(f.posts.length,0);assert.deepEqual(f.errors,[]);
      console.log(JSON.stringify({scope:'isolated upper timeout feedback; all URLs intercepted',passed:1,control_requests_sent:0}));
      await f.page.close();return;
    }
    if(process.argv.includes('--feedback-only')) {
      const f=await fixture(browser);
      f.s.precision_profile.consumed=true;
      f.s.backend_state='RECOVERY_REQUIRED';f.s.holding=true;f.s.control_released=false;
      Object.assign(f.s.precision_experiment,{active:false,requires_recovery:true,phase:'cancelled',commits:0,reason:'refreshed update interval exceeds experiment bound',run_id:'current-run',events:[]});
      f.s.sample_monotonic+=1;
      await f.page.waitForFunction(()=>document.getElementById('precisionOutcomeReason').textContent.includes('提交前复核'));
      assert((await f.page.locator('#precisionStatus').textContent()).includes('A 未完成'));
      assert((await f.page.locator('#precisionProgress').textContent()).includes('接受更新次数：0 · 尚未提交承重切换'));
      assert(!(await f.page.locator('#precisionStatus').textContent()).includes('已完成'));
      assert.equal(await f.page.locator('#precisionBegin').isDisabled(),true);
      assert((await f.page.locator('#precisionUseStatus').textContent()).includes('已使用'));
      fs.mkdirSync(outDir,{recursive:true});
      await f.page.locator('#precisionPanel').screenshot({path:path.join(outDir,'precision_ui_zero_commit.png')});
      completed.push('zero accepted updates: A incomplete; no transfer submitted; Chinese refreshed-interval timeout');

      f.s.precision_experiment.commits=4;f.s.precision_experiment.reason='experiment phase deadline exceeded';f.s.sample_monotonic+=1;
      await f.page.waitForFunction(()=>document.getElementById('precisionOutcomeReason').textContent.includes('阶段超时'));
      assert((await f.page.locator('#precisionStatus').textContent()).includes('A 未完成'));
      assert((await f.page.locator('#precisionProgress').textContent()).includes('接受更新次数：4'));
      completed.push('partial accepted updates plus timeout remain incomplete');

      f.s.backend_state='ARMED';Object.assign(f.s.precision_experiment,{active:true,requires_recovery:false,phase:'partial_transfer',commits:0});f.s.sample_monotonic+=1;
      await f.page.waitForFunction(()=>document.getElementById('precisionStatus').textContent.includes('请求返回不等于切换完成'));
      completed.push('accepted begin response with no update is not completion');

      f.s.precision_experiment.phase='ready_to_restore';f.s.sample_monotonic+=1;
      await f.page.waitForTimeout(100);
      assert((await f.page.locator('#precisionStatus').textContent()).includes('A 未完成'));
      f.s.precision_experiment.commits=125;f.s.sample_monotonic+=1;
      await f.page.waitForFunction(()=>document.getElementById('precisionStatus').textContent.includes('A 指令切换已完成'));
      assert((await f.page.locator('#precisionProgress').textContent()).includes('实体承重效果尚未验收'));
      completed.push('completion requires accepted updates and endpoint phase; physical effect remains unverified');

      Object.assign(f.s.precision_experiment,{active:false,requires_recovery:true,phase:'cancelled',commits:4,events:[{run_id:'older-run',event:'ready_to_restore'}]});f.s.backend_state='RECOVERY_REQUIRED';f.s.sample_monotonic+=1;
      await f.page.waitForFunction(()=>document.getElementById('precisionStatus').textContent.includes('A 未完成'));
      assert.equal(f.posts.length,0);assert.deepEqual(f.errors,[]);
      completed.push('old run completion cannot certify current run; display changes send no requests');
      const result={scope:'feedback wording only; isolated browser; all URLs intercepted; no robot/service connection',cases:completed,passed:completed.length,control_requests_sent:0};
      fs.writeFileSync(path.join(outDir,'precision_ui_feedback_tests.json'),JSON.stringify(result,null,2)+'\n');console.log(JSON.stringify(result,null,2));
      await f.page.close();return;
    }
    let f=await fixture(browser,false);
    assert.equal(await f.page.locator('#precisionPanel').isVisible(),false);
    assert.equal(await f.page.locator('#precisionBegin').isDisabled(),true);
    assert.equal(f.posts.length,0);await f.page.close();completed.push('default hidden; no automatic command');

    f=await fixture(browser);
    assert.equal(await f.page.locator('#precisionBegin').isDisabled(),true);
    for(const defect of ['not_armed','entry','jog','operation','stale','restore','consumed']) {
      const original=clone(f.s);
      if(defect==='not_armed')f.s.backend_state='DISARMED';
      if(defect==='entry')f.s.precision_experiment.entry.qualified=false;
      if(defect==='jog'){f.s.owner='other-page';f.s.status='ready';}
      if(defect==='operation')f.s.operation='arm';
      if(defect==='stale')f.s.feedback_fresh=false;
      if(defect==='restore')f.s.precision_profile.allow_restore=true;
      if(defect==='consumed')f.s.precision_profile.consumed=true;
      await f.page.waitForTimeout(100);
      assert.equal(await f.page.locator('#precisionBegin').isDisabled(),true,defect);
      if(defect==='consumed')assert((await f.page.locator('#precisionUseStatus').textContent()).includes('已使用'));
      f.s=original;f.s.sample_monotonic+=1;await f.page.waitForTimeout(100);
    }
    assert.equal(f.posts.length,0);
    fs.mkdirSync(outDir,{recursive:true});
    await f.page.screenshot({path:path.join(outDir,'precision_ui_ready.png'),fullPage:true});
    await begin(f);
    assert.deepEqual(f.posts.find(p=>p.path==='/api/precision/begin').payload,{epoch:3,reviewed_profile_id:'reviewed-a',physical_ready:true});
    assert.equal(await f.page.locator('#enableButton').isDisabled(),true);
    assert.equal(await f.page.locator('#homeButton').isDisabled(),true);
    f.s.precision_experiment.phase='ready_to_restore';f.s.precision_experiment.commits=125;f.s.sample_monotonic+=1;
    await f.page.waitForFunction(()=>document.getElementById('precisionStatus').textContent.includes('A 指令切换已完成'));
    await f.page.locator('#stopButton').click();await stopped(f);await f.page.close();
    completed.push('reviewed payload; explicit begin; all preconditions; A completion hold; stop and recovery lock');

    for(const departure of ['blur','visibilitychange','pagehide','offline','frame_error','frame_stale','feedback_stale','network']) {
      f=await fixture(browser);await begin(f);
      if(departure==='visibilitychange')await f.page.evaluate(()=>{Object.defineProperty(document,'hidden',{configurable:true,value:true});document.dispatchEvent(new Event('visibilitychange'));});
      else if(departure==='frame_error')await f.page.locator('#frame').dispatchEvent('error');
      else if(departure==='frame_stale'){f.s.render.age_s=1;f.s.sample_monotonic+=1;}
      else if(departure==='feedback_stale'){f.s.feedback_fresh=false;f.s.sample_monotonic+=1;}
      else if(departure==='network')f.failState=true;
      else await f.page.evaluate(type=>window.dispatchEvent(new Event(type)),departure);
      await stopped(f);await f.page.close();completed.push('active stops on '+departure);
    }

    for(const departure of ['blur','stop','visibilitychange','frame_error','network']) {
      f=await fixture(browser);f.pending=true;await begin(f);
      assert(f.release,'begin must be pending');
      if(departure==='blur')await f.page.evaluate(()=>window.dispatchEvent(new Event('blur')));
      else if(departure==='visibilitychange')await f.page.evaluate(()=>{Object.defineProperty(document,'hidden',{configurable:true,value:true});document.dispatchEvent(new Event('visibilitychange'));});
      else if(departure==='frame_error')await f.page.locator('#frame').dispatchEvent('error');
      else if(departure==='network')f.failState=true;
      else await f.page.locator('#stopButton').click();
      await stopped(f);f.release();await f.page.waitForTimeout(150);
      assert.equal(f.posts.filter(p=>p.path==='/api/precision/begin').length,1);
      assert.equal(await f.page.locator('#precisionBegin').isDisabled(),true);
      assert.equal(await f.page.locator('#enableButton').isDisabled(),true);
      assert(f.posts.filter(p=>p.path==='/api/command'&&p.payload.action==='stop').length>=2);
      assert.deepEqual(f.errors,[]);await f.page.close();completed.push('pending '+departure+'; late begin cannot resume');
    }
    const result={scope:'isolated browser; all URLs intercepted; no robot/service connection',cases:completed,passed:completed.length,automatic_arm:false,automatic_disarm:false,automatic_restore:false};
    fs.writeFileSync(path.join(outDir,'precision_ui_tests.json'),JSON.stringify(result,null,2)+'\n');
    console.log(JSON.stringify(result,null,2));
  } finally {await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
