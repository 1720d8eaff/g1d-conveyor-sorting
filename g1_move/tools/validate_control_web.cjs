// Real browser acceptance; only the simulation server is contacted.
const {chromium}=require('../.tools/browser/node_modules/playwright-core');
const fs=require('fs'),assert=require('assert/strict');
(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--no-sandbox','--disable-gpu']});
 const page=await browser.newPage({viewport:{width:1500,height:1080}}),errors=[],checks=[];
 page.on('pageerror',e=>errors.push(String(e)));
 const base='http://127.0.0.1:8767';
 const state=async()=>await (await page.request.get(base+'/api/state')).json();
 const ready=async()=>{await page.waitForFunction(()=>!document.querySelector('#enableButton').disabled);await page.click('#enableButton');await page.waitForFunction(()=>!document.querySelector('#jogPlus').disabled);};
 const hold=async(id,ms)=>{const b=await page.locator(id).boundingBox();await page.mouse.move(b.x+b.width/2,b.y+b.height/2);await page.mouse.down();await page.waitForTimeout(ms);await page.mouse.up();await page.waitForTimeout(180);};
 try{
  await page.goto(base);await page.waitForFunction(()=>!document.querySelector('#enableButton').disabled);
  const boot=await (await page.request.get(base+'/api/bootstrap')).json();const initial=(await state()).positions;
  assert.equal(boot.axes.length,17);assert.equal((await state()).hardware_enabled,false);checks.push('17 axes, simulation-only');
  await ready(); await hold('#jogPlus',420);
  let s=await state();assert(s.positions.lift>initial.lift+.003&&s.positions.lift<initial.lift+.015);
  const released=s.positions.lift;await page.waitForTimeout(250);assert.equal((await state()).positions.lift,released);checks.push('lift hold, speed bound, release');
  for(const axis of ['torso_Joint','Yaw_Joint']){
   await page.click(`[data-axis="${axis}"]`);await hold('#jogPlus',300);assert((await state()).positions[axis]>initial[axis]+.005);
  }checks.push('waist yaw and pitch');
  for(const side of ['left','right']){
   await page.click(`[data-group="${side}"]`);const name=side+'_shoulder_pitch_joint';
   await hold('#jogPlus',320);assert((await state()).positions[name]>initial[name]+.02);
  }checks.push('both arms independent');
  const beforeKey=(await state()).positions.right_shoulder_pitch_joint;
  await page.keyboard.down('ArrowRight');await page.waitForTimeout(320);await page.keyboard.up('ArrowRight');await page.waitForTimeout(150);
  assert((await state()).positions.right_shoulder_pitch_joint>beforeKey+.02);checks.push('keyboard hold and release');
  await page.selectOption('#homeGroup','all');await hold('#homeButton',1400);
  s=await state();for(const {name:n,home:v}of boot.axes)assert(Math.abs(s.positions[n]-v)<1e-8,`home ${n}`);checks.push('all-group bounded home');
  const old=s;await page.keyboard.down('ArrowRight');await page.waitForTimeout(240);await page.keyboard.press('Escape');await page.keyboard.up('ArrowRight');await page.waitForTimeout(180);
  s=await state();assert.equal(s.status,'locked');const stopped=s.positions.right_shoulder_pitch_joint;
  await page.waitForTimeout(300);assert.equal((await state()).positions.right_shoulder_pitch_joint,stopped);
  const stale=await page.request.post(base+'/api/command',{headers:{Origin:base,'X-Control-Token':boot.token},data:{action:'jog',client_id:old.owner,lease:old.lease,epoch:old.epoch,seq:999,axis:'right_shoulder_pitch_joint',direction:1,speed_scale:1}});
  assert.equal(stale.status(),400);checks.push('Escape stop, latched, old movement rejected');
  await ready();await page.keyboard.down('ArrowRight');await page.waitForTimeout(230);
  await page.evaluate(()=>window.dispatchEvent(new Event('blur')));await page.keyboard.up('ArrowRight');await page.waitForTimeout(250);
  assert.equal((await state()).status,'locked');checks.push('blur stops and locks');
  await ready();await page.keyboard.down('ArrowRight');await page.waitForTimeout(200);
  await page.route('**/api/command',route=>route.abort());await page.waitForTimeout(800);await page.keyboard.up('ArrowRight');
  assert.equal((await state()).status,'locked');await page.unroute('**/api/command');await page.waitForTimeout(350);assert.equal((await state()).status,'locked');checks.push('command disconnect watchdog, no auto resume');
  await ready();await hold('#homeButton',1300);await page.click('#stopButton');await page.waitForTimeout(200);assert.equal((await state()).status,'locked');checks.push('one-click stop');
  const view=await page.locator('#viewSurface').boundingBox();await page.mouse.move(view.x+view.width/2,view.y+view.height/2);await page.mouse.down();await page.mouse.move(view.x+view.width/2+70,view.y+view.height/2+15,{steps:5});await page.mouse.up();await page.mouse.wheel(0,-80);await page.waitForTimeout(200);await page.click('#resetCamera');await page.waitForTimeout(200);
  assert.equal((await state()).render.error,null);checks.push('camera drag zoom reset');
  await page.click('[data-group="left"]');await page.screenshot({path:'runs/control_console.png',fullPage:true});
  assert.deepEqual(errors,[]);
  const result={at:new Date().toISOString(),mode:'simulation',hardware_commands_sent:0,checks,errors,render:(await state()).render,browser_fps:await page.locator('#frameRate').textContent(),model_report:'control_model_acceptance.json',screenshot:'control_console.png'};
  fs.writeFileSync('runs/control_acceptance.json',JSON.stringify(result,null,2));console.log(JSON.stringify(result,null,2));
 }catch(e){await page.screenshot({path:'runs/control_failure.png',fullPage:true});throw e;}
 finally{await browser.close();}
})().catch(e=>{console.error(e);process.exit(1);});
