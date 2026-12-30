// Only GET requests to the real console; no ARM, command, or release requests.
const {chromium}=require('../.tools/browser/node_modules/playwright-core');
const fs=require('fs'),assert=require('assert/strict');
const outputPrefix=process.argv[2]||'hardware',expectedWriter=process.argv[3];
assert.match(outputPrefix,/^[a-z0-9_-]+$/);
(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--no-sandbox','--disable-gpu']});
 const page=await browser.newPage({viewport:{width:1500,height:1080}}),errors=[],blocked=[];
 const base='http://127.0.0.1:8768';
 await page.route('**/*',async route=>{
  const request=route.request();
  if(request.method()!=='GET'||!request.url().startsWith(base+'/')){
   blocked.push({method:request.method(),url:request.url()});return route.abort();
  }
  return route.continue();
 });
 page.on('pageerror',e=>errors.push(String(e)));
 try{
  await page.goto(base);await page.waitForFunction(()=>document.querySelector('#feedbackState').textContent.includes('新鲜'));
  await page.waitForTimeout(1600);
  const state=await page.evaluate(async()=>await(await fetch('/api/state')).json());
  assert.equal(state.mode,'hardware');assert.equal(state.backend_state,'DISARMED');assert.equal(state.holding,false);
  assert.equal(state.control_released,true);assert.equal(state.feedback_fresh,true);assert.equal(state.hardware_ready,false);
  if(expectedWriter){assert.equal(state.command_writer_implementation,expectedWriter);assert.equal(state.command_writer_health,null);}
  assert.equal(await page.locator('#armButton').isDisabled(),true);
  assert.equal(await page.locator('#enableButton').isDisabled(),true);
  assert.equal(await page.locator('#jogPlus').isDisabled(),true);
  assert.equal(await page.locator('#physicalReady').isChecked(),false);
  assert.equal(state.axes.length,16);assert(!state.axes.some(a=>a.name==='lift'));
  assert.equal(state.render.error,null);assert(state.render.frames>0);assert.equal(state.lift_measured,false);
  assert.deepEqual(errors,[]);assert.deepEqual(blocked,[]);
  const screenshot=outputPrefix+'_console.png';
  await page.screenshot({path:'runs/'+screenshot,fullPage:true});
  const result={at:new Date().toISOString(),evidence:'real_robot_read_only',physical_motion_tested:false,
   non_get_requests:blocked,checks:['real LowState and model rendering','default DISARMED with released control','no auto ARM or motion',
   'physical checkbox gates ARM','jog disabled until explicit ARM and enable','16 measured axes; lift reference only'],
   state,browser_fps:await page.locator('#frameRate').textContent(),screenshot,browser_errors:errors};
  fs.writeFileSync('runs/'+outputPrefix+'_readonly_acceptance.json',JSON.stringify(result,null,2));
  console.log(JSON.stringify({checks:result.checks,state:{backend_state:state.backend_state,lowstate_age:state.lowstate_age,render:state.render}}));
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exit(1);});
