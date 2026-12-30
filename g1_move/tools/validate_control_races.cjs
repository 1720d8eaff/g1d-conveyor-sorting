const {chromium}=require('../.tools/browser/node_modules/playwright-core');
const assert=require('assert/strict'),fs=require('fs');
(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--no-sandbox','--disable-gpu']});
 const base='http://127.0.0.1:8767',results=[];
 const context=await browser.newContext({viewport:{width:1500,height:1080}});
 const state=async()=>await(await context.request.get(base+'/api/state')).json();
 const token=(await(await context.request.get(base+'/api/bootstrap')).json()).token;
 const post=async data=>await(await context.request.post(base+'/api/command',{headers:{Origin:base,'X-Control-Token':token},data})).json();
 async function start(){await post({action:'stop'});const page=await context.newPage();await page.goto(base);await page.waitForFunction(()=>!document.querySelector('#enableButton').disabled);await page.click('#enableButton');await page.waitForFunction(()=>!document.querySelector('#jogPlus').disabled);return page;}
 async function check(name,run){let page;try{page=await start();await run(page);results.push({name,passed:true});}catch(e){results.push({name,passed:false,error:String(e)});}finally{if(page)await page.close();await post({action:'stop'});}}
 await check('release bypasses delayed motion response',async page=>{
  let acceptedResolve;const accepted=new Promise(r=>acceptedResolve=r);let first=true;
  await page.route('**/api/command',async route=>{
   const p=route.request().postDataJSON();
   if(p.action==='jog'&&first){first=false;const reply=await route.fetch();acceptedResolve();await new Promise(r=>setTimeout(r,500));await route.fulfill({response:reply});}
   else await route.continue();
  });
  const b=await page.locator('#jogPlus').boundingBox();await page.mouse.move(b.x+b.width/2,b.y+b.height/2);await page.mouse.down();await accepted;
  await page.waitForTimeout(40);await page.mouse.up();await page.waitForTimeout(80);const after=(await state()).positions.lift;
  await page.waitForTimeout(100);assert.equal((await state()).positions.lift,after,'movement continued after release');assert.equal((await state()).status,'ready');
  await page.waitForTimeout(400);
 });
 await check('rejected old operator does not stop new owner',async page=>{
  const old=await state();old.render.age_s=0;
  await page.route('**/api/state',route=>route.fulfill({json:old}));
  let arrivedResolve,releaseResolve;const arrived=new Promise(r=>arrivedResolve=r),release=new Promise(r=>releaseResolve=r);let first=true;
  await page.route('**/api/command',async route=>{
   const p=route.request().postDataJSON();
   if(p.action==='heartbeat'&&first){first=false;arrivedResolve();await release;await route.continue();}else await route.continue();
  });
  await arrived;
  const until=Date.now()+550;while((await state()).status!=='locked'&&Date.now()<until)await page.waitForTimeout(20);
  const expired=await state();assert.equal(expired.status,'locked');
  const newer=await post({action:'enable',client_id:'new-owner',epoch:expired.epoch});assert.equal(newer.owner,'new-owner');
  releaseResolve();await page.waitForTimeout(150);
  assert.equal((await state()).owner,'new-owner','old page stopped new operator');
  await page.unroute('**/api/state');
 });
 console.log(JSON.stringify(results,null,2));fs.writeFileSync('runs/control_race_acceptance.json',JSON.stringify(results,null,2));
 await context.close();await browser.close();if(results.some(r=>!r.passed))process.exitCode=1;
})().catch(e=>{console.error(e);process.exit(1);});
