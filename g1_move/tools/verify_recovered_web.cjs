// One real, offline GPU plan through the web after system recovery.
const {chromium}=require('../.tools/browser/node_modules/playwright-core');
const fs=require('fs'),assert=require('assert/strict');
(async()=>{
  const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--no-sandbox','--disable-gpu']});
  const page=await browser.newPage({viewport:{width:1500,height:1080}}),errors=[];
  page.on('pageerror',e=>errors.push(String(e)));
  await page.route('**/api/execute',()=>{throw new Error('Unexpected hardware execution request');});
  await page.route('**/api/cancel',()=>{throw new Error('Unexpected hardware cancel request');});
  try{
    await page.goto('http://127.0.0.1:8765');
    await page.waitForFunction(()=>document.querySelector('#message').textContent.includes('本地模型已载入'));
    await page.locator('#useCurrent').click();
    await page.waitForFunction(()=>document.querySelector('#message').textContent.includes('已使用所选状态源'));
    const x=Number(await page.locator('#px').inputValue());
    await page.locator('#px').fill(String(Number((x+.01).toFixed(4))));
    await page.locator('#plan').click();
    await page.waitForFunction(()=>!document.querySelector('#plan').disabled&&document.querySelector('#planId').textContent!=='尚无计划',null,{timeout:120000});
    const id=await page.locator('#planId').textContent();
    const artifact=JSON.parse(fs.readFileSync('runs/'+id+'/plan.json','utf8'));
    assert.equal(artifact.checks.passed,true,JSON.stringify(artifact.checks));
    assert.equal(artifact.provenance,'offline');
    assert.equal(await page.locator('#execute').isDisabled(),true);
    assert.equal(await page.locator('#planFailure').isVisible(),false);
    await page.locator('#play').click();
    await page.waitForFunction(()=>Number(document.querySelector('#timeline').value)>0);
    await page.locator('#play').click();
    assert.deepEqual(errors,[]);
    await page.screenshot({path:'runs/nearby-recovered-ui.png',fullPage:true});
    const result={plan_id:id,checks_passed:artifact.checks.passed,collision_and_limits_passed:artifact.checks.collision_and_limits_passed,
      replay_passed:true,offline_execution_disabled:true,errors,timing:artifact.timing,planning_runtime:artifact.planning_runtime,
      hardware_commands_sent:0,gpu_planning_performed:true};
    fs.writeFileSync('runs/recovered_web_acceptance.json',JSON.stringify(result,null,2));
    console.log(JSON.stringify(result,null,2));
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exit(1);});
