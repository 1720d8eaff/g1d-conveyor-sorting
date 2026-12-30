// Final targeted browser check. Execution/cancel responses are browser-local mocks.
const {chromium}=require('../.tools/browser/node_modules/playwright-core');
const fs=require('fs');
const assert=require('assert/strict');
(async()=>{
  const planId=fs.readFileSync('runs/latest_web_plan.txt','utf8').trim();
  const goalId='11111111-2222-4333-8444-555555555555';
  const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--no-sandbox']});
  const page=await browser.newPage({viewport:{width:1500,height:1080}});
  const errors=[],checks=[];let mode='owned',cancelRequests=0;
  page.on('pageerror',error=>errors.push(String(error)));
  const response=()=>mode==='cleared'
    ?{activity_known:true,gateway_owned_goal_id:null,outstanding:false,control_state:'holding'}
    :{activity_known:true,gateway_owned_goal_id:goalId,outstanding:true,control_state:'unknown'};
  await page.route('**/api/execution',route=>route.fulfill({status:mode==='error'?503:200,contentType:'application/json',body:JSON.stringify(mode==='error'?{error:'isolated simulated communication failure'}:response())}));
  await page.route('**/api/cancel',route=>{
    assert.equal(route.request().postDataJSON().goal_id,goalId);cancelRequests++;
    return route.fulfill({status:200,contentType:'application/json',body:JSON.stringify(response())});
  });
  try{
    const url='http://127.0.0.1:8765/?plan='+planId;
    await page.goto(url);
    await page.waitForFunction(id=>document.querySelector('#planId').textContent===id,planId);
    assert.equal(JSON.parse(await page.locator('#planDetail').textContent()).checks.passed,true);
    assert.equal(await page.locator('#execute').isDisabled(),true);
    checks.push({name:'saved_artifact_loaded_offline_execution_disabled',passed:true});
    await page.waitForFunction(()=>!document.querySelector('#cancel').disabled);
    await page.reload();
    await page.waitForFunction(()=>!document.querySelector('#cancel').disabled);
    checks.push({name:'reload_recovers_owned_goal',passed:true});
    mode='error';
    await page.waitForFunction(()=>document.querySelector('#message').textContent.includes('已保留取消入口'));
    assert.equal(await page.locator('#cancel').isDisabled(),false);
    checks.push({name:'query_failure_retains_cancel',passed:true});
    await page.locator('#cancel').click();
    await page.waitForFunction(()=>document.querySelector('#message').textContent.includes('已请求取消'));
    assert.equal(cancelRequests,1);
    assert.equal(await page.locator('#cancel').isDisabled(),false);
    checks.push({name:'mock_cancel_preserves_unconfirmed_goal',passed:true});
    mode='cleared';
    await page.waitForFunction(()=>document.querySelector('#cancel').disabled);
    checks.push({name:'confirmed_no_outstanding_clears_cancel',passed:true});
    await page.unroute('**/api/execution');await page.unroute('**/api/cancel');
    await page.reload();
    await page.waitForFunction(id=>document.querySelector('#planId').textContent===id,planId);
    await page.screenshot({path:'runs/ui-preview.png',fullPage:true});
    assert.deepEqual(errors,[]);
    const result={plan_id:planId,checks,errors,execution_status_source:'browser-local mocked responses',hardware_commands_sent:0};
    fs.writeFileSync('runs/ui_final_acceptance.json',JSON.stringify(result,null,2));
    console.log(JSON.stringify(result,null,2));
  }finally{await browser.close();}
})().catch(error=>{console.error(error);process.exit(1);});
