const {chromium}=require('../.tools/browser/node_modules/playwright-core');
const fs=require('fs');
(async()=>{
const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--no-sandbox']});
const page=await browser.newPage({viewport:{width:1500,height:1080}});const errors=[];const checks=[];
page.on('pageerror',e=>errors.push(String(e)));
await page.goto('http://127.0.0.1:8765/?plan=b34559d0-b76c-4220-96bb-16b3f231eb81');
await page.locator('#planId').filter({hasText:'b34559d0'}).waitFor({state:'attached'});
checks.push({name:'load_cli_detour_artifact',passed:await page.locator('#execute').isDisabled()});
await page.locator('#play').click();await page.waitForTimeout(600);await page.locator('#play').click();
checks.push({name:'replay_progresses',passed:parseFloat(await page.locator('#timeline').inputValue())>0});
await page.screenshot({path:'runs/ui-detour.png',fullPage:true});
await page.locator('#loadPlanId').fill('3682ba4f-5471-480c-a37b-a6c98d5cbc52');await page.locator('#loadPlan').click();
await page.locator('#planId').filter({hasText:'3682ba4f'}).waitFor({state:'attached'});
checks.push({name:'offline_execution_disabled',passed:await page.locator('#execute').isDisabled()});
await page.locator('#px').fill('0.46');await page.locator('#px').blur();await page.waitForTimeout(250);
checks.push({name:'changed_target_invalidates_plan',passed:(await page.locator('#stage').innerText()).includes('失效')});
// Add, move and delete one obstacle through the real editor; leave initial geometry restored.
await page.locator('#sceneTab').click();await page.locator('#addBox').click();
await page.locator('#boxName').fill('ui_test_box');await page.locator('#bx').fill('1.5');await page.locator('#saveBox').click();
await page.waitForTimeout(400);checks.push({name:'add_box',passed:(await page.locator('#boxList').innerText()).includes('ui_test_box')});
await page.locator('#bx').fill('1.6');await page.locator('#saveBox').click();await page.waitForTimeout(300);
checks.push({name:'move_box',passed:await page.locator('#bx').inputValue()==='1.6'});
await page.locator('#deleteBox').click();await page.waitForTimeout(300);
checks.push({name:'delete_box',passed:!(await page.locator('#boxList').innerText()).includes('ui_test_box')});
await page.locator('#targetTab').click();await page.locator('#useCurrent').click();await page.waitForTimeout(250);
await page.locator('#px').fill('0.454');await page.locator('#px').blur();await page.locator('#plan').click();
await page.waitForFunction(()=>document.querySelector('#stage').textContent==='轨迹可审阅' || document.querySelector('#stage').textContent==='规划未通过',null,{timeout:60000});
// Poll the actual rendered artifact rather than relying on translated stage labels.
await page.waitForFunction(()=>{try{return JSON.parse(document.querySelector('#planDetail').textContent).checks?.passed===true}catch{return false}}, null, {timeout:60000}).catch(()=>{});
const text=await page.locator('#planDetail').textContent();let artifact;try{artifact=JSON.parse(text)}catch{}
checks.push({name:'web_gpu_plan',passed:artifact?.checks?.passed===true});
await page.screenshot({path:'runs/ui-preview.png',fullPage:true});
const result={checks,errors,plan_id:await page.locator('#planId').textContent(),stage:await page.locator('#stage').innerText(),artifact_detail:text};
fs.writeFileSync('runs/ui_acceptance.json',JSON.stringify(result,null,2));console.log(JSON.stringify(result));
await browser.close();if(errors.length||checks.some(x=>!x.passed))process.exit(1);
})();
