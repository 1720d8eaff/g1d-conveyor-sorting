// Isolated browser against a local offline server; never selects live mode.
const {chromium}=require('../.tools/browser/node_modules/playwright-core');
const assert=require('assert/strict');
const fs=require('fs');
(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--no-sandbox']});
 const page=await browser.newPage({viewport:{width:1500,height:1100}});
 const errors=[],checks=[];page.on('pageerror',e=>errors.push(String(e)));
 await page.route('**/*',route=>route.request().url().startsWith('http://127.0.0.1:8769/')?route.continue():route.abort());
 try{
  await page.goto('http://127.0.0.1:8769/');
  await page.waitForFunction(()=>document.querySelector('#message').textContent.includes('本地模型已载入'));
  await page.selectOption('#planningGroup','right_arm');
  await page.waitForFunction(()=>document.querySelector('#message').textContent.includes('已切换规划上下文'));
  assert.equal(await page.locator('#execute').isDisabled(),true);checks.push('right arm selected, no execution');
  await page.selectOption('#planningGroup','waist');
  await page.waitForFunction(()=>!document.querySelector('#jointGoalEditor').hidden&&document.querySelectorAll('#jointGoalFields input').length===2);
  assert.equal(await page.locator('#poseGoalEditor').isVisible(),false);checks.push('waist uses two explicit joint goals');
  await page.screenshot({path:'runs/upper-workspace.png',fullPage:true});
  await page.goto('http://127.0.0.1:8769/precision');
  await page.waitForFunction(()=>document.querySelectorAll('#objects tr').length===4);
  await page.click('#manifest');await page.waitForFunction(()=>document.querySelector('#result').textContent.includes('"trial_count": 120'));
  checks.push('manifest generated through shared service');
  await page.click('#replay');await page.waitForFunction(()=>document.querySelector('#resultSummary').textContent.includes('离线流程结果'));
  assert.match(await page.locator('#result').textContent(),/"hardware_pass": false/);checks.push('replay does not claim hardware precision');
  await page.locator('#inputFile').setInputFiles('config/examples/sorting_benchmark_request.synthetic.json');
  await page.waitForFunction(()=>!document.querySelector('#report').disabled);
  await page.click('#report');
  await page.waitForFunction(()=>document.querySelector('#result').textContent.includes('"successful_first_attempts": 119'));
  const report=JSON.parse(await page.locator('#result').textContent());
  assert.equal(report.overall.expected_trials,120);assert.equal(report.attempt_count,121);
  assert.equal(report.integrity_pass,true);assert.equal(report.replay_pass,true);
  assert.equal(report.baseline_comparison.comparable,true);
  assert.equal(report.hardware_pass,false);assert.equal(report.overall_upper_body_complete,false);
  checks.push('imported 120-trial synthetic report retains first failure and retry; hardware pass is false');
  await page.screenshot({path:'runs/upper-precision-ui.png',fullPage:true});
  assert.deepEqual(errors,[]);
  fs.writeFileSync('runs/upper-ui-check.json',JSON.stringify({passed:true,checks,errors,hardware_commands:0},null,2));
  console.log(JSON.stringify({passed:true,checks,errors}));
 }finally{await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1});
