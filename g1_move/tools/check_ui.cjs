const {chromium}=require('../.tools/browser/node_modules/playwright-core');
(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--no-sandbox']});
 const page=await browser.newPage({viewport:{width:1440,height:1000}});let errors=[];
 page.on('pageerror',e=>errors.push(String(e)));
 await page.goto('http://127.0.0.1:8765');await page.waitForTimeout(1500);
 console.log(await page.locator('body').innerText());
 console.log('errors',JSON.stringify(errors));
 await page.screenshot({path:'runs/ui-preview.png',fullPage:true});
 await browser.close();if(errors.length)process.exit(1);
})();
