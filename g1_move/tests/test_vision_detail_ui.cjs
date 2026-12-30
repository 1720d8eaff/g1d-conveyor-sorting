/* Browser verification of the static vision detail UI. All URLs are intercepted. */
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const {chromium}=require('../.tools/browser/node_modules/playwright-core');
const staticDir=path.resolve(__dirname,'../src/g1_move/static');
const clone=value=>JSON.parse(JSON.stringify(value));
const settings={schema_version:1,matching_enabled:true,boundary_enabled:true,models:[{id:'example',name:'5 cm 方块',shape:'cube',dimensions_cm:[5,5,5],tolerance_mm:8}]};
const box=(id,x)=>({name:id,position:[x,0,.5],size:[.05,.05,.05],quaternion_xyzw:[0,0,0,1]});
const annotation=(state)=>({matching:{state,reason:state==='insufficient'?'局部支撑面证据不足，尚未执行尺寸比较':state==='unmatched'?'观测尺寸与预设公差不符':'观测尺寸符合预设候选；隐藏面仍为假设',model:state==='candidate'?clone(settings.models[0]):null,observed_dimensions_mm:state==='insufficient'?null:[49.5,50.2,51],nominal_dimensions_mm:state==='candidate'?[50,50,50]:null,absolute_dimension_errors_mm:state==='candidate'?[.5,.2,1]:null,tolerance_mm:8,model_comparisons:state==='unmatched'?[{model_id:'example',absolute_dimension_errors_mm:[20,15,1],max_dimension_error_mm:20,tolerance_mm:8}]:[]},boundary:{state:'available',polylines_px:[[[60,180],[95,180],[95,220]]],points_px:[],reason:'可见像素边界，不代表完整三维形状'},refinement:{state:'available',support_state:'available',reason:'局部支撑面与密集点云完成测量',diagnostics:{dense_point_count:520,local_support_point_count:830,local_support_rmse_mm:1.2,processing_ms:19}}});
function makeState(){
 const locations=['candidate','insufficient','unmatched','ambiguous'].map((state,index)=>({id:'object_'+index,track_id:'track_arbitrary_'+index,state:'observed',center_camera_m:[.1+index*.05,.02,.5],point_count:180,position_method:'observed_cluster_centroid',pixel_center:[90+index*120,210],pixel_bounds:[60+index*120,175,110+index*120,225],size_m:[9,9,9],geometry_annotation:annotation(state)}));
 locations.push({id:'missing_object',track_id:'arbitrary_missing',state:'missing',center_camera_m:null});
 return {state:'running',csrf_token:'isolated-token',geometry_revision:100,geometry_settings:clone(settings),workspace_roi:[20,100,620,350],metrics:{capture_fps:15,processing_fps:5,received_frames:40,processed_frames:20,skipped_frames:20},recordings:[],recording:null,last_result:{sample_id:'isolated:1',source_session:'isolated',geometry_revision:100,received_age_s:0,processing_ms:81,width:640,height:480,roi:[20,100,620,350],image_url:'/api/live/image?id=isolated:1',localizations:locations,geometry:{frame:'torso_link',points:[],colors:[],clusters:locations.slice(0,4).map((v,i)=>({id:v.id,track_id:v.track_id,points:[[.1+i*.05,0,.5]],box:box(v.id,.1+i*.05)})),boxes:locations.slice(0,4).map((v,i)=>box(v.id,.1+i*.05))},visual_blockers:[],diagnostics:{}}};
}
const svg='<svg xmlns="http://www.w3.org/2000/svg" width="640" height="480"><rect width="640" height="480" fill="#dfe7dc"/><rect x="20" y="120" width="600" height="220" fill="#809e7e"/><rect x="60" y="175" width="50" height="50" fill="#dec847"/><rect x="180" y="175" width="50" height="50" fill="#65a446"/><rect x="300" y="175" width="65" height="50" fill="#a0a9a5"/><rect x="420" y="175" width="50" height="50" fill="#c3b69b"/><text x="320" y="410" text-anchor="middle" fill="#54745d" font-size="16">隔离 UI 验证 · 合成画面</text></svg>';
async function fixture(browser){
 const page=await browser.newPage({viewport:{width:1440,height:1150}}),f={page,state:makeState(),posts:[],errors:[],age:0};
 f.state.capture_settings={depth_width:640};f.state.capture_revision=10;
 page.on('pageerror',error=>f.errors.push(error.message));
 await page.route('**/*',async route=>{
  const req=route.request(),pathname=new URL(req.url()).pathname;
  const assets={'/live':'vision_live.html','/vision_live.js':'vision_live.js','/vision_live.css':'vision_live.css'};
  if(assets[pathname])return route.fulfill({body:fs.readFileSync(path.join(staticDir,assets[pathname])),contentType:pathname.endsWith('.js')?'text/javascript':pathname.endsWith('.css')?'text/css':'text/html'});
  if(pathname==='/api/live/image')return route.fulfill({contentType:'image/svg+xml',body:svg});
  if(req.method()==='POST')f.posts.push({path:pathname,payload:req.postDataJSON()});
  if(pathname==='/api/live/capture-settings'){
   assert.equal(await req.headerValue('X-CSRF-Token'),'isolated-token');
   const payload=req.postDataJSON();assert.equal(payload.expected_revision,f.state.capture_revision);
   f.state.capture_settings=clone(payload.settings);f.state.capture_revision++;
   f.state.last_result.source_session='depth-'+f.state.capture_revision;
   f.state.last_result.sample_id=f.state.last_result.source_session+':1';
   f.state.last_result.image_url='/api/live/image?id='+f.state.last_result.sample_id;
   f.state.last_result.capture_revision=f.state.capture_revision;
   f.state.last_result.frame_metadata={native_depth_width:payload.settings.depth_width,native_depth_height:480,native_depth_fps:30};
   return route.fulfill({json:clone(f.state)});
  }
  if(pathname==='/api/live/geometry'){
   assert.equal(await req.headerValue('X-CSRF-Token'),'isolated-token');
   const payload=req.postDataJSON();assert.equal(payload.expected_revision,f.state.geometry_revision);
   f.state.geometry_settings=clone(payload.settings);f.state.geometry_revision++;
   f.state.last_result.geometry_revision=f.state.geometry_revision;f.state.last_result.sample_id='isolated:'+f.state.geometry_revision;f.state.last_result.image_url='/api/live/image?id='+f.state.last_result.sample_id;
   return route.fulfill({json:clone(f.state)});
  }
  if(pathname==='/api/live/status'){const state=clone(f.state);state.last_result.received_age_s=f.age;return route.fulfill({json:state});}
  return route.fulfill({status:404,json:{error:'unexpected isolated route '+pathname}});
 });
 await page.goto('http://isolated-vision-detail.test/live');
 await page.waitForFunction(()=>document.querySelectorAll('#positionRows tr').length===5);
 return f;
}
(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--no-sandbox','--disable-dev-shm-usage']});
 const passed=[];
 try{
  const f=await fixture(browser),page=f.page;
  assert.equal(await page.locator('#geometryDetail').isChecked(),false);
  assert.equal(await page.locator('#geometryMatching').isChecked(),true);
  assert.equal(await page.locator('#geometryBoundary').isChecked(),true);
  assert.equal(f.posts.length,0);passed.push('legacy detail flag defaults off; existing two switches preserved; no automatic mutation');
  const centerText=await page.evaluate(()=>geometryCell({id:'center',track_id:'center',state:'observed',center_camera_m:[.1,0,.5],geometry_annotation:{matching:{state:'candidate',model:{name:'5 cm 方块',shape:'cube'}},model_center:{state:'available',center_camera_m:[.12,.034,.56],absolute_accuracy_verified:false}}},true).textContent);
  assert(centerText.includes('模型约束中心')&&centerText.includes('120.0')&&centerText.includes('34.0')&&centerText.includes('560.0'));
  const rejectedCenter=await page.evaluate(()=>geometryCell({id:'no_center',track_id:'no_center',state:'observed',center_camera_m:[.1,0,.5],geometry_annotation:{matching:{state:'insufficient'},model_center:{state:'available',center_camera_m:[8,8,8]}}},true).textContent);
  assert(!rejectedCenter.includes('8000'));
  assert.equal(await page.locator('#depthWidth').count(),1);
  await page.locator('#geometryDetail').check();assert.equal(f.posts.length,0);
  assert.equal(await page.locator('#supportMode').inputValue(),'local');
  await page.locator('#supportMode').selectOption('scene_reference');
  assert.equal(f.posts.length,0);
  await page.locator('#geometryApply').click();
  await page.waitForFunction(()=>document.getElementById('geometryApplied').textContent.includes('精细开'));
  assert.equal(f.posts.length,1);assert.equal(f.posts[0].payload.settings.detail_enabled,true);assert.equal(f.posts[0].payload.settings.matching_enabled,true);assert.equal(f.posts[0].payload.settings.boundary_enabled,true);
  assert.equal(f.posts[0].payload.settings.support_mode,'scene_reference');
  passed.push('detail switch is draft until apply and preserves model settings');
  const row=page.locator('#positionRows tr').filter({hasText:'track_arbitrary_0'});
  const rowText=await row.innerText();
  assert(rowText.includes('观测尺寸')&&rowText.includes('49.5 × 50.2 × 51 mm'));
  assert(rowText.includes('预设尺寸')&&rowText.includes('50 × 50 × 50 mm'));
  assert(rowText.includes('与预设的差值')&&rowText.includes('0.5 × 0.2 × 1 mm'));
  assert(!rowText.includes('9000'));assert(rowText.includes('局部支撑面与密集点云完成测量'));
  assert((await page.locator('#positionRows tr').filter({hasText:'track_arbitrary_1'}).innerText()).includes('匹配证据不足'));
  assert((await page.locator('#positionRows tr').filter({hasText:'track_arbitrary_2'}).innerText()).includes('几何检查未通过'));
  assert((await page.locator('#positionRows tr').filter({hasText:'track_arbitrary_2'}).innerText()).includes('观测尺寸（待核对）'));
  assert((await page.locator('#positionRows tr').filter({hasText:'track_arbitrary_3'}).innerText()).includes('观测尺寸（待核对）'));
  passed.push('observed/nominal/error dimensions distinct; collision box ignored; insufficient differs from unmatched');
  const flatRefinement=await page.evaluate(()=>{const value={support_reason:'unique_local_support',reason:'局部平面可用',dense_point_count:120,support_inlier_count:340,support_rmse_mm:1.1};return {state:refinementSupportState(value),lines:refinementLines(value)};});assert.equal(flatRefinement.state,'available');assert(flatRefinement.lines.includes('局部支撑面点数：340 个'));assert(flatRefinement.lines.includes('局部支撑面残差：1.1 mm'));
  const detailOnly=await page.evaluate(()=>geometryCell({id:'detail_only',state:'observed',track_id:'detail_unique',center_camera_m:[0,0,.5],geometry_annotation:{matching:{state:'disabled'},boundary:{state:'disabled'},refinement:{support_reason:'unique_local_support',reason:'局部平面可用',dense_point_count:120}}},true).textContent);assert(detailOnly.includes('模型匹配关闭'));assert(detailOnly.includes('精细分析：已获得几何测量'));assert(!detailOnly.includes('扩展关闭'));
  const sceneAmbiguous=await page.evaluate(()=>geometryCell({id:'scene_reference',state:'observed',track_id:'scene_reference_track',center_camera_m:[0,0,.5],geometry_annotation:{matching:{state:'insufficient'},support_reference:{mode:'scene_reference'},refinement:{state:'ambiguous'}}},true).textContent);assert(sceneAmbiguous.includes('工作区参考面存在歧义'));assert(!sceneAmbiguous.includes('局部支撑面存在歧义'));
  const provisional=await page.evaluate(()=>{const matching={state:'insufficient',reason:'顶面边界证据不足',diagnostic_comparison_only:true,observed_dimensions_mm:[33,46,50],model_comparisons:[{model_id:'example',provisional:true,absolute_dimension_errors_mm:[17,4,0],max_dimension_error_mm:17,tolerance_mm:8}]};const item={id:'provisional',state:'observed',track_id:'provisional_track',center_camera_m:[0,0,.5],geometry_annotation:{matching,boundary:{state:'disabled'}}};return {text:geometryCell(item,true).textContent,category:geometryCategory(item)};});assert(provisional.text.includes('暂测偏差（仅供诊断）'));assert(provisional.text.includes('33 × 46 × 50 mm'));assert(provisional.text.includes('17 × 4 × 0 mm'));assert(!provisional.text.includes('绝对误差'));assert.equal(provisional.category,'pending');
  await row.locator('button').click();
  await page.locator('[data-result-filter="unmatched"]').click();
  assert.equal(await page.locator('#positionRows tr').count(),1);
  assert((await page.locator('#resultFilterSummary').textContent()).includes('隐藏 4 个'));
  assert((await page.locator('#resultFilterSummary').textContent()).includes('选择仍保留'));
  await page.locator('[data-result-filter="candidate"]').click();assert.equal(await page.locator('#positionRows tr').count(),1);
  assert.equal(await page.locator('#positionRows tr.selected').count(),1);
  await page.locator('[data-result-filter="pending"]').click();assert.equal(await page.locator('#positionRows tr').count(),3);
  await page.locator('[data-result-filter="all"]').click();assert.equal(await page.locator('#positionRows tr').count(),5);
  assert.equal(f.posts.length,1);assert.equal(f.state.last_result.localizations.length,5);
  passed.push('four filters use geometry state, preserve selected target and raw records, and send no API mutations');
  const draw=await page.evaluate(()=>{
   const calls={videoBoxes:0,cloudBoxes:0,cloudDots:0,closed:0,segments:0};
   S.resultFilter='candidate';
   const originals={strokeRect:vctx.strokeRect,box,fillRect:ctx.fillRect,closePath:vctx.closePath,lineTo:vctx.lineTo};
   vctx.strokeRect=()=>calls.videoBoxes++;box=()=>calls.cloudBoxes++;ctx.fillRect=()=>calls.cloudDots++;
   drawVideo();drawCloud();
   vctx.strokeRect=originals.strokeRect;box=originals.box;ctx.fillRect=originals.fillRect;
   vctx.closePath=()=>calls.closed++;vctx.lineTo=()=>calls.segments++;
   drawGeometry(localizations()[0],1,1,640,480);
   vctx.closePath=originals.closePath;vctx.lineTo=originals.lineTo;
   setResultFilter('all');return calls;
  });
  assert.equal(draw.videoBoxes,3); // ROI plus white/color strokes for one object.
  assert.equal(draw.cloudBoxes,2); // Same selected object in scene and cluster box layers.
  assert.equal(draw.cloudDots,1);assert.equal(draw.closed,0);assert.equal(draw.segments,2);
  passed.push('video boxes, cluster points and boxes filter consistently; supplied pixel polylines remain open');
  await page.locator('#geometryBaseline').click();
  for(const id of ['geometryMatching','geometryBoundary','geometryDetail'])assert.equal(await page.locator('#'+id).isChecked(),false);
  assert.equal(f.posts.length,1);assert.equal(f.state.geometry_settings.detail_enabled,true);
  await page.locator('#geometryReload').click();assert.equal(await page.locator('#geometryDetail').isChecked(),true);
  passed.push('baseline preset is an unapplied draft; reload restores current configuration');
  await row.locator('details summary').click();
  await page.screenshot({path:'/tmp/vision-detail-ui-desktop.png',fullPage:true});
  await page.locator('.geometry-panel').screenshot({path:'/tmp/vision-detail-ui-controls.png'});
  await row.screenshot({path:'/tmp/vision-detail-ui-result.png'});
  await page.setViewportSize({width:390,height:844});
  await page.screenshot({path:'/tmp/vision-detail-ui-mobile.png',fullPage:true});
  assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);
  passed.push('desktop/mobile rendered screenshots; no horizontal page overflow');
  await page.locator('[data-result-filter="candidate"]').click();f.age=2;
  await page.waitForFunction(()=>document.getElementById('staleBadge').hidden===false);
  assert.equal(await page.locator('#positionRows tr').count(),0);
  await page.locator('[data-result-filter="pending"]').click();assert.equal(await page.locator('#positionRows tr').count(),5);
  const staleText=await page.locator('#positionRows').innerText();assert(staleText.includes('过期 / 历史'));assert(!staleText.includes('49.5 ×'));
  assert.deepEqual(f.errors,[]);assert(f.posts.every(value=>value.path==='/api/live/geometry'));
  passed.push('stale rows move to pending and expose neither usable XYZ nor geometry measurement');
  const depthFixture=await fixture(browser),depthPage=depthFixture.page;
  assert.equal(await depthPage.locator('#depthWidth').inputValue(),'640');
  await depthPage.locator('#depthWidth').selectOption('848');
  assert.equal(depthFixture.posts.length,0);
  await depthPage.locator('#captureApply').click();
  await depthPage.waitForFunction(()=>document.getElementById('captureFeedback').textContent.includes('848 × 480'));
  assert.equal(depthFixture.posts.length,1);
  assert.deepEqual(depthFixture.posts[0].payload,{settings:{depth_width:848},expected_revision:10});
  await depthPage.locator('#depthWidth').selectOption('640');
  await depthPage.locator('#captureReload').click();
  assert.equal(await depthPage.locator('#depthWidth').inputValue(),'848');
  assert.equal(depthFixture.posts.length,1);
  assert.deepEqual(depthFixture.errors,[]);
  passed.push('depth profile remains a draft until apply; request revision and actual frame metadata verified; reload cancels draft');
  console.log(JSON.stringify({passed:passed.length,cases:passed,screenshots:['/tmp/vision-detail-ui-desktop.png','/tmp/vision-detail-ui-mobile.png'],real_service_connections:0},null,2));
 }finally{await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
