'use strict';
const $ = id => document.getElementById(id);
const S = {context:{group:'left_arm',payload_id:'empty',station_id:'default'},selectedModel:null,previewScene:null,previewGoal:null,loadedRecord:false,editVersion:0,token:'', goal:null, scene:null, geometry:null, state:null, plan:null, valid:false, offline:true, busy:false, playing:false, selected:-1, dragMode:'xy', time:0, yaw:-.8, pitch:.43, zoom:1, activeGoal:null,activityUnknown:true};
const goalInputs = ['px','py','pz','qx','qy','qz','qw'];
let goalTimer, playbackFrame, geometrySeq = 0, replayRequested = 0, activityQueryRunning = false;
function message(text, error=false){ $('message').textContent=text; $('message').classList.toggle('error',error); }
function stage(title, detail=''){ $('stage').textContent=title; $('stageDetail').textContent=detail; }
async function api(path, body){
  const options = body === undefined ? {} : {method:'POST',headers:{'Content-Type':'application/json','X-G1-Token':S.token},body:JSON.stringify(body)};
  if(path==='/api/execution'&&typeof AbortSignal!=='undefined'&&AbortSignal.timeout)options.signal=AbortSignal.timeout(2500);
  const response=await fetch(path,options); const data=await response.json();
  if(!response.ok) throw new Error(data.error || `本地请求失败 (${response.status})`);
  return data;
}
function run(fn){ return async event => {try{await fn(event);}catch(error){message(error.message,true); stage('需要检查',error.message);}}; }
function readGoal(){ if(S.goal?.type==='joint')return {type:'joint',frame:S.goal.frame,joint_positions:Object.fromEntries(Object.keys(S.goal.joint_positions).map(n=>[n,Number($('joint_'+n).value)]))};return {frame:'torso_link',position:['px','py','pz'].map(id=>Number($(id).value)),quaternion_xyzw:['qx','qy','qz','qw'].map(id=>Number($(id).value))}; }
function setGoalFields(){ if(!S.goal)return;const joint=S.goal.type==='joint';$('poseGoalEditor').hidden=joint;$('jointGoalEditor').hidden=!joint;if(joint){$('jointGoalFields').replaceChildren();Object.entries(S.goal.joint_positions).forEach(([name,value])=>{const label=document.createElement('label'),input=document.createElement('input');label.className='field-label';label.textContent=name;input.id='joint_'+name;input.type='number';input.step='0.01';input.value=value;input.oninput=changedGoal;label.append(input);$('jointGoalFields').append(label);});return;} [...S.goal.position,...S.goal.quaternion_xyzw].forEach((value,i)=>$(goalInputs[i]).value=Number(value.toFixed(4))); }
function invalidate(reason='目标已改变，请重新规划'){
  S.editVersion++; geometrySeq++; S.previewScene=null;S.previewGoal=null; S.valid=false; $('reviewed').checked=false; $('reviewed').disabled=true; $('execute').disabled=true;
  if(S.plan) stage('计划已失效',reason);
  stopReplay();
}
async function commitGoal(){clearTimeout(goalTimer);S.goal=readGoal();if(S.goal.type==='joint')return api('/api/target',{goal:S.goal});const norm=Math.hypot(...S.goal.quaternion_xyzw);if(!Number.isFinite(norm)||norm<1e-9)throw new Error('请填写有效的非零四元数');S.goal.quaternion_xyzw=S.goal.quaternion_xyzw.map(value=>value/norm);return api('/api/target',{goal:S.goal});}
function changedGoal(){S.goal=readGoal();invalidate();draw();clearTimeout(goalTimer);goalTimer=setTimeout(()=>commitGoal().catch(e=>message(e.message,true)),250);}
function updateExecutionGate(){
  const eligible=!!(S.plan&&S.valid&&!S.offline&&S.plan.provenance==='live'&&S.plan.checks?.passed&&!S.busy&&!S.activeGoal&&!S.activityUnknown);
  $('reviewed').disabled=!eligible; $('execute').disabled=!(eligible&&$('reviewed').checked);
  $('reviewedPlan').textContent=eligible?`审阅对象：${S.plan.plan_id}`:'';
}
function setBusy(value){S.busy=value; $('plan').disabled=value; $('stateMode').disabled=value;$('loadPlan').disabled=value;$('loadPlanId').disabled=value;$('useCurrent').disabled=value;['planningGroup','payloadSelect','stationSelect'].forEach(id=>$(id).disabled=value);const noReplay=value||!S.plan?.trajectory?.points?.length;$('play').disabled=noReplay;$('timeline').disabled=noReplay; updateExecutionGate();}
function renderState(){
  $('modeBadge').textContent=S.loadedRecord?'已保存计划':(S.offline?'离线预览':'实时状态');
  $('stateSource').textContent=`${S.loadedRecord?'记录起点（'+S.state.provenance+'）':(S.state.provenance==='live'?'实时采样':'离线参考')} · ${S.state.source||'本地配置'}`;
  $('joints').replaceChildren();
  Object.entries(S.state.joint_positions||{}).filter(([name])=>S.context.group==='left_arm'?name.startsWith('left_'):S.context.group==='right_arm'?name.startsWith('right_'):!name.includes('Wheel')&&!name.startsWith('LZ_')).forEach(([name,value])=>{
    const row=document.createElement('div');row.className='joint-row';const label=document.createElement('span');label.textContent=name;const val=document.createElement('span');val.textContent=`${(value*180/Math.PI).toFixed(1)}°`;row.append(label,val);$('joints').append(row);
  });
}
function applyExecutionActivity(control){
  const owned=control?.gateway_owned_goal_id;
  if(control?.activity_known===true&&typeof owned==='string'&&owned){
    S.activeGoal=owned;S.activityUnknown=control.control_state==='unknown';
  }else if(control?.activity_known===true&&control.outstanding===false&&owned===null){
    S.activeGoal=null;S.activityUnknown=false;
  }else{
    // A failed query is not an acknowledgment; retain the last owned ID.
    S.activityUnknown=true;
  }
  $('cancel').disabled=!S.activeGoal;
  if(S.activeGoal){
    $('stageDetail').textContent=`${S.activityUnknown?'执行状态未知，仍可请求取消':(control.control_state||'等待终态确认')} · ${S.activeGoal}`;
  }
  updateExecutionGate();
}
async function refreshExecutionActivity(){
  if(activityQueryRunning)return;
  activityQueryRunning=true;
  try{applyExecutionActivity(await api('/api/execution'));}
  catch(error){applyExecutionActivity({activity_known:false});if(S.activeGoal)message(`执行状态暂不可用，已保留取消入口：${error.message}`,true);}
  finally{activityQueryRunning=false;}
}
async function refreshPlanningStart(){
  stopReplay();const seq=++geometrySeq,offline=S.offline;
  const result=await api(`/api/state?offline=${offline?1:0}`);
  if(seq!==geometrySeq||offline!==S.offline)return null;
  S.previewScene=null;S.previewGoal=null;S.loadedRecord=false;S.state=result.state;S.geometry=result.geometry;renderState();draw();
  $('viewBadge').textContent=offline?'规划起点 · 离线参考':'规划起点 · 实时采样';
  return result;
}
async function refresh(){
  await refreshExecutionActivity();await refreshPlanningStart();message('规划起点已刷新；画面来自所选状态源');
}
async function pollOperation(id, kind){
  for(;;){
    const status=await api(`/api/operations/${id}`);
    if(status.status==='failed')throw new Error(status.error);
    if(status.status==='completed')return status.result;
    if(kind==='execute')await refreshExecutionActivity();
    await new Promise(resolve=>setTimeout(resolve,kind==='execute'?250:400));
  }
}
function planFailure(checks={}){
  if(checks.passed)return null;
  const reason=checks.reason||(checks.collision_and_limits_passed===false?'轨迹碰撞或限位检查未通过':'规划检查未通过，请查看计划记录');
  const details=checks.details?(typeof checks.details==='string'?checks.details:JSON.stringify(checks.details,null,2)):'';
  const gpu=/cuda|gpu|cublas|device-side/i.test(`${reason} ${checks.error_type||''} ${details}`);
  const runtime=gpu||checks.category==='planner_runtime'||/RuntimeError|TimeoutError|WorkerError/.test(checks.error_type||'');
  const category=checks.category||(runtime?'planner_runtime':(/未找到|no.*solution/i.test(reason)?'no_solution':'trajectory_validation'));
  const title=gpu?'GPU 规划暂不可用':runtime?'规划服务运行失败':category==='no_solution'?'未找到可行轨迹':category==='invalid_request'?'规划输入需要检查':'轨迹检查未通过';
  return {title,reason,category,details,errorType:checks.error_type,detail:runtime?'运行环境失败，目标可达性尚未判定。请查看下方错误原因。':'本次没有通过规划检查，请查看下方原因后调整。'};
}
async function showPlanStart(artifact){
  if(!artifact.source_state)return;
  const seq=++geometrySeq;
  const state={...artifact.source_state,joint_positions:{...artifact.source_state.joint_positions,...artifact.fixed_joints}};
  const geometry=await api('/api/geometry',{state,plan_id:artifact.plan_id});
  if(seq!==geometrySeq||S.plan!==artifact)return;
  S.state=state;S.geometry=geometry;S.previewScene=artifact.scene;S.previewGoal=artifact.goal;renderState();draw();
  $('viewBadge').textContent='规划起点 · 本次记录';
}
async function renderPlan(result){
  S.plan=result.artifact;S.valid=!!result.plan_valid;S.time=0;if(S.plan.source_state){S.state=S.plan.source_state;renderState();}$('loadPlanId').value=S.plan.plan_id||'';
  const trajectory=S.plan.trajectory, points=trajectory?.points||[],duration=points.at(-1)?.time_from_start||0,failure=planFailure(S.plan.checks);
  $('duration').textContent=points.length?`${duration.toFixed(2)} s`:'—'; $('pointCount').textContent=points.length||'—';
  $('planId').textContent=S.plan.plan_id||'规划失败记录';
  $('planDetail').textContent=JSON.stringify({provenance:S.plan.provenance,goal:S.plan.goal,checks:S.plan.checks,timing:S.plan.timing},null,2);
  $('planFailure').hidden=!failure;
  $('planFailure').textContent=failure?`${failure.title} · ${failure.category}${failure.errorType?' · '+failure.errorType:''}\n${failure.reason}${failure.details?'\n'+failure.details:''}`:'';
  $('play').disabled=S.busy||!points.length; $('timeline').disabled=S.busy||!points.length; $('timeline').value=0;
  $('replayTime').textContent=points.length?`0.00 / ${duration.toFixed(2)} s`:'无可回放轨迹';
  const checks=$('checks');checks.replaceChildren();
  [['amber','!','模型 / TCP / 工位需独立核验'],[failure?'bad':'good',failure?'!':'✓',failure?failure.title:'轨迹检查通过'],['neutral','○',S.plan.provenance==='offline'?'离线轨迹 · 仅允许回放':'实时起点 · 执行前重新校验']].forEach(([cls,icon,label])=>{
    const row=document.createElement('div'),badge=document.createElement('span'),text=document.createElement('span');badge.className=`check ${cls}`;badge.textContent=icon;text.textContent=label;row.append(badge,text);checks.append(row);
  });
  stage(failure?failure.title:(S.valid?'轨迹可审阅':'计划已失效'),failure?failure.detail:(S.plan.provenance==='offline'?'离线证据 · 可拖动时间轴检查姿态':'核对目标、场景、轨迹与执行条件'));
  $('executeHint').textContent=S.plan.provenance==='offline'?'当前为离线计划，仅允许回放。真机执行需要从实时状态重新规划。':'执行前将重新检查状态、模型、场景、ARM 与跟踪保护。';
  updateExecutionGate();await showPlanStart(S.plan);
  message(failure?`${failure.title}：${failure.reason.split('\n')[0]}`:'规划任务已结束，轨迹与检查结果已载入',!!failure);
}
async function loadSavedPlan(planId){
  if(!planId)throw new Error('请填写计划 ID');
  clearTimeout(goalTimer);stopReplay();geometrySeq++;invalidate('正在载入保存记录');setBusy(true);
  try{
    const result=await api('/api/load_plan',{plan_id:planId.trim()});
    S.context=result.context||{group:'left_arm',payload_id:'empty',station_id:'default'};syncContextFields();S.goal=result.goal;S.state=result.state;S.geometry=result.geometry;S.scene=result.current_scene;
    S.offline=result.offline;S.loadedRecord=true;S.selected=-1;
    $('stateMode').value=S.offline?'offline':'live';setGoalFields();renderScene();renderState();await renderPlan(result);
    S.previewScene=result.preview_scene;S.previewGoal=result.artifact.goal;draw();
    $('viewBadge').textContent=result.readonly_history?'历史记录起点 · 只读':'已保存计划起点';
    if(result.readonly_history){if(S.plan.checks?.passed)stage('历史计划 · 只读','记录场景与当前场景不同；可回放，禁止执行');$('executeHint').textContent='正在预览保存的历史场景。当前编辑场景未被覆盖；如需执行，请基于当前场景重新规划。';}
    if(S.plan.checks?.passed)message(result.readonly_history?'已载入历史计划与原场景，仅供回放；当前场景未修改':'已载入同一计划记录，请重新审阅后再决定是否执行');
    const url=new URL(location.href);url.searchParams.set('plan',result.artifact.plan_id);history.replaceState(null,'',url);
  }finally{setBusy(false);}
}
async function plan(){
  stopReplay();S.loadedRecord=false;setBusy(true);
  try{
    await commitGoal();invalidate('正在生成新计划');stage('规划中','正在刷新规划起点并检查目标、机器人和障碍物');
    if(!await refreshPlanningStart())throw new Error('规划起点刷新已过期，请重新生成轨迹');
    const editVersion=S.editVersion;const op=await api('/api/plan',{goal:S.goal,offline:S.offline});const result=await pollOperation(op.operation_id,'plan');
    if(editVersion!==S.editVersion)result.plan_valid=false;await renderPlan(result);
  }finally{setBusy(false);}
}
async function execute(){
  const reviewedPlan=S.plan?.plan_id;
  if(!S.valid||!$('reviewed').checked||!reviewedPlan)throw new Error('请先审阅当前有效计划');
  stopReplay();setBusy(true);stage('执行检查中','计划已提交；等待执行门检查');
  try{
    const op=await api('/api/execute',{plan_id:reviewedPlan,reviewed:true});
    const result=await pollOperation(op.operation_id,'execute');
    applyExecutionActivity(result);
    stage('执行请求结束',`${result.state||result.status||'请查看执行记录'} · ${result.control_state||'控制状态待确认'}`);$('planDetail').textContent+='\n\n执行结果\n'+JSON.stringify(result,null,2);message(`执行结果：${result.state||result.status||'已返回'}；到位实测${result.arrival_verified?'已通过':'未验证'}`);
  }finally{S.valid=false;$('reviewed').checked=false;setBusy(false);await refreshExecutionActivity();}
}
async function cancel(){
  if(!S.token){const initial=await api('/api/bootstrap');S.token=initial.token;applyExecutionActivity(initial.execution);}
  if(!S.activeGoal)throw new Error('尚无可取消的执行标识');
  const result=await api('/api/cancel',{goal_id:S.activeGoal});
  applyExecutionActivity(result);
  message(`已请求取消；继续等待保持状态：${result.control_state||result.state||result.status||'等待反馈'}`);stage('取消请求已发送','需确认网关反馈保持 / 终止状态');
}
function stopReplay(){S.playing=false;cancelAnimationFrame(playbackFrame);$('play').textContent='▶';}
function trajectoryAt(time){
  const tr=S.plan?.trajectory;if(!tr?.points?.length)return null;
  const points=tr.points;let index=points.findIndex(point=>point.time_from_start>=time);if(index<0)index=points.length-1;
  const b=points[index],a=points[Math.max(0,index-1)],duration=b.time_from_start-a.time_from_start;
  const weight=duration>0?Math.min(1,Math.max(0,(time-a.time_from_start)/duration)):0;
  return Object.fromEntries(tr.joint_names.map((name,i)=>[name,a.positions[i]+(b.positions[i]-a.positions[i])*weight]));
}
async function replayAt(time){
  if(!S.plan?.trajectory?.points?.length)return;S.time=time;
  const duration=S.plan.trajectory.points.at(-1).time_from_start;
  $('timeline').value=duration?time/duration*1000:0;$('replayTime').textContent=`${time.toFixed(2)} / ${duration.toFixed(2)} s`;
  const seq=++geometrySeq;
  const state={...S.plan.source_state,joint_positions:{...S.plan.source_state?.joint_positions,...S.plan.fixed_joints,...trajectoryAt(time)}};
  const geometry=await api('/api/geometry',{state,plan_id:S.plan.plan_id});
  if(seq!==geometrySeq)return;S.geometry=geometry;S.previewScene=S.plan.scene;S.previewGoal=S.plan.goal;draw();$('viewBadge').textContent='轨迹回放姿态 · 不是新规划起点';
}
function toggleReplay(){
  if(S.playing){stopReplay();return;}const duration=S.plan?.trajectory?.points?.at(-1)?.time_from_start;if(!duration)return;
  if(S.time>=duration)S.time=0;S.playing=true;$('play').textContent='Ⅱ';let previous=performance.now();
  function step(now){if(!S.playing)return;S.time=Math.min(duration,S.time+(now-previous)/1000*Number($('speed').value));previous=now;
    if(now-replayRequested>100||S.time>=duration){replayRequested=now;replayAt(S.time).catch(e=>{stopReplay();message(e.message,true);});}
    if(S.time>=duration){stopReplay();return;}playbackFrame=requestAnimationFrame(step);
  }playbackFrame=requestAnimationFrame(step);
}
function renderScene(){
  $('sceneRevision').textContent=`版本 ${S.scene.revision}`;$('boxList').replaceChildren();
  S.scene.boxes.forEach((box,index)=>{const button=document.createElement('button');button.className=index===S.selected?'selected':'';const name=document.createElement('span');name.textContent=box.name;const icon=document.createElement('span');icon.textContent='□';button.append(name,icon);button.onclick=()=>{S.selected=index;renderScene();draw();};$('boxList').append(button);});
  const box=S.scene.boxes[S.selected];$('boxEditor').hidden=!box;
  if(box){$('boxName').value=box.name;['bx','by','bz'].forEach((id,i)=>$(id).value=Number(box.position[i].toFixed(4)));['sx','sy','sz'].forEach((id,i)=>$(id).value=Number(box.size[i].toFixed(4)));}
}
async function saveScene(){
  invalidate('障碍物已改变，请重新规划');const result=await api('/api/scene',{scene:S.scene});S.scene=result.scene;renderScene();draw();message('场景已保存，旧计划失效；现场确认已清除');
}
async function saveBox(){
  const box=S.scene.boxes[S.selected];if(!box)return;const values=['sx','sy','sz'].map(id=>Number($(id).value));if(values.some(value=>!Number.isFinite(value)||value<=0))throw new Error('障碍物尺寸必须大于 0');
  box.name=$('boxName').value.trim();if(!/^[A-Za-z0-9_-]{1,60}$/.test(box.name))throw new Error('名称请使用 1–60 位字母、数字、下划线或连字符');box.position=['bx','by','bz'].map(id=>Number($(id).value));box.size=values;await saveScene();
}
function showTab(scene){if(scene){stopReplay();geometrySeq++;S.previewScene=null;S.previewGoal=null;$('viewBadge').textContent='当前场景编辑';}$('targetEditor').hidden=scene;$('sceneEditor').hidden=!scene;$('targetTab').classList.toggle('active',!scene);$('sceneTab').classList.toggle('active',scene);draw();}

function populateContexts(catalog){
  if(!catalog)return;
  [['payloadSelect',catalog.payloads,'empty'],['stationSelect',catalog.stations,'default']].forEach(([id,items,defaultId])=>{if(!items)return;const select=$(id);select.replaceChildren();const entries=Array.isArray(items)?items.map(v=>[v.id,v]):Object.entries(items);entries.forEach(([key,item])=>{const option=document.createElement('option');option.value=key;option.textContent=item?.label||item?.name||(key===defaultId?(id==='payloadSelect'?'空手 · 保留灵巧手负载':'当前工位'):key);select.append(option);});});
}
function syncContextFields(){ $('planningGroup').value=S.context.group;$('payloadSelect').value=S.context.payload_id;$('stationSelect').value=S.context.station_id; }
async function changeContext(){
  invalidate('控制部位、负载或工位已改变，请重新规划');setBusy(true);
  try{const context={group:$('planningGroup').value,payload_id:$('payloadSelect').value,station_id:$('stationSelect').value};const selected=await api('/api/context',{context});S.context=selected.context;S.selectedModel=selected.model;S.scene=selected.scene;S.selected=-1;renderScene();const current=await refreshPlanningStart();if(!current)throw Error('起点已改变，请刷新');if(['waist','upper_body'].includes(context.group)){S.goal={type:'joint',frame:selected.model.base_link,joint_positions:Object.fromEntries(selected.model.joint_names.map(n=>[n,current.state.joint_positions[n]]))};}else{S.goal={frame:current.geometry.frame,...current.geometry.tool};}setGoalFields();await commitGoal();draw();message('已切换规划上下文；原计划不可执行');}finally{syncContextFields();setBusy(false);}
}

// A local orthographic 3D renderer. Geometry comes from the same URDF model as planning.
const canvas=$('viewport'),ctx=canvas.getContext('2d');let width=600,height=600,scale=360;
const add=(a,b)=>a.map((v,i)=>v+b[i]);const sub=(a,b)=>a.map((v,i)=>v-b[i]);const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
function basis(){return {r:[-Math.sin(S.yaw),Math.cos(S.yaw),0],u:[-Math.cos(S.yaw)*Math.sin(S.pitch),-Math.sin(S.yaw)*Math.sin(S.pitch),Math.cos(S.pitch)],d:[Math.cos(S.yaw)*Math.cos(S.pitch),Math.sin(S.yaw)*Math.cos(S.pitch),Math.sin(S.pitch)]};}
function project(point){const b=basis(),v=sub(point,[.05,0,-.21]);return [width*.49+dot(v,b.r)*scale,height*.45-dot(v,b.u)*scale,dot(v,b.d)];}
function rotate(v,q=[0,0,0,1]){const [x,y,z,w]=q;return [(1-2*y*y-2*z*z)*v[0]+(2*x*y-2*z*w)*v[1]+(2*x*z+2*y*w)*v[2],(2*x*y+2*z*w)*v[0]+(1-2*x*x-2*z*z)*v[1]+(2*y*z-2*x*w)*v[2],(2*x*z-2*y*w)*v[0]+(2*y*z+2*x*w)*v[1]+(1-2*x*x-2*y*y)*v[2]];}
function line(a,b,color,widthLine=1,dash=[]){const p=project(a),q=project(b);ctx.beginPath();ctx.moveTo(p[0],p[1]);ctx.lineTo(q[0],q[1]);ctx.strokeStyle=color;ctx.lineWidth=widthLine;ctx.setLineDash(dash);ctx.stroke();ctx.setLineDash([]);}
function faces(box,kind,index){
  const vertices=[];for(const x of [-1,1])for(const y of [-1,1])for(const z of [-1,1])vertices.push(project(add(box.position,rotate([x*box.size[0]/2,y*box.size[1]/2,z*box.size[2]/2],box.quaternion_xyzw))));
  const indices=[[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]];
  return indices.map((ids,face)=>({points:ids.map(i=>vertices[i]),depth:ids.reduce((s,i)=>s+vertices[i][2],0)/4,kind,index,face,box}));
}
function marker(point,color,label,size=6){const p=project(point);ctx.beginPath();ctx.arc(p[0],p[1],size,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();ctx.strokeStyle='white';ctx.lineWidth=2;ctx.stroke();if(label){ctx.font='10px system-ui';ctx.fillStyle=color;ctx.fillText(label,p[0]+size+6,p[1]+3);}}
function draw(){
  const rect=canvas.getBoundingClientRect();width=rect.width;height=rect.height;const ratio=window.devicePixelRatio||1;
  if(canvas.width!==Math.round(width*ratio)||canvas.height!==Math.round(height*ratio)){canvas.width=Math.round(width*ratio);canvas.height=Math.round(height*ratio);}ctx.setTransform(ratio,0,0,ratio,0,0);ctx.clearRect(0,0,width,height);scale=Math.min(width*.72,height*.65)*S.zoom;
  for(let i=-8;i<=8;i++){line([i*.1,-.8,-.6],[i*.1,.8,-.6],i===0?'#d5dfdd':'#e2e8e5');line([-.8,i*.1,-.6],[.8,i*.1,-.6],i===0?'#d5dfdd':'#e2e8e5');}
  const allFaces=[];((S.previewScene||S.scene)?.boxes||[]).forEach((box,index)=>allFaces.push(...faces(box,'scene',index)));
  (S.geometry?.boxes||[]).forEach((box,index)=>{if(box.size?.length===3&&box.position?.length===3)allFaces.push(...faces(box,'robot',index));});
  allFaces.sort((a,b)=>a.depth-b.depth).forEach(face=>{
    const selected=!S.previewScene&&face.kind==='scene'&&face.index===S.selected&&!$('sceneEditor').hidden;
    let fill,stroke;if(face.kind==='scene'){fill=selected?'rgba(191,174,136,.24)':'rgba(171,183,173,.17)';stroke=selected?'#baa16a':'#afbeb3';}
    else{const hand=(face.box.kind||'').includes('hand')||(face.box.link||'').includes('hand')||(face.box.name||'').includes('rh56');fill=hand?'rgba(87,143,142,.58)':`rgba(${face.face%2?163:179},${face.face%2?185:198},${face.face%2?191:200},.68)`;stroke=hand?'#578d8c':'#8ca6ac';}
    ctx.beginPath();face.points.forEach((p,i)=>i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1]));ctx.closePath();ctx.fillStyle=fill;ctx.fill();ctx.strokeStyle=stroke;ctx.lineWidth=.7;ctx.stroke();
  });
  (S.geometry?.segments||[]).forEach(segment=>{if(Array.isArray(segment.from)&&Array.isArray(segment.to))line(segment.from,segment.to,'#709599',1.8);});
  const axisOrigin=[0,0,0];line(axisOrigin,[.15,0,0],'#b67a6b',1.3);line(axisOrigin,[0,.15,0],'#70a58c',1.3);line(axisOrigin,[0,0,.15],'#7b96ba',1.3);
  [['X',[.16,0,0],'#b67a6b'],['Y',[0,.16,0],'#70a58c'],['Z',[0,0,.16],'#7b96ba']].forEach(([label,point,color])=>{const p=project(point);ctx.fillStyle=color;ctx.font='10px system-ui';ctx.fillText(label,p[0],p[1]);});
  if(S.geometry?.tool?.position)marker(S.geometry.tool.position,'#3e8d87','末端',5);
  const displayedGoal=S.previewGoal||S.goal;
  if(displayedGoal?.position){const p=project(displayedGoal.position);line([displayedGoal.position[0],displayedGoal.position[1],-.6],displayedGoal.position,'#d7a985',1,[4,4]);ctx.beginPath();ctx.arc(p[0],p[1],13,0,Math.PI*2);ctx.strokeStyle='rgba(216,143,85,.28)';ctx.lineWidth=7;ctx.stroke();marker(displayedGoal.position,'#d89158','目标',6);line(displayedGoal.position,add(displayedGoal.position,rotate([.09,0,0],displayedGoal.quaternion_xyzw)),'#d89158',2);}
  if(!S.geometry?.boxes?.length){ctx.fillStyle='#90a1a2';ctx.font='12px system-ui';ctx.textAlign='center';ctx.fillText('正在载入机器人几何…',width/2,height/2);ctx.textAlign='left';}
}
let drag=null;
canvas.addEventListener('pointerdown',event=>{
  if(S.busy)return;const rect=canvas.getBoundingClientRect(),mouse=[event.clientX-rect.left,event.clientY-rect.top];let type='orbit',point=null;
  if(S.goal?.position&&$('sceneEditor').hidden){const p=project(S.goal.position);if(Math.hypot(mouse[0]-p[0],mouse[1]-p[1])<25){type='goal';point=[...S.goal.position];}}
  const box=S.scene?.boxes[S.selected];if(!$('sceneEditor').hidden&&box){const p=project(box.position);if(Math.hypot(mouse[0]-p[0],mouse[1]-p[1])<40){type='box';point=[...box.position];}}
  drag={type,x:event.clientX,y:event.clientY,yaw:S.yaw,pitch:S.pitch,point};canvas.setPointerCapture(event.pointerId);canvas.style.cursor='grabbing';
});
canvas.addEventListener('pointermove',event=>{
  if(!drag)return;const dx=event.clientX-drag.x,dy=event.clientY-drag.y;
  if(drag.type==='orbit'){S.yaw=drag.yaw+dx*.006;S.pitch=Math.max(.12,Math.min(1.4,drag.pitch+dy*.005));draw();return;}
  stopReplay();const p=[...drag.point],b=basis();
  if(S.dragMode==='z')p[2]-=dy/(scale*b.u[2]);
  else{const a=b.r[0],c=b.r[1],d=-b.u[0],e=-b.u[1],det=a*e-c*d;if(Math.abs(det)>.01){p[0]+=(dx*e-c*dy)/(det*scale);p[1]+=(a*dy-d*dx)/(det*scale);}}
  if(drag.type==='goal'){S.goal.position=p;setGoalFields();invalidate();}
  else{S.scene.boxes[S.selected].position=p;renderScene();invalidate('障碍物已改变，请重新规划');}draw();
});
async function releaseDrag(event){if(!drag)return;const type=drag.type;drag=null;canvas.style.cursor='grab';if(canvas.hasPointerCapture(event.pointerId))canvas.releasePointerCapture(event.pointerId);try{if(type==='goal')await commitGoal();if(type==='box')await saveScene();}catch(error){message(error.message,true);}}
canvas.addEventListener('pointerup',releaseDrag);canvas.addEventListener('pointercancel',releaseDrag);
canvas.addEventListener('wheel',event=>{event.preventDefault();S.zoom=Math.max(.45,Math.min(2.4,S.zoom*Math.exp(-event.deltaY*.001)));draw();},{passive:false});
new ResizeObserver(draw).observe(canvas.parentElement);

goalInputs.forEach(id=>$(id).addEventListener('input',changedGoal));
$('normalize').onclick=run(async()=>{S.goal=readGoal();const norm=Math.hypot(...S.goal.quaternion_xyzw);if(norm<1e-9)throw new Error('零四元数不能归一化');S.goal.quaternion_xyzw=S.goal.quaternion_xyzw.map(v=>v/norm);setGoalFields();invalidate();await commitGoal();draw();});
$('useCurrent').onclick=run(async()=>{setBusy(true);try{const result=await refreshPlanningStart();if(!result?.geometry?.tool)throw new Error('未取得规划起点末端姿态，请刷新状态后重试');S.goal=S.goal?.type==='joint'?{type:'joint',frame:S.goal.frame,joint_positions:Object.fromEntries(Object.keys(S.goal.joint_positions).map(n=>[n,result.state.joint_positions[n]]))}:{frame:result.geometry.frame||'torso_link',...structuredClone(result.geometry.tool)};setGoalFields();invalidate();await commitGoal();draw();message('已使用所选状态源的规划起点末端，可在此基础上调整目标');}finally{setBusy(false);}});
$('stateMode').onchange=run(async()=>{S.offline=$('stateMode').value==='offline';invalidate('规划起点来源已改变');await api('/api/mode',{offline:S.offline});await refresh();});
$('loadPlan').onclick=run(()=>loadSavedPlan($('loadPlanId').value));$('loadPlanId').onkeydown=event=>{if(event.key==='Enter')$('loadPlan').click();};
$('refresh').onclick=run(refresh);$('plan').onclick=run(plan);$('execute').onclick=run(execute);$('cancel').onclick=run(cancel);$('reviewed').onchange=updateExecutionGate;
$('play').onclick=toggleReplay;$('timeline').oninput=run(async()=>{stopReplay();await replayAt(Number($('timeline').value)/1000*S.plan.trajectory.points.at(-1).time_from_start);});
$('targetTab').onclick=()=>showTab(false);$('sceneTab').onclick=()=>showTab(true);
$('addBox').onclick=run(async()=>{const names=new Set(S.scene.boxes.map(b=>b.name));let n=1;while(names.has(`obstacle_${n}`))n++;S.scene.boxes.push({name:`obstacle_${n}`,position:[.4,-.3,-.25],size:[.15,.15,.15],quaternion_xyzw:[0,0,0,1]});S.selected=S.scene.boxes.length-1;await saveScene();});
$('saveBox').onclick=run(saveBox);$('deleteBox').onclick=run(async()=>{if(S.selected<0)return;S.scene.boxes.splice(S.selected,1);S.selected=-1;await saveScene();});
['boxName','bx','by','bz','sx','sy','sz'].forEach(id=>$(id).oninput=()=>invalidate('障碍物编辑尚未保存，请保存后重新规划'));
$('dragXY').onclick=()=>{S.dragMode='xy';$('dragXY').classList.add('active');$('dragZ').classList.remove('active');};
$('dragZ').onclick=()=>{S.dragMode='z';$('dragZ').classList.add('active');$('dragXY').classList.remove('active');};
$('resetView').onclick=()=>{S.yaw=-.8;S.pitch=.43;S.zoom=1;draw();};

['planningGroup','payloadSelect','stationSelect'].forEach(id=>$(id).onchange=run(changeContext));

(async()=>{try{const initial=await api('/api/bootstrap');Object.assign(S,{token:initial.token,context:initial.context||S.context,goal:initial.goal,scene:initial.scene,geometry:initial.geometry,state:initial.state,offline:true});populateContexts(initial.precision?.catalog);syncContextFields();setGoalFields();renderScene();renderState();draw();$('diagnostic').textContent=JSON.stringify(initial.doctor,null,2);stage('准备目标','离线参考姿态已载入');applyExecutionActivity(initial.execution);message('本地模型已载入。拖动目标或输入位置后生成轨迹。');const requestedPlan=new URLSearchParams(location.search).get('plan');if(requestedPlan)await loadSavedPlan(requestedPlan);}catch(error){message(error.message,true);stage('连接失败',error.message);}})();

// Activity polling is independent of operation polling and makes GET requests only.
setInterval(refreshExecutionActivity,750);
window.addEventListener('focus',refreshExecutionActivity);
