'use strict';
// Camera-only page: no arm, hand, trajectory, or robot-control API is loaded.
const $=id=>document.getElementById(id),palette=['#d58b48','#477eab','#af6093','#588c57','#9a7b42','#6f6bb2','#4b9890','#bd5d59'];
const S={status:{state:'stopped'},token:null,connected:false,busy:false,shown:null,imageLoading:false,pendingImage:null,selected:null,yaw:2.25,pitch:.55,zoom:1,center:[0,0,0],radius:1,fittedSession:null,history:new Map(),historySession:null,lastTrendSample:null,roiEditing:false,roiDraft:null,roiDrag:null,geometryDraft:null,geometryDraftRevision:null,geometryDirty:false,geometryDetailOpen:new Set(),resultFilter:'all'};
// Local request timing only: never subtract a server/source clock from the browser clock.
const frameRequestTimes=new WeakMap();
const video=$('video'),vctx=video.getContext('2d'),cloud=$('cloud'),ctx=cloud.getContext('2d'),trend=$('trend'),tctx=trend.getContext('2d');
let pollPending=false,drag=null,width=600,height=400,scale=300;
const finite=v=>typeof v==='number'&&Number.isFinite(v),point=p=>Array.isArray(p)&&p.length===3&&p.every(finite),text=v=>typeof v==='string'?v:v==null?'':JSON.stringify(v),mm=v=>finite(v)?(v*1000).toFixed(1):'—';
const VISUAL_REASONS={
  support_plane_not_found:'未找到满足朝向、高度与面积约束的承载面；检查工作区域和相机视角，避免把其它平面当作目标承载面。',
  support_plane_selection_ambiguous:'存在多个承载面候选，需要核对目标所在的桌面或工作台，可缩小工作区域排除无关平面。',
  table_registration_incomplete:'仅拟合可见局部平面，尚未完成整张桌面配准（不阻止本页观察定位）。'
};
const SHAPE_LABELS={cube:'立方体',cuboid:'长方体'};
const copy=value=>JSON.parse(JSON.stringify(value));
function geometryFeedback(message,error=false){$('geometryFeedback').hidden=!message;$('geometryFeedback').textContent=message||'';$('geometryFeedback').classList.toggle('error-text',error);}
function captureControls(force=false){
  const settings=S.status.capture_settings,revision=S.status.capture_revision,ready=Boolean(settings&&Number.isInteger(revision));
  if(ready&&(force||S.captureDraftRevision===undefined||(!S.captureDirty&&S.captureDraftRevision!==revision))){
    S.captureDraftRevision=revision;S.captureDirty=false;$('depthWidth').value=String(settings.depth_width);
  }
  const conflict=ready&&S.captureDraftRevision!==revision,editable=ready&&S.connected&&Boolean(S.token)&&!S.busy;
  $('depthWidth').disabled=!editable;$('captureApply').disabled=!editable||!S.captureDirty||conflict;
  $('captureReload').disabled=!editable||(!S.captureDirty&&!conflict);
  $('captureApplied').textContent=ready?`当前请求：${settings.depth_width} × 480`:'服务尚未提供深度配置';
  const actual=S.status.last_result?.frame_metadata;
  $('captureFeedback').textContent=conflict?'采集设置已改变，请载入当前设置后再选择。':S.captureDirty?'有未应用修改。':actual?.native_depth_width?`当前帧实际原生深度：${actual.native_depth_width} × ${actual.native_depth_height}，${actual.native_depth_fps} FPS；对齐彩色图。`:ready?'等待新帧核实相机实际分辨率。':'刷新页面后等待新版服务。';
}
async function applyCapture(){
  if(S.busy||!S.captureDirty)return;
  S.busy=true;buttons();
  try{
    const response=await api('/api/live/capture-settings',{settings:{depth_width:Number($('depthWidth').value)},expected_revision:S.captureDraftRevision});
    S.status=response;S.token=response.csrf_token||S.token;S.captureDirty=false;captureControls(true);
    S.roiEditing=false;S.roiDraft=null;S.roiDrag=null;renderStatus();
    notice(['running','starting'].includes(response.state)?'深度设置已应用，原记录已结束；等待新采集会话。':'深度设置已应用，点击开始观察后采集。');
  }catch(error){notice(error.message,true);}finally{S.busy=false;buttons();}
}
function geometryChanged(){S.geometryDirty=true;geometryFeedback('');geometryControls();}
function geometryConflict(){return S.geometryDirty&&Number.isInteger(S.status.geometry_revision)&&S.geometryDraftRevision!==S.status.geometry_revision;}
function syncGeometrySettings(force=false){
  const settings=S.status.geometry_settings,revision=S.status.geometry_revision;
  if(!settings||!Array.isArray(settings.models)||!Number.isInteger(revision)){geometryControls();return;}
  if(force||!S.geometryDraft||(!S.geometryDirty&&S.geometryDraftRevision!==revision)){
    S.geometryDraft={...copy(settings),detail_enabled:settings.detail_enabled===true,support_mode:settings.support_mode||'local'};S.geometryDraftRevision=revision;S.geometryDirty=false;
    $('geometryMatching').checked=settings.matching_enabled===true;$('geometryBoundary').checked=settings.boundary_enabled===true;$('geometryDetail').checked=settings.detail_enabled===true;
    $('supportMode').value=S.geometryDraft.support_mode;
    renderGeometryEditor();
  }
  geometryControls();
}
function geometryControls(){
  const ready=Boolean(S.geometryDraft&&S.status.geometry_settings&&S.connected&&S.token),editable=ready&&!S.busy,conflict=geometryConflict(),count=S.geometryDraft?.models?.length||0;
  for(const id of ['geometryMatching','geometryBoundary','geometryDetail'])$(id).disabled=!editable;
  $('supportMode').disabled=!editable||!S.geometryDraft?.detail_enabled;
  for(const element of $('geometryModels').querySelectorAll('input,select,button'))element.disabled=!editable;
  $('geometryAdd').disabled=!editable||count>=12;$('geometryBaseline').disabled=!editable;
  $('geometryApply').disabled=!editable||!S.geometryDirty||conflict;
  $('geometryReload').disabled=!editable||(!S.geometryDirty&&S.geometryDraftRevision===S.status.geometry_revision);
  $('geometryModelCount').textContent=`${count} / 12`;
  const applied=S.status.geometry_settings;
  $('geometryApplied').textContent=applied?`当前生效：匹配${applied.matching_enabled?'开':'关'} · 边界${applied.boundary_enabled?'开':'关'} · 精细${applied.detail_enabled?'开':'关'}${applied.detail_enabled&&applied.support_mode==='scene_reference'?' · 支撑面：指定工作区主平面':''}`:'服务尚未提供几何配置';
  $('geometryDraftState').textContent=!S.geometryDraft?'等待补丁服务配置':conflict?'服务配置已更新；草稿已保留，请载入当前配置后重新编辑':S.geometryDirty?'有未应用修改':'与当前配置一致';
  $('geometryDraftState').classList.toggle('error-text',conflict);
}
function modelField(label,element){const wrapper=document.createElement('label'),caption=document.createElement('span');caption.textContent=label;wrapper.append(caption,element);return wrapper;}
function renderGeometryEditor(){
  const models=S.geometryDraft?.models||[];$('geometryModels').replaceChildren();$('geometryModelsEmpty').hidden=models.length>0;
  models.forEach((model,index)=>{
    const card=document.createElement('div');card.className='geometry-model';card.dataset.modelId=model.id;
    const head=document.createElement('div');head.className='geometry-model-head';
    const name=document.createElement('input');name.type='text';name.value=model.name;name.maxLength=64;name.autocomplete='off';name.setAttribute('aria-label',`模型 ${index+1} 名称`);name.oninput=()=>{model.name=name.value;geometryChanged();};
    const shape=document.createElement('select');shape.setAttribute('aria-label',`模型 ${index+1} 形状`);for(const [value,label] of Object.entries(SHAPE_LABELS)){const option=document.createElement('option');option.value=value;option.textContent=label;shape.append(option);}shape.value=model.shape;
    shape.onchange=()=>{model.shape=shape.value;if(model.shape==='cube')model.dimensions_cm=[model.dimensions_cm[0],model.dimensions_cm[0],model.dimensions_cm[0]];geometryChanged();renderGeometryEditor();};
    const remove=document.createElement('button');remove.type='button';remove.className='quiet geometry-remove';remove.textContent='删除';remove.setAttribute('aria-label',`删除模型 ${index+1}`);remove.onclick=()=>{S.geometryDraft.models=S.geometryDraft.models.filter(v=>v!==model);geometryChanged();renderGeometryEditor();};
    head.append(modelField('模型名称',name),modelField('几何形状',shape),remove);
    const dimensions=document.createElement('div');dimensions.className='geometry-model-dimensions';
    const labels=model.shape==='cube'?['边长 / cm']:['长 / cm','宽 / cm','高（垂直支撑面）/ cm'];
    labels.forEach((label,axis)=>{const input=document.createElement('input');input.type='number';input.min='.5';input.max='100';input.step='.1';input.inputMode='decimal';input.value=model.dimensions_cm[axis]??'';input.setAttribute('aria-label',`模型 ${index+1} ${label}`);input.oninput=()=>{const value=input.value===''?null:Number(input.value);if(model.shape==='cube')model.dimensions_cm=[value,value,value];else model.dimensions_cm[axis]=value;geometryChanged();};dimensions.append(modelField(label,input));});
    const tolerance=document.createElement('input');tolerance.type='number';tolerance.min='1';tolerance.max='20';tolerance.step='.5';tolerance.inputMode='decimal';tolerance.value=model.tolerance_mm??'';tolerance.setAttribute('aria-label',`模型 ${index+1} 容差 / mm`);tolerance.oninput=()=>{model.tolerance_mm=tolerance.value===''?null:Number(tolerance.value);geometryChanged();};dimensions.append(modelField('匹配容差 / mm',tolerance));
    const hint=document.createElement('p');hint.className='hint';hint.textContent=model.shape==='cube'?'立方体的长、宽、高相等。尺寸 0.5–100 cm；容差 1–20 mm，且不超过最小边长的 30%。':'假设长方体直立放在支撑面上，第三项为高度。尺寸 0.5–100 cm；容差 1–20 mm，且不超过最小边长的 30%。';
    card.append(head,dimensions,hint);$('geometryModels').append(card);
  });
  geometryControls();
}
function validateGeometryDraft(settings){
  if(!settings||!Array.isArray(settings.models)||settings.models.length>12)throw new Error('最多可设置 12 个几何模型。');
  for(const key of ['matching_enabled','boundary_enabled','detail_enabled'])if(typeof settings[key]!=='boolean')throw new Error('几何功能开关必须为开启或关闭。');
  for(const [index,model] of settings.models.entries()){
    const label=`模型 ${index+1}`;model.name=String(model.name||'').trim();
    if(!model.name||model.name.length>64||/[\u0000-\u001f\u007f]/.test(model.name))throw new Error(`${label}：名称需为 1–64 个字符，不能包含控制字符。`);
    if(!Object.hasOwn(SHAPE_LABELS,model.shape))throw new Error(`${label}：形状需为立方体或长方体。`);
    if(!point(model.dimensions_cm)||model.dimensions_cm.some(v=>v<.5||v>100))throw new Error(`${label}：每项尺寸需在 0.5–100 cm 之间。`);
    if(model.shape==='cube'&&!model.dimensions_cm.every(v=>v===model.dimensions_cm[0]))throw new Error(`${label}：立方体的长、宽、高必须相等。`);
    const maximum=Math.min(20,Math.min(...model.dimensions_cm)*3);
    if(!finite(model.tolerance_mm)||model.tolerance_mm<1||model.tolerance_mm>maximum)throw new Error(`${label}：匹配容差需在 1–${Number(maximum.toFixed(3))} mm 之间，且不超过最小边长的 30%。`);
  }
}
async function applyGeometry(){
  if(S.busy||!S.geometryDraft||!S.geometryDirty)return;
  const settings=copy(S.geometryDraft),revision=S.geometryDraftRevision;
  try{validateGeometryDraft(settings);}catch(error){geometryFeedback(error.message,true);return;}
  S.busy=true;buttons();geometryFeedback('正在保存并应用配置……');
  try{
    const response=await api('/api/live/geometry',{settings,expected_revision:revision});
    const value=response?.geometry_settings?response:await api('/api/live/status');
    S.status=value;S.connected=true;S.token=value.csrf_token||S.token;syncGeometrySettings(true);
    if(value.last_result)queueFrame(value.last_result,value.metrics);
    S.roiEditing=false;S.roiDraft=null;S.roiDrag=null;renderStatus();
    geometryFeedback(['running','starting'].includes(value.state)?'配置已保存并应用，当前记录已结束；新观察会话会重新编号。':'配置已保存并应用。');
  }catch(error){geometryFeedback(error.message,true);}
  finally{S.busy=false;buttons();}
}
function dimensionsText(value){return point(value)?value.map(v=>Number(v.toFixed(1))).join(' × '):null;}
function geometryFrameCurrent(){const frameRevision=S.shown?.result?.geometry_revision,currentRevision=S.status.geometry_revision;return !Number.isInteger(frameRevision)||!Number.isInteger(currentRevision)||frameRevision===currentRevision;}
function candidateModel(matching){return matching?.state==='candidate'&&matching.model&&typeof matching.model==='object'?matching.model:null;}
function geometryReasonLines(matching,boundary){
  const lines=[matching?.reason,boundary?.reason].filter(Boolean).map(text);
  if(['unmatched','ambiguous'].includes(matching?.state)||matching?.diagnostic_comparison_only===true){
    for(const comparison of matching.model_comparisons||[]){
      const model=S.status.geometry_settings?.models?.find(value=>value.id===comparison.model_id),name=model?.name||comparison.model_id||'未知模型';
      const errors=point(comparison.absolute_dimension_errors_mm)?comparison.absolute_dimension_errors_mm.map(value=>value.toFixed(2)).join(' / '):'未提供';
      const maximum=finite(comparison.max_dimension_error_mm)?comparison.max_dimension_error_mm.toFixed(2):'未提供',tolerance=finite(comparison.tolerance_mm)?comparison.tolerance_mm.toFixed(2):'未提供';
      const diagnostic=comparison.provisional===true||matching.diagnostic_comparison_only===true;
      lines.push(`模型「${name}」：${diagnostic?'暂测偏差（仅供诊断）':'与预设的差值'}，长 / 宽 / 高 ${errors} mm；最大差值 ${maximum} mm，允许每项 ≤ ${tolerance} mm。`);
    }
  }
  if(matching?.state==='insufficient'){
    const diagnostics=matching.diagnostics||{},limits=diagnostics.limits||matching.limits||{};
    const fields=[['top_point_count','min_top_points','顶面有效点数','个'],['side_point_count','min_side_points','侧面有效点数','个'],['top_grid_coverage','min_top_grid_coverage','顶面网格覆盖率','%'],['top_corner_cells_observed','min_top_corner_cells','顶面角区数量','个'],['vertical_span_mm','min_vertical_span_mm','可见竖向跨度','mm']];
    for(const [actualKey,limitKey,label,unit] of fields){
      const actual=diagnostics[actualKey],limit=limits[limitKey];if(!finite(actual)||!finite(limit)||actual>=limit)continue;
      const format=value=>unit==='%'?`${Number((value*100).toFixed(2))}%`:`${Number(value.toFixed(3))} ${unit}`;
      lines.push(`${label}不足：实际 ${format(actual)}，至少需要 ${format(limit)}。`);
    }
  }
  return lines.length?lines:['暂无详细说明。'];
}
function matchingFailureReason(matching){
  const reason=text(matching?.reason),count=S.shown?.result?.support_plane_candidate_count;
  // Older results lack structured checks. Preserve the distinction between a
  // failed prerequisite and an executed dimension comparison in that case.
  if(matching?.state==='insufficient'&&reason.includes('支撑面')&&finite(count)&&count!==1)return `检测到 ${count} 个候选支撑面；要求 1 个，尺寸匹配尚未执行。`;
  return reason||'本帧没有得到唯一的预设候选，请查看下方诊断。';
}
function matchingNextAction(matching){
  if(matching?.next_action)return text(matching.next_action);
  if(matching?.state==='insufficient')return text(matching.reason).includes('支撑面')?'检查工作区域，只保留目标所在的支撑面，再观察。':'调整相机视角，让目标顶面和侧面更完整可见，再观察。';
  if(matching?.state==='ambiguous')return '核对相近模型的尺寸和公差；当前观测无法区分这些预设。';
  return '先核对观测范围、遮挡和物体分簇，再检查预设尺寸与允许公差。';
}
function matchingCheckLine(check){
  const label=text(check.label)||'匹配条件',unit=typeof check.unit==='string'?check.unit:'',format=value=>finite(value)?String(Number(value.toFixed(3))):text(value),withUnit=value=>`${format(value)}${unit?' '+unit:''}`;
  if(check.passed===null)return `${label}：尚未执行${check.reason?'；'+text(check.reason):''}。`;
  const values=[];
  if(check.actual!==null&&check.actual!==undefined)values.push('实际 '+withUnit(check.actual));
  if(check.limit!==null&&check.limit!==undefined)values.push('要求 '+withUnit(check.limit));
  return `${label}：${values.join('；')||'未通过'}${check.reason?'；'+text(check.reason):''}。`;
}
function appendMatchingFailure(cell,matching){
  const failure=document.createElement('div');failure.className='geometry-failure';
  const reason=document.createElement('p');reason.className='geometry-failure-reason';reason.textContent=matchingFailureReason(matching);failure.append(reason);
  const checks=Array.isArray(matching.checks)?matching.checks.filter(check=>check&&(check.passed===false||check.passed===null)):[];
  if(checks.length){const list=document.createElement('ul');list.className='geometry-checks';for(const check of checks){const row=document.createElement('li');row.classList.toggle('not-run',check.passed===null);row.textContent=matchingCheckLine(check);list.append(row);}failure.append(list);}
  const action=document.createElement('p');action.className='geometry-next-action';action.textContent='下一步：'+matchingNextAction(matching);failure.append(action);cell.append(failure);
}
function comparisonMeasurement(matching){
  const model=candidateModel(matching);
  if(model)return {model,nominal:matching.nominal_dimensions_mm,errors:matching.absolute_dimension_errors_mm,tolerance:matching.tolerance_mm,candidate:true};
  // A single comparison can be shown as a reference without promoting it to a match.
  const comparisons=matching?.model_comparisons;
  if(!Array.isArray(comparisons)||comparisons.length!==1)return null;
  const comparison=comparisons[0],reference=S.status.geometry_settings?.models?.find(value=>value.id===comparison.model_id);
  if(!reference||!point(reference.dimensions_cm))return null;
  const nominal=reference.dimensions_cm.map(v=>v*10);nominal.splice(0,2,...nominal.slice(0,2).sort((a,b)=>b-a));
  return {model:reference,nominal,errors:comparison.absolute_dimension_errors_mm,tolerance:comparison.tolerance_mm,candidate:false,provisional:comparison.provisional===true||matching?.diagnostic_comparison_only===true};
}
function refinementSupportState(refinement){
  const diagnostics=refinement?.diagnostics||{};return refinement?.support_state??diagnostics.support_state??({unique_local_support:'available',local_support_ambiguous:'ambiguous',local_support_points_insufficient:'insufficient',local_support_not_observed:'insufficient',empty_object:'insufficient'}[refinement?.support_reason??diagnostics.support_reason]);
}
function refinementLines(refinement){
  if(!refinement||refinement.state==='disabled')return [];
  const lines=[refinement.reason].filter(Boolean).map(text),diagnostics=refinement.diagnostics||{};
  const supportState=refinementSupportState(refinement);if(supportState)lines.push('局部支撑面：'+({available:'可用',ambiguous:'存在歧义',insufficient:'证据不足'}[supportState]||text(supportState)));
  for(const [key,label,unit] of [['dense_point_count','密集点数','个'],['local_support_point_count','局部支撑面点数','个'],['local_support_rmse_mm','局部支撑面残差','mm'],['processing_ms','精细分析耗时','ms']]){
    const alias={local_support_point_count:'support_inlier_count',local_support_rmse_mm:'support_rmse_mm'}[key],value=diagnostics[key]??refinement[key]??(alias?diagnostics[alias]??refinement[alias]:undefined);if(finite(value))lines.push(`${label}：${Number(value.toFixed(3))} ${unit}`);
  }
  return lines;
}
function geometryCell(item,valid){
  const cell=document.createElement('td');cell.className='geometry-cell';
  if(!valid){cell.textContent='—（当前不可用）';return cell;}
  const annotation=item.geometry_annotation,matching=annotation?.matching,boundary=annotation?.boundary,refinement=annotation?.refinement;
  if(!geometryFrameCurrent()){cell.textContent='几何配置已更新，等待新帧';return cell;}
  if(S.shown?.result?.geometry_feature_error){cell.textContent='本帧几何结果不可用';return cell;}
  if(!annotation){cell.textContent=(S.status.geometry_settings?.matching_enabled||S.status.geometry_settings?.boundary_enabled||S.status.geometry_settings?.detail_enabled)?'本帧几何结果不可用':'扩展关闭';return cell;}
  if(matching?.state==='disabled'&&boundary?.state==='disabled'&&(!refinement||refinement.state==='disabled')){cell.textContent='扩展关闭';return cell;}
  const model=candidateModel(matching),title=document.createElement('strong');title.dataset.category=geometryCategory(item);
  title.textContent=model?`模型候选 · ${model.name||SHAPE_LABELS[model.shape]||'几何模型'}`:({ambiguous:'待确认 · 多个预设相符',unmatched:geometryCategory(item)==='unmatched'?'几何检查未通过 · 未匹配':'待确认 · 尚无可用预设',insufficient:'待确认 · 匹配证据不足',disabled:'模型匹配关闭'}[matching?.state]||'待确认 · 尚无匹配结果');cell.append(title);
  function line(value,className=''){const span=document.createElement('span');span.textContent=value;if(className)span.className=className;cell.append(span);return span;}
  if(model)line(`形状：${SHAPE_LABELS[model.shape]||model.shape||'待核对'}`);
  const measurement=comparisonMeasurement(matching),observed=dimensionsText(matching?.observed_dimensions_mm??refinement?.observed_dimensions_mm),nominal=dimensionsText(measurement?.nominal),errors=dimensionsText(measurement?.errors),dimensions=document.createElement('dl');dimensions.className='geometry-measurements';
  const noComparison=matching?.state==='insufficient'?'前置条件未满足，尚未比较':matching?.state==='disabled'?'匹配关闭，尚未比较':'无唯一对照，请查看各模型比较';
  const observedLabel=['insufficient','ambiguous','unmatched'].includes(matching?.state)?'观测尺寸（待核对）':'观测尺寸';
  const differenceLabel=measurement?.provisional||matching?.diagnostic_comparison_only===true?'暂测偏差（仅供诊断）':'与预设的差值';
  for(const [label,value] of [[observedLabel,observed?`${observed} mm`:'尚无可用尺寸'],['预设尺寸',nominal?`${nominal} mm${measurement?.candidate?'':`（对照：${measurement.model.name}）`}`:matching?.state==='disabled'?'模型匹配关闭':'无唯一预设'],[differenceLabel,errors?`${errors} mm`:noComparison]]){
    const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=label;dd.textContent=value;dimensions.append(dt,dd);
  }
  cell.append(dimensions);
  const center=annotation.model_center;
  if(center){
    if(model&&matching.diagnostic_comparison_only!==true&&center.state==='available'&&point(center.center_camera_m)){
      line(`模型约束中心 X / Y / Z：${center.center_camera_m.map(mm).join(' / ')} mm`,'model-center');
      line('基于已匹配模型与支撑面估计；绝对精度尚未验证。','hint');
    }else line('模型约束中心：不可用。'+text(center.reason||'独立几何检查尚未通过。'),'hint');
  }
  if(finite(measurement?.tolerance))line(`允许每项差值 ≤ ${measurement.tolerance} mm`);
  if(boundary?.state==='available')line(boundary.polylines_px?.length?'边界：当前可见像素边界':'边界：已提取可见局部点');
  if(refinement&&refinement.state!=='disabled'){
    const state=refinement.state??refinementSupportState(refinement),good=['available','applied','refined','success'].includes(state);
    const supportName=annotation.support_reference?.mode==='scene_reference'?'工作区参考面':'局部支撑面';
    line(`精细分析：${good?'已获得几何测量':state==='insufficient'?'证据不足':state==='ambiguous'?`${supportName}存在歧义`:'待核对分析结果'}`,`geometry-refinement${good?'':' failed'}`);
    if(refinement.reason)line(text(refinement.reason),'geometry-refinement-reason');
  }
  const matchingFailed=['unmatched','ambiguous','insufficient'].includes(matching?.state);
  if(matchingFailed)appendMatchingFailure(cell,matching);
  const details=document.createElement('details'),summary=document.createElement('summary'),description=document.createElement('p'),key=trackKey(item);summary.textContent='差值、边界与分析细节';
  description.textContent=[...geometryReasonLines(matching,boundary),...refinementLines(refinement)].join('\n');details.append(summary,description);
  if(refinement&&typeof refinement==='object'){const raw=document.createElement('pre');raw.textContent=JSON.stringify(refinement,null,2);details.append(raw);}
  details.open=S.geometryDetailOpen.has(key);details.ontoggle=()=>{if(details.open)S.geometryDetailOpen.add(key);else S.geometryDetailOpen.delete(key);};details.onclick=event=>event.stopPropagation();cell.append(details);
  return cell;
}
function drawGeometry(item,sx,sy,w,h){
  if(!usable(item)||!geometryFrameCurrent()||S.shown?.result?.geometry_feature_error)return;
  const annotation=item.geometry_annotation,matching=annotation?.matching,model=candidateModel(matching),boundary=annotation?.boundary;
  if(boundary?.state==='available'){
    vctx.save();vctx.strokeStyle='#fff2a1';vctx.fillStyle='#fff2a1';vctx.lineWidth=1.7;
    for(const line of boundary.polylines_px||[]){if(!Array.isArray(line))continue;vctx.beginPath();let begun=false;for(const p of line){if(!Array.isArray(p)||p.length!==2||!p.every(finite)){begun=false;continue;}if(begun)vctx.lineTo(p[0]*sx,p[1]*sy);else{vctx.moveTo(p[0]*sx,p[1]*sy);begun=true;}}vctx.stroke();}
    for(const p of boundary.points_px||[]){if(!Array.isArray(p)||p.length!==2||!p.every(finite))continue;vctx.beginPath();vctx.arc(p[0]*sx,p[1]*sy,1.2,0,Math.PI*2);vctx.fill();}
    vctx.restore();
  }
  if(!model||!Array.isArray(item.pixel_bounds))return;
  const dims=dimensionsText(matching.nominal_dimensions_mm),lines=[`预设候选 · ${model.name||SHAPE_LABELS[model.shape]||'模型'}`,...(dims?[`预设 ${dims} mm`]:[])];
  vctx.save();vctx.font='10px system-ui';const maxWidth=Math.max(1,w-8),boxWidth=Math.min(maxWidth,Math.max(...lines.map(v=>vctx.measureText(v).width))+12),boxHeight=lines.length*15+6,tx=Math.max(2,Math.min(w-boxWidth-2,item.pixel_bounds[0]*sx)),ty=Math.max(2,Math.min(h-boxHeight-2,item.pixel_bounds[3]*sy+3));vctx.fillStyle='rgba(27,69,48,.9)';vctx.fillRect(tx,ty,boxWidth,boxHeight);vctx.fillStyle='white';lines.forEach((line,i)=>vctx.fillText(line,tx+6,ty+13+i*15,Math.max(1,boxWidth-12)));vctx.restore();
}
function roiImageAvailable(){return Boolean(S.shown?.result?.sample_id&&S.shown.image.naturalWidth===640&&S.shown.image.naturalHeight===480);}
function roiSessionCurrent(session){return Boolean(session&&session===S.status.last_result?.source_session&&S.status.state!=='starting');}
function roiFromPoints(a,b){return [Math.min(a[0],b[0]),Math.min(a[1],b[1]),Math.max(a[0],b[0]),Math.max(a[1],b[1])];}
function roiPixel(event){const rect=video.getBoundingClientRect(),image=S.shown.image;return [Math.round(Math.max(0,Math.min(image.naturalWidth,(event.clientX-rect.left)/rect.width*image.naturalWidth))),Math.round(Math.max(0,Math.min(image.naturalHeight,(event.clientY-rect.top)/rect.height*image.naturalHeight)))];}
function renderRoi(){const available=roiImageAvailable(),current=roiSessionCurrent(S.shown?.result?.source_session),draft=S.roiDraft,ready=available&&S.connected&&S.token&&!S.busy&&current;$('roiSelect').disabled=S.busy||!available;$('roiSelect').textContent=S.roiEditing?'退出框选':'框选工作区域';$('roiSelect').setAttribute('aria-pressed',String(S.roiEditing));video.classList.toggle('roi-editing',S.roiEditing);$('roiFull').disabled=!ready;$('roiApply').disabled=!ready||!draft||!roiSessionCurrent(draft.source_session)||!!S.roiDrag;const applied=S.shown?.result?.roi||S.status.workspace_roi,base=Array.isArray(applied)?`当前区域 [${applied.join(', ')}] px。`:'';let detail=!available?'收到 640 × 480 同帧图像后，可框选任意工作区域。':draft&&!roiSessionCurrent(draft.source_session)?'候选区域来自旧观察会话，请在当前画面重新框选。':draft?`候选区域 [${draft.roi.join(', ')}] px，尚未应用；当前结果仍使用原区域。`:S.roiEditing?'在画面上拖动，框住目标与其所在的局部承载面。':'点击“框选工作区域”拖出候选框，或点击“全图观察”直接应用全图。';if(available&&!fresh())detail+=' 当前是历史或过期画面，请确认相机视角仍一致；画面恢复后核对区域。';$('roiStatus').textContent=base+detail;$('roiStatus').classList.toggle('error-text',Boolean(draft&&!roiSessionCurrent(draft.source_session)));}
async function applyWorkspace(roi,sourceSession){if(S.busy)return;if(!roiImageAvailable()||!S.connected||!roiSessionCurrent(sourceSession)){notice('当前画面来源已改变或服务未连接，请在当前观察会话重新选择区域。',true);return;}S.busy=true;buttons();try{const response=await api('/api/live/roi',{roi,source_session:sourceSession});S.roiEditing=false;S.roiDraft=null;S.roiDrag=null;if(response?.state){S.status=response;S.token=response.csrf_token||S.token;if(response.last_result)queueFrame(response.last_result,response.metrics);renderStatus();}notice('工作区域已应用。当前记录已结束，正在重启相机观察；新会话将重新编号。');await poll();}catch(error){notice(error.message,true);}finally{S.busy=false;buttons();drawVideo();}}
function trackKey(item){return item.track_id!==null&&item.track_id!==undefined?String(item.track_id):`待关联 · ${item.id??'未知候选'}`;}
function color(item){const key=trackKey(item);let hash=0;for(const c of key)hash=(hash*31+c.charCodeAt(0))>>>0;return palette[hash%palette.length];}
function notice(message,error=false){$('notice').hidden=!message;$('notice').classList.toggle('error',error);$('notice').textContent=message||'';}
function age(){return S.shown&&finite(S.shown.baseAge)?S.shown.baseAge+(performance.now()-S.shown.receivedAt)/1000:Infinity;}
function backendObservationCurrent(result){if(!result||!Object.hasOwn(result,'freshness'))return true;const value=result.freshness;return value?.state==='fresh'&&value.current_observation_valid===true&&finite(value.max_age_s)&&value.max_age_s>=0;}
function freshnessLimit(result){return result?.freshness?Math.min(1,result.freshness.max_age_s):1;}
function fresh(){return Boolean(S.connected&&S.status.state==='running'&&S.shown?.result.source_session===S.status.last_result?.source_session&&!S.shown.backendRejected&&backendObservationCurrent(S.shown.result)&&backendObservationCurrent(S.status.last_result)&&age()<=Math.min(freshnessLimit(S.shown.result),freshnessLimit(S.status.last_result)));}
function usable(item){return fresh()&&(item.state||item.tracking_state)==='observed'&&(item.measurement_source===undefined||item.measurement_source==='geometry')&&item.track_id!==null&&item.track_id!==undefined&&point(item.center_camera_m);}
function capturePrediction(item){
  const p=item.capture_prediction,t=S.shown?.result?.timing?.capture_timestamp_s;
  return fresh() && item.track_id && (item.state||item.tracking_state)==='missing'
    && p?.state==='available' && p.measurement_source==='prediction'
    && p.time_basis==='current_frame_capture_time' && point(p.position_camera_m)
    && finite(t) && finite(p.target_timestamp_s) && Math.abs(t-p.target_timestamp_s)<1e-6
    && finite(p.horizon_s) && p.horizon_s>=0 && p.horizon_s<=2.000001 ? p : null;
}
function predictionCell(item){
  const cell=document.createElement('td'),p=capturePrediction(item);
  cell.className='prediction-column';
  if(!p){cell.textContent='—';return cell;}
  cell.textContent=`预测 ${p.position_camera_m.map(mm).join(' / ')} mm · 失测 ${p.horizon_s.toFixed(2)} s`;
  if(finite(p.model_position_radius_99_m)) cell.append(document.createTextNode(` · 模型误差半径 ${(p.model_position_radius_99_m*1000).toFixed(1)} mm`));
 cell.title='当前图像采集时刻的相机系预测；要求相机静止。未补偿相机运动，不是主机此刻位置。误差半径仅为模型估计，尚未实拍校验。';
  return cell;
}
function localizations(){return Array.isArray(S.shown?.result?.localizations)?S.shown.result.localizations:[];}
const RESULT_FILTERS={all:'全部',candidate:'模型候选',pending:'待确认',unmatched:'未匹配'};
function geometryCategory(item){
  if(!usable(item)||!geometryFrameCurrent()||S.shown?.result?.geometry_feature_error)return 'pending';
  const matching=item.geometry_annotation?.matching;
  if(candidateModel(matching))return 'candidate';
  if(matching?.state==='unmatched'&&S.status.geometry_settings?.models?.length)return 'unmatched';
  return 'pending';
}
function resultVisible(item){return S.resultFilter==='all'||geometryCategory(item)===S.resultFilter;}
function visibleLocalizations(){return localizations().filter(resultVisible);}
function renderResultFilters(){
  const all=localizations(),counts={all:all.length,candidate:0,pending:0,unmatched:0};for(const item of all)counts[geometryCategory(item)]++;
  for(const button of $('resultFilters').querySelectorAll('[data-result-filter]')){const kind=button.dataset.resultFilter;button.setAttribute('aria-pressed',String(S.resultFilter===kind));button.querySelector('span').textContent=counts[kind]??0;}
  const shown=visibleLocalizations(),hiddenSelected=S.selected!==null&&all.some(item=>trackKey(item)===S.selected)&&!shown.some(item=>trackKey(item)===S.selected);
  $('resultFilterSummary').textContent=`显示 ${shown.length} / ${all.length} 个结果 · 隐藏 ${all.length-shown.length} 个 · ${RESULT_FILTERS[S.resultFilter]}。仅筛选显示，不改变定位和记录。${hiddenSelected?' 已选目标在当前筛选中隐藏，选择仍保留。':''}${!fresh()&&all.length?' 历史或过期结果已归入待确认。':''}`;
}
function setResultFilter(value){if(!Object.hasOwn(RESULT_FILTERS,value))return;S.resultFilter=value;renderPositions();drawVideo();drawCloud();}

function selectTrack(key){S.selected=key;renderPositions();drawVideo();drawCloud();drawTrend();}
async function api(path,payload){const requestStartedAt=performance.now();const response=await fetch(path,{method:payload===undefined?'GET':'POST',cache:'no-store',headers:payload===undefined?{}:{'Content-Type':'application/json','X-CSRF-Token':S.token||''},body:payload===undefined?undefined:JSON.stringify(payload)});let result;try{result=await response.json();}catch{throw new Error(`服务响应无效（${response.status}）`);}if(!response.ok){const d=result.diagnosis||{};throw new Error([result.error||`请求失败（${response.status}）`,...(d.next_actions||[]).map(v=>'下一步：'+text(v))].map(text).join('\n'));}if(result?.last_result&&typeof result.last_result==='object')frameRequestTimes.set(result.last_result,requestStartedAt);return result;}
function buttons(){const state=S.status.state||'stopped',recording=S.status.recording||{};$('start').disabled=S.busy||!S.token||!S.connected||state==='running'||state==='starting';$('stop').disabled=S.busy||!S.connected||!['running','starting','error'].includes(state);$('record').disabled=S.busy||!S.connected||state!=='running'||recording.active===true||Boolean(recording.id&&recording.finished!==true);$('recordStop').disabled=S.busy||!S.connected||recording.active!==true;$('clearSelection').disabled=S.selected===null;renderRoi();geometryControls();captureControls();}
async function command(path,payload){if(S.busy)return;S.busy=true;buttons();try{await api(path,payload);notice('请求已提交，正在等待服务状态更新。');await poll();}catch(error){notice(error.message,true);}finally{S.busy=false;buttons();}}
function renderStatus(){syncGeometrySettings();const state=S.status.state||'stopped',labels={stopped:'观察已停止',starting:'正在启动相机',running:'正在观察',error:'视觉服务异常'};$('stateLabel').textContent=S.connected?(labels[state]||'状态未知'):'本地服务连接中断';$('stateDot').className='dot '+(!S.connected||state==='error'?'error':state==='running'?'running':'');const a=age();$('freshness').textContent=S.shown?`${fresh()?'当前显示帧':'历史或过期帧'} · ${finite(a)?'接收后 '+a.toFixed(2)+' 秒':'接收时间未知'}`:'等待首帧';$('freshness').classList.toggle('error-text',!!S.shown&&!fresh());$('staleBadge').hidden=!S.shown||fresh();$('staleBadge').textContent=state==='stopped'?'已停止 · 历史画面':!S.connected?'连接中断 · 位置不可用':'旧画面 · 位置不可用';const metrics=S.status.metrics||{};$('captureFps').textContent=finite(metrics.capture_fps)?metrics.capture_fps.toFixed(1):'—';$('processingFps').textContent=finite(metrics.processing_fps)?metrics.processing_fps.toFixed(1):'—';$('processingMs').textContent=finite(S.shown?.result?.processing_ms)?S.shown.result.processing_ms.toFixed(1):'—';$('frameCounts').textContent=[metrics.received_frames,metrics.processed_frames,metrics.skipped_frames].map(v=>finite(v)?v.toLocaleString('zh-CN'):'—').join(' / ');if(S.status.error){S.runtimeErrorShown=true;notice(text(S.status.error),true);}else if(S.shown?.result?.error){S.runtimeErrorShown=true;notice('本帧定位失败：'+text(S.shown.result.error),true);}else if(S.shown?.result?.geometry_feature_error){S.runtimeErrorShown=true;notice(text(S.shown.result.geometry_feature_error),true);}else if(S.runtimeErrorShown){S.runtimeErrorShown=false;notice('已收到新的视觉状态，前一帧错误不再代表当前结果。');}buttons();renderPositions();drawVideo();drawCloud();renderRecording();}
async function poll(){if(pollPending)return;pollPending=true;try{const value=await api('/api/live/status');if(Number.isInteger(value.geometry_revision)&&Number.isInteger(S.status.geometry_revision)&&value.geometry_revision<S.status.geometry_revision)return;if(Number.isInteger(value.capture_revision)&&Number.isInteger(S.status.capture_revision)&&value.capture_revision<S.status.capture_revision)return;S.status=value;S.connected=true;S.token=value.csrf_token;if(value.last_result)queueFrame(value.last_result,value.metrics);renderStatus();}catch(error){S.connected=false;notice(error.message,true);renderStatus();}finally{pollPending=false;}}
function mergeShownPacket(packet){const now=performance.now(),previousAge=age(),packetAge=packet.baseAge+(now-packet.receivedAt)/1000;S.shown={...S.shown,...packet,baseAge:Math.max(previousAge,packetAge),receivedAt:now,backendRejected:S.shown.backendRejected||packet.backendRejected};}
function queueFrame(result,metrics){
  if(!result?.sample_id||!result.image_url)return;
  const receivedAt=performance.now(),requestStartedAt=frameRequestTimes.get(result);
  const reportedAges=[result.received_age_s,result.freshness?.receive_age_s,metrics?.last_frame_age_s].filter(value=>finite(value)&&value>=0);
  // The snapshot can wait in transit or JSON decoding. Charge the entire round
  // trip conservatively, then continue aging while its exact image is loading.
  const requestAge=finite(requestStartedAt)?Math.max(0,receivedAt-requestStartedAt)/1000:0;
  const baseAge=(reportedAges.length?Math.max(...reportedAges):Infinity)+requestAge;
  const packet={result,baseAge,receivedAt,backendRejected:!backendObservationCurrent(result)};
  if(S.shown?.result.sample_id===result.sample_id&&S.shown.result.source_session===result.source_session){mergeShownPacket(packet);return;}
  if(S.imageLoading){S.pendingImage=packet;return;}loadFrame(packet);
}
function loadFrame(packet){S.imageLoading=true;const image=new Image();let url;try{url=new URL(packet.result.image_url,location.href);if(url.origin!==location.origin)throw new Error('图像地址必须属于本地视觉服务');}catch(error){S.imageLoading=false;notice(error.message,true);return;}image.onload=()=>{
  // The image and all overlays are committed together only after this exact JPEG loads.
  const sameSession=!S.status.last_result||S.status.last_result.source_session===packet.result.source_session;
  if(sameSession){S.shown={...packet,image};video.parentElement.style.aspectRatio=`${image.naturalWidth} / ${image.naturalHeight}`;$('videoEmpty').hidden=true;if(S.fittedSession!==packet.result.source_session){S.fittedSession=packet.result.source_session;fitView();}rememberTrend();renderStatus();drawTrend();}
  finishImage(packet);
};image.onerror=()=>{notice('当前采样图像加载失败。保留上一帧；没有用新结果覆盖旧画面。',true);finishImage(packet);};image.src=url.href;}
function finishImage(packet){S.imageLoading=false;const next=S.pendingImage;S.pendingImage=null;if(!next)return;if(S.shown?.result.sample_id===next.result.sample_id&&S.shown.result.source_session===next.result.source_session){mergeShownPacket(next);renderStatus();}else loadFrame(next);}
function resize(canvas,context){const rect=canvas.getBoundingClientRect(),ratio=Math.min(2,window.devicePixelRatio||1),w=Math.max(1,Math.round(rect.width*ratio)),h=Math.max(1,Math.round(rect.height*ratio));if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}context.setTransform(ratio,0,0,ratio,0,0);return [rect.width,rect.height];}
function drawVideo(){const [w,h]=resize(video,vctx);vctx.clearRect(0,0,w,h);if(!S.shown)return;const {image,result}=S.shown,sx=w/image.naturalWidth,sy=h/image.naturalHeight;vctx.drawImage(image,0,0,w,h);const roi=result.roi||S.status.workspace_roi;if(Array.isArray(roi)&&roi.length===4){const [x0,y0,x1,y1]=roi;vctx.fillStyle='rgba(12,33,20,.32)';vctx.beginPath();vctx.rect(0,0,w,h);vctx.rect(x0*sx,y0*sy,(x1-x0)*sx,(y1-y0)*sy);vctx.fill('evenodd');vctx.strokeStyle='rgba(255,255,255,.7)';vctx.lineWidth=1;vctx.strokeRect(x0*sx,y0*sy,(x1-x0)*sx,(y1-y0)*sy);}
  visibleLocalizations().forEach(item=>{if(!Array.isArray(item.pixel_bounds)||item.pixel_bounds.length!==4||!item.pixel_bounds.every(finite))return;const [x0,y0,x1,y1]=item.pixel_bounds,key=trackKey(item),valid=usable(item),chosen=S.selected===key,c=valid?color(item):'#8b8176';vctx.globalAlpha=S.selected!==null&&!chosen ? .35 : 1;vctx.setLineDash(valid?[]:[5,4]);vctx.strokeStyle='white';vctx.lineWidth=chosen?4.5:2.5;vctx.strokeRect(x0*sx,y0*sy,(x1-x0)*sx,(y1-y0)*sy);vctx.strokeStyle=c;vctx.lineWidth=chosen?2.8:1.5;vctx.strokeRect(x0*sx,y0*sy,(x1-x0)*sx,(y1-y0)*sy);vctx.setLineDash([]);vctx.font='bold 11px system-ui';const title=key+(valid?'':' · 待确认'),tw=Math.min(w-2,vctx.measureText(title).width+14),tx=Math.max(0,Math.min(w-tw,x0*sx)),ty=Math.max(0,y0*sy-22);vctx.fillStyle=c;vctx.fillRect(tx,ty,tw,21);vctx.fillStyle='white';vctx.fillText(title,tx+7,ty+15);drawGeometry(item,sx,sy,w,h);vctx.globalAlpha=1;});
 if(S.roiDraft?.source_session===result.source_session){const [x0,y0,x1,y1]=S.roiDraft.roi;vctx.save();vctx.strokeStyle='#ffdd62';vctx.lineWidth=2.5;vctx.setLineDash([8,5]);vctx.strokeRect(x0*sx,y0*sy,(x1-x0)*sx,(y1-y0)*sy);vctx.restore();}
 $('sampleLabel').textContent=String(result.sample_id).slice(-14);$('frameMeta').textContent=`会话 ${result.source_session||'未知'} · 同帧图像与结果 ${result.sample_id} · ${image.naturalWidth} × ${image.naturalHeight} px`;
}
function renderPositions(){const items=visibleLocalizations();renderResultFilters();$('positionRows').replaceChildren();$('positionEmpty').hidden=items.length>0;$('positionEmpty').textContent=S.shown?.result?.error?'本帧处理失败，没有可用位置。':S.shown?(localizations().length?'当前筛选没有结果，可切换“全部”或“待确认”查看。':'本帧没有可用物体观测。请检查画面与下方原因。'):'开始观察后显示物体位置。';items.forEach(item=>{const key=trackKey(item),valid=usable(item),row=document.createElement('tr');row.dataset.trackId=key;row.classList.toggle('selected',S.selected===key);row.classList.toggle('invalid',!valid);const td=document.createElement('td'),button=document.createElement('button'),mark=document.createElement('i');mark.style.background=valid?color(item):'#a29a90';button.type='button';button.setAttribute('aria-pressed',String(S.selected===key));button.append(mark,document.createTextNode(key));button.onclick=event=>{event.stopPropagation();selectTrack(key);};td.append(button);row.append(td);const state=!fresh()?'过期 / 历史':(item.state||item.tracking_state)==='missing'?'未检出':(item.state||item.tracking_state)==='uncertain'?'关联不确定':valid?'本帧已观测':'位置无效',xyz=valid?item.center_camera_m:[null,null,null];const values=[state,...xyz.map(mm),valid&&Array.isArray(item.pixel_center)?item.pixel_center.map(v=>finite(v)?v.toFixed(1):'—').join(', '):'—',valid&&finite(item.point_count)?item.point_count.toLocaleString('zh-CN'):'—'];for(const value of values){const cell=document.createElement('td');cell.textContent=value;row.append(cell);}row.append(geometryCell(item,valid),predictionCell(item));row.onclick=()=>selectTrack(key);$('positionRows').append(row);});$('visualReasons').replaceChildren();for(const reason of S.shown?.result?.visual_blockers||[]){const li=document.createElement('li');li.textContent=Object.hasOwn(VISUAL_REASONS,reason)?VISUAL_REASONS[reason]:text(reason);$('visualReasons').append(li);}$('resultRaw').textContent=S.shown?JSON.stringify({sample_id:S.shown.result.sample_id,source_session:S.shown.result.source_session,displayed_age_s:finite(age())?age():null,current_position_usable:fresh(),localizations:S.shown.result.localizations,visual_blockers:S.shown.result.visual_blockers,diagnostics:S.shown.result.diagnostics,geometry_revision:S.shown.result.geometry_revision,geometry_feature_error:S.shown.result.geometry_feature_error},null,2):'尚无采样';buttons();}
// Pure orthographic drawing primitives reused from the existing local renderer.
const add=(a,b)=>a.map((v,i)=>v+b[i]),sub=(a,b)=>a.map((v,i)=>v-b[i]),dot=(a,b)=>a.reduce((n,v,i)=>n+v*b[i],0);
function basis(){return {r:[-Math.sin(S.yaw),Math.cos(S.yaw),0],u:[-Math.cos(S.yaw)*Math.sin(S.pitch),-Math.sin(S.yaw)*Math.sin(S.pitch),Math.cos(S.pitch)],d:[Math.cos(S.yaw)*Math.cos(S.pitch),Math.sin(S.yaw)*Math.cos(S.pitch),Math.sin(S.pitch)]};}
function project(p,b=basis()){const v=sub(p,S.center);return [width*.5+dot(v,b.r)*scale,height*.52-dot(v,b.u)*scale,dot(v,b.d)];}
function rotate(v,q=[0,0,0,1]){const [x,y,z,w]=q;return [(1-2*y*y-2*z*z)*v[0]+(2*x*y-2*z*w)*v[1]+(2*x*z+2*y*w)*v[2],(2*x*y+2*z*w)*v[0]+(1-2*x*x-2*z*z)*v[1]+(2*y*z-2*x*w)*v[2],(2*x*z-2*y*w)*v[0]+(2*y*z+2*x*w)*v[1]+(1-2*x*x-2*y*y)*v[2]];}
function line(a,b,c,lw=1){const p=project(a),q=project(b);ctx.beginPath();ctx.moveTo(p[0],p[1]);ctx.lineTo(q[0],q[1]);ctx.strokeStyle=c;ctx.lineWidth=lw;ctx.stroke();}
function box(value,c){if(!point(value?.position)||!point(value?.size))return;const vertices=[];for(const x of [-1,1])for(const y of [-1,1])for(const z of [-1,1])vertices.push(add(value.position,rotate([x*value.size[0]/2,y*value.size[1]/2,z*value.size[2]/2],value.quaternion_xyzw)));for(let i=0;i<8;i++)for(const d of [1,2,4])if((i^d)>i)line(vertices[i],vertices[i^d],c,1.3);}
function fitView(){const g=S.shown?.result.geometry||{},points=[...(g.points||[]),...(g.clusters||[]).flatMap(c=>c.points||[])].filter(point);if(!points.length)return;const low=[Infinity,Infinity,Infinity],high=[-Infinity,-Infinity,-Infinity];for(const p of points)for(let i=0;i<3;i++){low[i]=Math.min(low[i],p[i]);high[i]=Math.max(high[i],p[i]);}S.center=low.map((v,i)=>(v+high[i])/2);S.radius=Math.max(.03,Math.hypot(...high.map((v,i)=>v-low[i]))/2);S.zoom=1;}
function rgb(value){return Array.isArray(value)?`rgb(${value.slice(0,3).map(v=>Math.round(Math.max(0,Math.min(1,v))*255)).join(',')})`:'#9aa994';}
function drawCloud(){[width,height]=resize(cloud,ctx);ctx.clearRect(0,0,width,height);const g=S.shown?.result.geometry;const available=!!(g?.points?.length||g?.clusters?.some(c=>c.points?.length));$('cloudEmpty').hidden=available;$('frameLabel').textContent=g?.frame?`${g.frame} · m${fresh()?'':' · 历史'}`:'坐标系待载入';if(!g)return;scale=Math.min(width,height)*.39/Math.max(.03,S.radius)*S.zoom;const b=basis(),dots=[],life=fresh()?1:.3;if($('showOriginal').checked)(g.points||[]).forEach((p,i)=>{if(point(p))dots.push({p:project(p,b),color:rgb(g.colors?.[i]),size:1.5,alpha:life*(S.selected===null?1:.2)});});const locations=localizations();if($('showClusters').checked)(g.clusters||[]).forEach((cluster,i)=>{const item=locations.find(v=>v.id===cluster.id)||{id:cluster.id};if(!resultVisible(item))return;const chosen=S.selected===trackKey(item);(cluster.points||[]).forEach(p=>{if(point(p))dots.push({p:project(p,b),color:color(item),size:chosen?2.8:2,alpha:life*(S.selected===null||chosen?1:.18)});});});dots.sort((a,b)=>b.p[2]-a.p[2]);for(const d of dots){ctx.globalAlpha=d.alpha;ctx.fillStyle=d.color;ctx.fillRect(d.p[0],d.p[1],d.size,d.size);}ctx.globalAlpha=life;if($('showBoxes').checked){(g.boxes||[]).forEach(v=>{const item=locations.find(value=>value.id===v.name);if(!item||resultVisible(item))box(v,'#63805a');});(g.clusters||[]).forEach(c=>{const item=locations.find(v=>v.id===c.id)||{id:c.id};if(c.box&&resultVisible(item))box(c.box,color(item));});}ctx.globalAlpha=1;}
function rememberTrend(){const result=S.shown?.result;if(!result||result.sample_id===S.lastTrendSample)return;if(S.historySession!==result.source_session){S.history.clear();S.historySession=result.source_session;S.selected=null;}S.lastTrendSample=result.sample_id;for(const item of localizations()){const key=trackKey(item),rows=S.history.get(key)||[];rows.push({xyz_mm:usable(item)?item.center_camera_m.map(v=>v*1000):null,t:performance.now()/1000});if(rows.length>120)rows.shift();S.history.set(key,rows);}}
function recordingData(){const active=S.status.recording;if(active?.active||active?.summary)return active;const records=S.status.recordings||[];return records.at(-1)||active||null;}
function sameRecordingSession(record){return Boolean(record?.source_session&&record.source_session===S.shown?.result?.source_session);}
function renderRecording(){const record=recordingData(),active=S.status.recording?.active===true,saving=Boolean(record?.id&&!active&&record.finished!==true),historical=Boolean(record?.id&&!sameRecordingSession(record));$('recordingState').textContent=active?'正在记录':saving?'正在保存记录':historical?'历史会话记录':record?.id?'已有记录':'未开始记录';const elapsed=finite(record?.elapsed_s)?record.elapsed_s:0,duration=finite(record?.duration_s)?record.duration_s:30;$('recordingProgress').style.width=`${Math.min(100,Math.max(0,elapsed/duration*100))}%`;$('recordingText').textContent=active?`已记录 ${elapsed.toFixed(1)} / ${duration} 秒 · ${record.sample_count??0} 个处理样本${record.write_dropped_count?' · 写入丢弃 '+record.write_dropped_count+' 个':''}。请保持相机和目标静止。`:record?.id?`${historical?'历史会话记录':'记录'} ${record.id} · ${record.sample_count??record.summary?.total_samples??0} 个样本。${saving?'正在保存，完成前不能开始下一段记录。':historical?'这份摘要属于先前的观察会话，不与当前同号目标关联。':'检查缺失、歧义与重复样本后再解释波动。'}`:'保持相机和目标静止，再记录 30 秒。记录所有处理样本与异常状态，不将重复画面计为独立测量。';$('recordingRaw').textContent=record?JSON.stringify(record,null,2):'尚无记录';const tracks=record?.summary?.tracks||[];$('recordingSummary').replaceChildren();if(record?.summary){const totals=document.createElement('div');totals.textContent=`唯一处理样本 ${record.summary.total_samples??0} · 重复样本 ${record.summary.duplicate_samples??0} · 定位处理失败 ${record.summary.failed_samples??0} · 几何分析失败 ${record.geometry_summary?.failed_samples??0} · 歧义状态记录 ${record.summary.uncertain_observations??0} · 写入丢弃 ${record.write_dropped_count??0}`;$('recordingSummary').append(totals);}for(const reason of record?.geometry_summary?.failure_reasons||[]){const row=document.createElement('div');row.className='error-text';row.textContent='几何分析失败原因：'+text(reason);$('recordingSummary').append(row);}for(const item of tracks){const row=document.createElement('div'),std=Array.isArray(item.sigma_xyz_mm)?item.sigma_xyz_mm.map(v=>finite(v)?v.toFixed(2):'—').join(' / '):'—';row.textContent=`${item.track_id} · 有效 ${item.n_valid??0} / 缺失 ${item.n_missing??item.missing_count??0} / 歧义 ${item.n_uncertain??item.uncertain_count??0} · XYZ 标准差 ${std} mm · P95 半径 ${finite(item.p95_radius_mm)?item.p95_radius_mm.toFixed(2):'—'} mm · 漂移 ${finite(item.drift_mm)?item.drift_mm.toFixed(2):'—'} mm`;$('recordingSummary').append(row);}if(record?.error){const row=document.createElement('div');row.className='error-text';row.textContent='记录错误：'+text(record.error);$('recordingSummary').append(row);}for(const [path,label] of (record?.finished===true?[[record.report_url,'下载 JSON 报告'],[record.csv_url,'下载 CSV（原始 XYZ 单位 m）']]:[])){if(!path)continue;try{const url=new URL(path,location.href);if(url.origin!==location.origin)continue;const link=document.createElement('a');link.href=url.href;link.download=String(record.id)+(label.includes('CSV')?'.csv':'.json');link.textContent=label;link.className='download-link';$('recordingSummary').append(link);}catch{}}
 drawTrend();}
function drawTrend(){const [w,h]=resize(trend,tctx);tctx.clearRect(0,0,w,h);const record=recordingData(),tracks=sameRecordingSession(record)?record?.summary?.tracks||[]:[];let key=S.selected||tracks.find(t=>t.n_valid>0)?.track_id||S.history.keys().next().value;key=key==null?null:String(key);const recorded=tracks.find(t=>String(t.track_id)===key);const rows=Array.isArray(recorded?.history)&&recorded.history.length?recorded.history:S.history.get(key)||[];const valid=rows.filter(r=>point(r.xyz_mm));if(!key||valid.length<2){$('trendLabel').textContent='选择一个持续可见目标';tctx.fillStyle='#8a987b';tctx.font='11px system-ui';tctx.fillText('等待至少两个有效样本',18,h/2);return;}const origin=valid[0].xyz_mm,range=Math.max(.5,...valid.flatMap(r=>r.xyz_mm.map((v,i)=>Math.abs(v-origin[i]))))*1.15,left=42,right=w-15,top=15,bottom=h-24;const xx=i=>left+i/Math.max(1,rows.length-1)*(right-left),yy=v=>(top+bottom)/2-v/range*(bottom-top)/2;$('trendLabel').textContent=`${key} · ${recorded?.history?.length?'记录中的原始样本':'最近显示样本'} · ${valid.length} 个有效值`;tctx.font='10px system-ui';tctx.strokeStyle='#dce4d3';tctx.lineWidth=1;for(const v of [-range,0,range]){const y=yy(v);tctx.beginPath();tctx.moveTo(left,y);tctx.lineTo(right,y);tctx.stroke();tctx.fillStyle='#87967b';tctx.fillText(v.toFixed(1),3,y+4);}['#b77764','#6d9365','#6d8faf'].forEach((c,axis)=>{tctx.strokeStyle=c;tctx.lineWidth=1.6;tctx.beginPath();let started=false;rows.forEach((row,i)=>{if(!point(row.xyz_mm)){started=false;return;}const x=xx(i),y=yy(row.xyz_mm[axis]-origin[axis]);if(started)tctx.lineTo(x,y);else tctx.moveTo(x,y);started=true;});tctx.stroke();});tctx.fillStyle='#87967b';tctx.fillText('样本顺序',Math.max(left,right-45),h-7);}
$('geometryMatching').onchange=()=>{if(S.geometryDraft){S.geometryDraft.matching_enabled=$('geometryMatching').checked;geometryChanged();}};
$('geometryBoundary').onchange=()=>{if(S.geometryDraft){S.geometryDraft.boundary_enabled=$('geometryBoundary').checked;geometryChanged();}};
$('geometryDetail').onchange=()=>{if(S.geometryDraft){S.geometryDraft.detail_enabled=$('geometryDetail').checked;geometryChanged();}};
$('geometryBaseline').onclick=()=>{if(!S.geometryDraft||S.busy)return;for(const key of ['matching_enabled','boundary_enabled','detail_enabled'])S.geometryDraft[key]=false;for(const id of ['geometryMatching','geometryBoundary','geometryDetail'])$(id).checked=false;geometryChanged();setResultFilter('all');geometryFeedback('已将草稿设为基础定位：三个功能关闭。点击“保存并应用”后生效，模型库保留。');};
for(const button of $('resultFilters').querySelectorAll('[data-result-filter]'))button.onclick=()=>setResultFilter(button.dataset.resultFilter);
$('geometryAdd').onclick=()=>{if(!S.geometryDraft||S.geometryDraft.models.length>=12||S.busy)return;S.geometryDraft.models.push({id:'model_'+crypto.randomUUID().replaceAll('-','').slice(0,16),name:'新几何模型',shape:'cuboid',dimensions_cm:[5,5,5],tolerance_mm:8});geometryChanged();renderGeometryEditor();$('geometryEditor').open=true;};
$('geometryReload').onclick=()=>{syncGeometrySettings(true);geometryFeedback('已载入当前生效配置，未保存修改已撤销。');};
$('geometryApply').onclick=applyGeometry;
$('supportMode').onchange=()=>{if(S.geometryDraft){S.geometryDraft.support_mode=$('supportMode').value;geometryChanged();}};
$('depthWidth').onchange=()=>{S.captureDirty=true;captureControls();};
$('captureApply').onclick=applyCapture;
$('captureReload').onclick=()=>captureControls(true);
$('roiSelect').onclick=()=>{if(!roiImageAvailable()||S.busy)return;S.roiEditing=!S.roiEditing;S.roiDrag=null;if(S.roiEditing)S.roiDraft=null;renderRoi();drawVideo();};
$('roiApply').onclick=()=>{if(S.roiDraft)applyWorkspace(S.roiDraft.roi,S.roiDraft.source_session);};
$('roiFull').onclick=()=>{if(roiImageAvailable())applyWorkspace([0,0,S.shown.image.naturalWidth,S.shown.image.naturalHeight],S.shown.result.source_session);};
video.addEventListener('pointerdown',event=>{if(!S.roiEditing||S.busy||!roiImageAvailable()||event.button!==0)return;event.preventDefault();S.roiDrag={start:roiPixel(event),source_session:S.shown.result.source_session,pointerId:event.pointerId};S.roiDraft=null;video.setPointerCapture(event.pointerId);renderRoi();});
video.addEventListener('pointermove',event=>{if(!S.roiDrag||S.roiDrag.pointerId!==event.pointerId)return;event.preventDefault();S.roiDraft={roi:roiFromPoints(S.roiDrag.start,roiPixel(event)),source_session:S.roiDrag.source_session};renderRoi();drawVideo();});
function finishRoi(event,cancel=false){if(!S.roiDrag||S.roiDrag.pointerId!==event.pointerId)return;const source=S.roiDrag.source_session,roi=roiFromPoints(S.roiDrag.start,roiPixel(event));S.roiDrag=null;S.roiDraft=!cancel&&roi[2]-roi[0]>=2&&roi[3]-roi[1]>=2?{roi,source_session:source}:null;if(video.hasPointerCapture(event.pointerId))video.releasePointerCapture(event.pointerId);renderRoi();drawVideo();}
video.addEventListener('pointerup',event=>finishRoi(event));video.addEventListener('pointercancel',event=>finishRoi(event,true));
$('start').onclick=()=>command('/api/live/start',{});$('stop').onclick=()=>command('/api/live/stop',{});$('record').onclick=()=>command('/api/live/record',{duration_s:30});$('recordStop').onclick=()=>command('/api/live/record/stop',{});$('clearSelection').onclick=()=>selectTrack(null);['showOriginal','showClusters','showBoxes'].forEach(id=>$(id).onchange=drawCloud);$('resetView').onclick=()=>{S.yaw=2.25;S.pitch=.55;fitView();drawCloud();};$('zoomIn').onclick=()=>{S.zoom=Math.min(6,S.zoom*1.2);drawCloud();};$('zoomOut').onclick=()=>{S.zoom=Math.max(.25,S.zoom/1.2);drawCloud();};cloud.addEventListener('pointerdown',event=>{drag={x:event.clientX,y:event.clientY,yaw:S.yaw,pitch:S.pitch};cloud.setPointerCapture(event.pointerId);});cloud.addEventListener('pointermove',event=>{if(!drag)return;S.yaw=drag.yaw+(event.clientX-drag.x)*.009;S.pitch=Math.max(-1.4,Math.min(1.4,drag.pitch+(event.clientY-drag.y)*.008));drawCloud();});function release(event){drag=null;if(cloud.hasPointerCapture(event.pointerId))cloud.releasePointerCapture(event.pointerId);}cloud.addEventListener('pointerup',release);cloud.addEventListener('pointercancel',release);cloud.addEventListener('wheel',event=>{event.preventDefault();S.zoom=Math.max(.25,Math.min(6,S.zoom*Math.exp(-event.deltaY*.001)));drawCloud();},{passive:false});new ResizeObserver(()=>{drawVideo();drawCloud();drawTrend();}).observe(document.querySelector('.workspace'));
// Expiry continues locally even if a pending status request stalls.
let lastFreshness=null;
setInterval(()=>{const current=fresh();if(S.shown){const a=age();$('freshness').textContent=`${current?'当前显示帧':'历史或过期帧'} · ${finite(a)?'接收后 '+a.toFixed(2)+' 秒':'接收时间未知'}`;$('freshness').classList.toggle('error-text',!current);$('staleBadge').hidden=current;}if(current!==lastFreshness){lastFreshness=current;renderPositions();drawVideo();drawCloud();}},200);
// Poll serially; the next request is scheduled only after the previous settles.
async function pollLoop(){await poll();setTimeout(pollLoop,200);}pollLoop();
