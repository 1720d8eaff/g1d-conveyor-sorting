import subprocess
from pathlib import Path

SOURCE = Path(__file__).parents[1] / 'src/g1_move/static/control.js'


def run_console(scenario):
    script = r"""
const fs=require('node:fs'), vm=require('node:vm'), assert=require('node:assert/strict');
const elements=new Map();
const element=id=>{
  if(!elements.has(id))elements.set(id,{
    checked:false, disabled:false, hidden:false, textContent:'',
    classList:{toggle(){}},replaceChildren(){},append(){},setAttribute(){},
  });
  return elements.get(id);
};
const document={hidden:false,getElementById:element};
const context=vm.createContext({document,assert,performance:{now:()=>100},console});
let source=fs.readFileSync(process.argv[1],'utf8');
source=source.slice(0,source.indexOf("  $('enableButton').addEventListener"));
const setup=`
  sessionMode='hardware'; connected=true; frameAt=100; token='test';
  state={mode:'hardware',hardware_enabled:true,epoch:3,backend_state:'ARMED',
    feedback_fresh:true,status:'locked',owner:null,lease:null,operation:null,
    precision_profile:{profile_id:'upper',strategy_kind:'upper',allow_tracking:true,allow_restore:false},
    precision_runtime:{prepared:false,epoch:3,profile_id:'upper'},
    precision_experiment:{active:false,entry:{qualified:true},phase:'idle'}};
  render=()=>renderPrecision();
`;
vm.runInContext(source+setup+'\n globalThis.result=(async()=>{'+process.argv[2]+'})();\n})();',context);
context.result.catch(error=>{console.error(error);process.exitCode=1;});
"""
    result = subprocess.run(['node', '-e', script, str(SOURCE), scenario],
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_upper_console_separates_prepare_transfer_tracking_and_stopped_state():
    run_console(r"""
      const calls=[];
      request=async(path,payload,timeout)=>{
        calls.push({path,payload,timeout});
        const next=JSON.parse(JSON.stringify(state));
        if(path==='/api/precision/prepare')next.precision_runtime.prepared=true;
        if(path==='/api/precision/begin')Object.assign(next.precision_experiment,
          {active:true,phase:'support_transfer',run_id:'run1',compensation_updates:0});
        if(path==='/api/precision/tracking')next.precision_experiment.phase='tracking';
        return next;
      };
      render();
      assert.equal(canBeginPrecision(),false);
      assert.equal(canPreparePrecision(),true);
      await preparePrecision();
      assert.equal(calls[0].path,'/api/precision/prepare');
      assert.ok(calls[0].timeout>=12000);
      assert.equal(canPreparePrecision(),false);
      assert.equal(canBeginPrecision(),false);
      $('precisionReady').checked=true;
      assert.equal(canBeginPrecision(),true);
      await beginPrecision();
      assert.equal(calls[1].path,'/api/precision/begin');
      assert.equal($('precisionReady').checked,false);
      state.precision_experiment.phase='ready_to_track';
      state.precision_experiment.compensation_updates=5;
      render();
      assert.equal(canRestorePrecision(),false);
      $('precisionReady').checked=true;
      await restorePrecision();
      assert.equal(calls[2].path,'/api/precision/tracking');
      assert.equal($('precisionReady').checked,false);
      assert.ok($('precisionStatus').textContent.includes('正在恢复原目标'));
      assert.equal($('precisionStatus').textContent.includes('0.5'),false);
      state.precision_experiment.phase='holding';render();
      assert.ok($('precisionStatus').textContent.includes('保持阶段'));
      state.backend_state='RECOVERY_REQUIRED';
      state.precision_runtime.prepared=false;
      Object.assign(state.precision_experiment,{requires_recovery:true,active:false});
      render();
      assert.ok($('precisionStatus').textContent.includes('已锁定'));
      assert.equal($('precisionStatus').textContent.includes('已进入保持'),false);
      assert.equal(calls.length,3);
    """)


def test_late_prepare_after_stop_cannot_restore_ui_readiness():
    run_console(r"""
      let resolvePrepare;
      request=(path,payload,timeout)=>new Promise(resolve=>{resolvePrepare=resolve;});
      const pending=preparePrecision();
      assert.equal(precisionPreparePending,true);
      assert.equal(canPreparePrecision(),false);
      assert.equal(canBeginPrecision(),false);
      assert.equal(precisionNeedsStop(),true);
      const old=JSON.parse(JSON.stringify(state));old.precision_runtime.prepared=true;
      dropLease('STOP');
      state.epoch=4;state.backend_state='RECOVERY_REQUIRED';
      state.precision_runtime.prepared=false;
      resolvePrepare(old);
      await pending;
      assert.equal(state.epoch,4);
      assert.equal(precisionPrepared(),false);
      assert.equal(precisionPreparePending,false);
      assert.equal(canBeginPrecision(),false);
    """)


def test_entry_failure_displays_real_blocker_without_enabling_start():
    run_console(r"""
      state.precision_runtime.prepared=true;
      $('precisionReady').checked=true;
      axes=[{name:'left_wrist_pitch_joint',label:'左手腕俯仰'}];
      state.precision_experiment.entry={
        qualified:false,entry_kind:'strict_raw_static',raw_command_overlap_s:0,
        required_duration_s:3,raw_static:{continuous_duration_s:.01,
          current_reasons:[],last_reset_reasons:['raw_dq_exceeded_left_wrist_pitch_joint']}};
      render();
      assert.equal($('precisionBegin').disabled,true);
      assert.match($('precisionStatus').textContent,/左手腕俯仰原始速度越界/);
      assert.match($('precisionStatus').textContent,/0.03 rad\/s/);
      state.precision_experiment.entry={
        qualified:false,entry_kind:'bounded_support_transfer',raw_command_overlap_s:3.01,
        required_duration_s:3,q_span_budget_rad:.001,diagnostic_reasons:[],
        blocked_joints:{left_wrist_pitch_joint:{q_span_rad:.0012,
          raw_dq_peak_abs_rad_s:.08,raw_speed_limit_rad_s:.075,
          reasons:['encoder_position_span_exceeds_budget','raw_speed_peak_exceeds_declared_limit']}}};
      render();
      assert.equal($('precisionBegin').disabled,true);
      assert.match($('precisionStatus').textContent,/角度跨度0.00120>0.00100/);
      assert.match($('precisionStatus').textContent,/速度峰值0.0800>0.075/);
    """)
