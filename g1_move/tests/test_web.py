"""UI checks use a deterministic service; they never contact robot hardware."""
import copy
import http.client
import json
import threading
import unittest
from g1_move.web import WebController, create_server

GOAL = {"frame": "torso_link", "position": [0.3, 0.2, 0.1], "quaternion_xyzw": [0, 0, 0, 1]}

class FakeService:
    def __init__(self):
        self.world = {"schema_version": 1, "revision": 0, "frame": "torso_link", "onsite_verified": False, "boxes": []}
        self.calls = []
        self.saved = {}
        self.model = {"model_id": "test-model", "model_signature": "current"}
    def doctor(self): return {"ok": True}
    def state(self, offline=False):
        return {"provenance": "offline" if offline else "live", "joint_positions": {}, "source": "test"}
    def scene(self): return copy.deepcopy(self.world)
    def update_scene(self, scene):
        self.world = copy.deepcopy(scene)
        self.world["revision"] += 1
        self.world["onsite_verified"] = False
        return self.scene()
    def plan(self, goal, state=None, scene=None):
        self.calls.append(("plan", copy.deepcopy(goal), state, scene))
        artifact = {"plan_id": "test-plan", "goal": goal, "scene": scene, **self.model,
                    "source_state": copy.deepcopy(state), "fixed_joints": {},
                    "provenance": state["provenance"], "trajectory": {"joint_names": [], "points": []},
                    "checks": {"passed": True}}
        self.saved[artifact["plan_id"]] = copy.deepcopy(artifact)
        return artifact
    def load_plan(self, plan_id):
        self.calls.append(("load_plan", plan_id))
        if plan_id not in self.saved: raise ValueError("未知计划")
        return copy.deepcopy(self.saved[plan_id])
    def execute(self, plan_id, reviewed=False):
        self.calls.append(("execute", plan_id, reviewed))
        return {"goal_id": "test-goal", "status": "completed"}
    def cancel(self, goal_id):
        self.calls.append(("cancel", goal_id))
        return {"goal_id": goal_id, "status": "cancel_requested"}

class ControllerTests(unittest.TestCase):
    def setUp(self): self.service = FakeService(); self.ui = WebController(self.service)
    def test_bootstrap_includes_owned_execution_for_refresh_restore(self):
        self.service.active_execution = lambda: {"gateway_owned_goal_id": "owned", "outstanding": True, "state": "unknown"}
        self.assertEqual(self.ui.bootstrap()["execution"]["gateway_owned_goal_id"], "owned")
    def test_execution_query_failure_is_unknown_instead_of_empty(self):
        self.service.active_execution = lambda: (_ for _ in ()).throw(OSError("gateway unavailable"))
        self.assertFalse(self.ui.execution()["activity_known"])
        self.assertEqual(self.ui.bootstrap()["execution"]["state"], "unknown")
    def test_target_edit_invalidates_reviewed_plan(self):
        self.ui.make_plan(GOAL, offline=False)
        changed = copy.deepcopy(GOAL); changed["position"][0] += .01
        self.ui.set_target(changed)
        with self.assertRaisesRegex(ValueError, "失效|重新规划"):
            self.ui.execute("test-plan", reviewed=True)
        self.assertFalse(any(c[0] == "execute" for c in self.service.calls))
    def test_scene_edit_invalidates_plan(self):
        self.ui.make_plan(GOAL, offline=False)
        self.ui.update_scene(self.service.scene())
        with self.assertRaises(ValueError): self.ui.execute("test-plan", reviewed=True)
    def test_external_scene_edit_invalidates_plan(self):
        self.ui.make_plan(GOAL, offline=False)
        self.service.update_scene(self.service.scene())
        with self.assertRaises(ValueError): self.ui.execute("test-plan", reviewed=True)
    def test_execution_requires_review_and_live_plan(self):
        self.ui.make_plan(GOAL, offline=True)
        with self.assertRaises(ValueError): self.ui.execute("test-plan", reviewed=True)
        self.ui.make_plan(GOAL, offline=False)
        with self.assertRaises(ValueError): self.ui.execute("test-plan", reviewed=False)
        self.assertEqual(self.ui.execute("test-plan", reviewed=True)["status"], "completed")
        self.assertEqual(self.service.calls[-1], ("execute", "test-plan", True))
    def test_replay_rejects_changed_model(self):
        self.ui.make_plan(GOAL, offline=True)
        self.service.model["model_signature"] = "changed"
        with self.assertRaisesRegex(ValueError, "模型"):
            self.ui.geometry(state={}, plan_id="test-plan")
    def test_saved_plan_loads_through_shared_service_and_needs_review(self):
        saved = self.service.plan(GOAL, self.service.state(offline=False), self.service.scene())
        result = self.ui.load_plan("test-plan")
        self.assertEqual(result["artifact"], saved)
        self.assertEqual(self.ui.goal, saved["goal"])
        self.assertTrue(result["plan_valid"])
        self.assertFalse(result["readonly_history"])
        self.assertIn(("load_plan", "test-plan"), self.service.calls)
        with self.assertRaises(ValueError): self.ui.execute("test-plan", reviewed=False)
        self.assertEqual(self.ui.execute("test-plan", reviewed=True)["status"], "completed")
    def test_historical_scene_load_is_read_only_without_overwriting_current(self):
        saved = self.service.plan(GOAL, self.service.state(offline=False), self.service.scene())
        self.service.update_scene(self.service.scene())
        current = self.service.scene()
        result = self.ui.load_plan("test-plan")
        self.assertEqual(result["preview_scene"], saved["scene"])
        self.assertEqual(result["current_scene"], current)
        self.assertEqual(self.service.scene(), current)
        self.assertTrue(result["readonly_history"])
        self.assertFalse(result["plan_valid"])
        with self.assertRaises(ValueError): self.ui.execute("test-plan", reviewed=True)
    def test_saved_plan_with_changed_model_is_rejected(self):
        self.service.plan(GOAL, self.service.state(offline=True), self.service.scene())
        self.service.model["model_signature"] = "changed"
        with self.assertRaisesRegex(ValueError, "模型"): self.ui.load_plan("test-plan")
        self.assertIsNone(self.ui.last_plan)
    def test_target_edit_invalidates_loaded_plan(self):
        self.service.plan(GOAL, self.service.state(offline=False), self.service.scene())
        self.ui.load_plan("test-plan")
        changed = copy.deepcopy(GOAL); changed["position"][0] += .01
        self.ui.set_target(changed)
        with self.assertRaises(ValueError): self.ui.execute("test-plan", reviewed=True)
    def test_cancel_uses_same_service(self):
        self.assertEqual(self.ui.cancel("test-goal")["status"], "cancel_requested")
        self.assertEqual(self.service.calls[-1], ("cancel", "test-goal"))

class BrowserActivityTests(unittest.TestCase):
    def test_activity_restore_network_error_and_execute_failure_preserve_cancel(self):
        import subprocess
        from pathlib import Path
        source = Path(__file__).resolve().parents[1] / "src/g1_move/static/app.js"
        # Execute the actual activity and execute functions with a tiny DOM and
        # controlled request outcomes; no browser or robot connection is opened.
        script = r"""
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const elements=new Map();
const element=id=>{if(!elements.has(id))elements.set(id,{disabled:false,checked:true,textContent:'',classList:{toggle(){} }});return elements.get(id);};
const context={document:{getElementById:element},console,setTimeout,clearTimeout,cancelAnimationFrame(){},window:{},sessionStorage:{getItem(){return null},setItem(){},removeItem(){}}};
vm.createContext(context);
vm.runInContext(fs.readFileSync(process.argv[1],'utf8').split('// A local orthographic 3D renderer.')[0],context);
(async()=>{await vm.runInContext(`(async()=>{
  applyExecutionActivity({gateway_owned_goal_id:'owned',outstanding:true,activity_known:true});
  if(S.activeGoal!=='owned'||$('cancel').disabled)throw Error('refresh did not restore owned cancellation');
  applyExecutionActivity({active_goal_id:'other-client',activity_known:false,state:'unknown'});
  if(S.activeGoal!=='owned'||$('cancel').disabled)throw Error('uncertainty erased owned cancellation');
  api=async()=>{throw Error('network lost')};
  await refreshExecutionActivity();
  if(S.activeGoal!=='owned'||$('cancel').disabled)throw Error('poll failure erased cancellation');
  S.plan={plan_id:'reviewed'};S.valid=true;$('reviewed').checked=true;
  try{await execute();}catch(_){}
  if(S.activeGoal!=='owned'||$('cancel').disabled)throw Error('execution failure erased cancellation');
  applyExecutionActivity({active_goal_id:'other-client',gateway_owned_goal_id:null,outstanding:false,activity_known:true});
  if(S.activeGoal!==null||!$('cancel').disabled)throw Error('foreign goal is cancelable or resolved ownership was retained');
})()`,context);})().catch(error=>{console.error(error);process.exitCode=1});
"""
        result = subprocess.run(["node", "-e", script, str(source)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


class BrowserPlanningTests(unittest.TestCase):
    def run_browser(self, scenario):
        import subprocess
        from pathlib import Path
        source = Path(__file__).resolve().parents[1] / "src/g1_move/static/app.js"
        # Only the DOM and HTTP boundary are simulated. All planning, replay,
        # goal-copy and result-rendering functions below come from the real UI.
        script = r"""
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const elements=new Map();
const element=id=>{if(!elements.has(id))elements.set(id,{value:'',hidden:true,disabled:false,checked:false,textContent:'',children:[],classList:{toggle(){},add(){},remove(){}},replaceChildren(){this.children=[]},append(...nodes){this.children.push(...nodes)}});return elements.get(id);};
const context={document:{getElementById:element,createElement:()=>element(Symbol())},console,assert,structuredClone,setTimeout,clearTimeout,cancelAnimationFrame(){},draw(){},URL,location:{href:'http://127.0.0.1/'},history:{replaceState(){}}};
vm.createContext(context);
const source=fs.readFileSync(process.argv[1],'utf8');
vm.runInContext(source.split('// A local orthographic 3D renderer.')[0],context);
vm.runInContext(source.split('\n').find(line=>line.startsWith("$('useCurrent').onclick")),context);
vm.runInContext(`
const startState={provenance:'offline',joint_positions:{left_shoulder_pitch_joint:-.45},source:'configured start'};
const startTool={position:[.44,.37,.06],quaternion_xyzw:[0,0,0,1]};
const replayTool={position:[.26,.60,.34],quaternion_xyzw:[0,0,0,1]};
const baseArtifact={plan_id:'saved-plan',provenance:'offline',source_state:startState,fixed_joints:{},goal:{frame:'torso_link',...startTool},scene:{boxes:[]},timing:{}};
S.goal={frame:'torso_link',...startTool};S.scene={boxes:[]};S.state=startState;setGoalFields();
`,context);
(async()=>{await vm.runInContext('(async()=>{'+process.argv[2]+'})()',context)})().catch(error=>{console.error(error);process.exitCode=1});
"""
        result = subprocess.run(["node", "-e", script, str(source), scenario], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_failed_plan_exposes_reason_and_distinguishes_runtime_from_no_solution(self):
        self.run_browser(r"""
api=async path=>{assert.equal(path,'/api/geometry');return {tool:startTool}};
const failures=[
  {checks:{passed:false,category:'planner_runtime',error_type:'RuntimeError',reason:'CUDA error: unspecified launch failure'},title:/GPU/},
  {checks:{passed:false,error_type:'RuntimeError',reason:'CUDA error: device unavailable'},title:/GPU/},
  {checks:{passed:false,category:'planner_runtime',error_type:'WorkerError',reason:'Planner worker failed',details:'CUDA device unavailable'},title:/GPU/},
  {checks:{passed:false,category:'planner_runtime',error_type:'TimeoutError',reason:'worker timed out'},title:/运行|服务/},
  {checks:{passed:false,category:'no_solution',reason:'No collision-free solution'},title:/未找到/},
];
for(const item of failures){
  await renderPlan({artifact:{...baseArtifact,checks:item.checks},plan_valid:true});
  assert.equal($('planFailure').hidden,false,'failure must be visible without expanding details');
  assert.ok($('planFailure').textContent.includes(item.checks.reason),'exact failure reason must be visible');
  if(item.checks.category)assert.ok($('planFailure').textContent.includes(item.checks.category));
  if(item.checks.error_type)assert.ok($('planFailure').textContent.includes(item.checks.error_type));
  assert.match($('stage').textContent,item.title);
  assert.ok(!$('stageDetail').textContent.includes('可拖动时间轴'),'failed plan must not invite replay');
}
await renderPlan({artifact:{...baseArtifact,checks:{passed:true}},plan_valid:true});
assert.equal($('planFailure').hidden,true,'success must clear a previous failure');
""")

    def test_loading_historical_failure_preserves_visible_runtime_diagnosis(self):
        self.run_browser(r"""
const artifact={...baseArtifact,checks:{passed:false,category:'planner_runtime',reason:'CUDA device unavailable'}};
api=async(path,body)=>{
  if(path==='/api/load_plan')return {artifact,plan_valid:false,readonly_history:true,goal:artifact.goal,state:startState,geometry:{tool:startTool},current_scene:{boxes:[],revision:2},preview_scene:artifact.scene,offline:true};
  if(path==='/api/geometry')return {tool:startTool};
  throw Error('unexpected request '+path);
};
await loadSavedPlan('saved-plan');
assert.match($('stage').textContent,/GPU/,'historical scene warning must not hide the failed planner status');
assert.ok($('message').textContent.includes('CUDA device unavailable'),'loading a failed record must preserve its failure summary');
assert.equal($('planFailure').hidden,false);
assert.equal($('play').disabled,true);
""")

    def test_use_current_copies_selected_planning_start_instead_of_replay(self):
        self.run_browser(r"""
for(const offline of [true,false]){
  S.offline=offline;S.geometry={tool:replayTool};S.state={...startState,joint_positions:{left_shoulder_pitch_joint:1}};
  const paths=[];
  api=async(path,body)=>{
    paths.push(path);
    if(path.startsWith('/api/state?'))return {state:{...startState,provenance:offline?'offline':'live'},geometry:{tool:startTool}};
    if(path==='/api/target')return {goal:body.goal};
    throw Error('unexpected request '+path);
  };
  await $('useCurrent').onclick();
  assert.equal(paths[0],'/api/state?offline='+(offline?'1':'0'),'selected source must be freshly sampled');
  assert.equal(JSON.stringify(S.goal.position),'[0.44,0.37,0.06]','replay endpoint must not become the current start');
  assert.equal(S.state.joint_positions.left_shoulder_pitch_joint,-.45);
  assert.equal(JSON.stringify(S.geometry.tool.position),'[0.44,0.37,0.06]');
  assert.match($('viewBadge').textContent,/规划起点/);
}
""")

    def test_planning_and_failed_result_restore_actual_source_geometry(self):
        self.run_browser(r"""
S.geometry={tool:replayTool};S.offline=true;
const artifactState={...startState,joint_positions:{left_shoulder_pitch_joint:-.4}};
const artifactTool={position:[.45,.38,.07],quaternion_xyzw:[0,0,0,1]};
const artifact={...baseArtifact,source_state:artifactState,checks:{passed:false,category:'no_solution',reason:'No solution'}};
api=async(path,body)=>{
  if(path==='/api/target')return {goal:body.goal};
  if(path==='/api/state?offline=1')return {state:startState,geometry:{tool:startTool}};
  if(path==='/api/plan'){
    assert.equal(JSON.stringify(S.geometry.tool.position),'[0.44,0.37,0.06]','planning must replace the replay picture with its selected start');
    assert.equal($('play').disabled,true,'old replay must not replace the displayed planning start while busy');
    return {operation_id:'operation'};
  }
  if(path==='/api/operations/operation')return {status:'completed',result:{artifact,plan_valid:true}};
  if(path==='/api/geometry'){
    assert.equal(body.state.joint_positions.left_shoulder_pitch_joint,-.4,'result geometry must use the recorded actual source');
    return {tool:artifactTool};
  }
  throw Error('unexpected request '+path);
};
await plan();
assert.equal(JSON.stringify(S.geometry.tool.position),'[0.45,0.38,0.07]');
assert.equal(S.state.joint_positions.left_shoulder_pitch_joint,-.4);
assert.equal(S.busy,false);
""")

    def test_late_replay_response_cannot_replace_new_planning_start(self):
        self.run_browser(r"""
S.plan={...baseArtifact,trajectory:{joint_names:['left_shoulder_pitch_joint'],points:[{positions:[-.45],time_from_start:0},{positions:[1],time_from_start:1}]}};
let resolveReplay;
api=async(path,body)=>{
  if(path==='/api/geometry')return new Promise(resolve=>{resolveReplay=resolve});
  if(path==='/api/state?offline=1')return {state:startState,geometry:{tool:startTool}};
  if(path==='/api/target')return {goal:body.goal};
  throw Error('unexpected request '+path);
};
const pending=replayAt(1);
await $('useCurrent').onclick();
resolveReplay({tool:replayTool});await pending;
assert.equal(JSON.stringify(S.geometry.tool.position),'[0.44,0.37,0.06]','a stale replay reply must not restore its endpoint');
assert.equal(S.previewGoal,null);
""")

class HttpGuardsTests(unittest.TestCase):
    def setUp(self):
        self.server = create_server(FakeService(), port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True); self.thread.start()
        self.port = self.server.server_port
    def tearDown(self):
        self.server.shutdown(); self.server.server_close(); self.thread.join()
    def request(self, method, path, data=None, headers=None):
        con = http.client.HTTPConnection("127.0.0.1", self.port)
        con.request(method, path, json.dumps(data) if data is not None else None, headers or {})
        result = con.getresponse(); body = result.read(); status = result.status; con.close()
        return status, json.loads(body) if body else None
    def test_mutations_need_json_token_and_matching_origin(self):
        status, boot = self.request("GET", "/api/bootstrap"); self.assertEqual(status, 200)
        token = boot["token"]
        cases = [({}, 403), ({"Content-Type": "application/json"}, 403),
                 ({"Content-Type": "application/json", "X-G1-Token": token, "Origin": "https://evil.invalid"}, 403),
                 ({"Content-Type": "text/plain", "X-G1-Token": token}, 415)]
        for headers, expected in cases:
            status, _ = self.request("POST", "/api/target", {"goal": GOAL}, headers)
            self.assertEqual(status, expected)
        status, _ = self.request("POST", "/api/target", {"goal": GOAL},
            {"Content-Type": "application/json", "X-G1-Token": token, "Origin": f"http://127.0.0.1:{self.port}"})
        self.assertEqual(status, 200)
    def test_dns_rebinding_host_is_rejected(self):
        status, _ = self.request("GET", "/api/bootstrap", headers={"Host": "evil.invalid"})
        self.assertEqual(status, 403)
    def test_server_must_bind_loopback(self):
        with self.assertRaises(ValueError): create_server(FakeService(), host="0.0.0.0", port=0)

if __name__ == "__main__": unittest.main()
