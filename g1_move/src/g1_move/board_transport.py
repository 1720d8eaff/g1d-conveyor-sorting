"""Local HTTP adapter for the board's existing single-owner command writer."""
import copy
import time
from .execution import ExecutionManager, control_summary
from .hardware_control import BoardHTTPClient


class _ExecutionWire:
    def __init__(self, adapter): self.adapter=adapter
    def __getattr__(self, name): return getattr(self.adapter, name)
    def get_control(self): return self.adapter._get_board_control()
    def cancel(self, goal_id): return self.adapter._request('/trajectory/cancel',dict(goal_id=goal_id))


class BoardHTTPTransport:
    def __init__(self, base_url='http://127.0.0.1:8877', token_path=None, model=None,
                 record_dir=None, client=None):
        self.client = client if client is not None else BoardHTTPClient(base_url, token_path)
        self.model, self.record_dir = copy.deepcopy(model), record_dir
        self._manager = None
        self._prepared = None
        self._epoch = None

    def _request(self, path, payload=None):
        started=time.monotonic()
        value=self.client.request(path,payload)
        if path.startswith('/execution/'):
            value['age_sec']=value.get('age_sec',0.)+time.monotonic()-started
            value['age_source']='local_receive'
        return value

    def get_state(self): return self._request('/execution/state')
    def get_backend_policy(self): return self._request('/execution/policy')
    def _get_board_control(self):
        value=self._request('/execution/control')
        self._epoch=value.get('epoch')
        return value

    def get_control(self):
        if self._manager is None and self.model is not None:
            self._manager=ExecutionManager(self.model,_ExecutionWire(self),record_dir=self.record_dir)
        if self._manager is not None:
            return self._manager.control()
        value=self._get_board_control()
        return dict(value, **{k:v for k,v in control_summary(value).items() if k not in value},
                    gateway_owned_goal_id=None, outstanding=False, activity_known=True)

    def prepare_execution(self, artifact, scene, reviewed):
        self._prepared=copy.deepcopy(dict(artifact=artifact,current_scene=scene,reviewed=reviewed))

    def send_trajectory(self, goal_id, trajectory):
        if self._prepared is None: raise ValueError('reviewed artifact required')
        if self._prepared['artifact']['trajectory']['joint_names']!=trajectory['joint_names']:
            raise ValueError('trajectory group changed')
        return self._request('/trajectory/submit',dict(self._prepared,goal_id=goal_id,epoch=self._epoch))

    def wait_status(self,goal_id,timeout):
        self.sleep(timeout)
        return self._request('/trajectory/status',dict(goal_id=goal_id))

    def cancel(self,goal_id):
        if self._manager is not None and self._manager._active_goal == goal_id:
            return self._manager.cancel(goal_id)
        return self._request('/trajectory/cancel',dict(goal_id=goal_id))

    def execute(self,artifact,current_scene,reviewed=False):
        if self.model is None: raise ValueError('trusted execution model required')
        if self._manager is None:
            self._manager=ExecutionManager(self.model,_ExecutionWire(self),record_dir=self.record_dir)
        return self._manager.execute(artifact,current_scene,reviewed=reviewed)

    now=staticmethod(time.monotonic)
    sleep=staticmethod(time.sleep)
