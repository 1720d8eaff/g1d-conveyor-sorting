"""H1 wire-compatible software-in-the-loop bridge; never opens hardware I/O."""
from collections import deque
import copy
import json
from pathlib import Path

from .rh56h1_device import RH56H1Device
from .rh56h1_protocol import encode_write, encode_read, decode_response
from .rh56h1_physics import Rh56H1Physics
from .rh56h1_grasp_controller import RH56H1GraspController


class RH56H1SimBridge:
    def __init__(self, root):
        self.physics = Rh56H1Physics(root)
        policy = json.loads((Path(root) / 'config/rh56h1_grasp_control.json').read_text())
        self.controller = RH56H1GraspController(self.physics.config, policy)
        self.device = RH56H1Device()
        self.packets = deque(maxlen=24)
        self.commands = deque(maxlen=24)
        self.phase = 'open'
        self.state = None

    def _write(self, address, values):
        request = encode_write(self.device.hand_id, address, values)
        reply = self.device.transact(request)
        decoded = decode_response(reply, expected_id=self.device.hand_id,
                                  expected_command=0x12, expected_address=address)
        if not decoded.acknowledged:
            raise RuntimeError('Hand write was not acknowledged')
        row = dict(address=address, values=list(values), request_hex=request.hex(),
                   response_hex=reply.hex(), transport='in_process_sim')
        self.packets.append(row)
        self.commands.append(copy.deepcopy(row))

    def _read(self, address):
        request = encode_read(self.device.hand_id, address, 12)
        reply = self.device.transact(request)
        decoded = decode_response(reply, expected_id=self.device.hand_id,
                                  expected_command=0x11, expected_address=address)
        self.packets.append(dict(address=address, request_hex=request.hex(), response_hex=reply.hex()))
        if len(decoded.values) != 6:
            raise RuntimeError('Incomplete hand feedback packet')
        return list(decoded.values)

    def reset(self, *, now_s, **scene):
        self.device = RH56H1Device()
        self.packets.clear(); self.commands.clear(); self.phase = 'open'
        self.controller.reset()
        cfg = self.physics.config
        self._write(1040, cfg['default_open_angles'])
        self._write(1052, cfg['default_speeds'])
        self._write(1046, cfg['default_force_g'][:5])
        self.state = self.physics.reset(**scene, angles=cfg['default_open_angles'])
        self._feedback(now_s)
        self.state['grasp_control'] = self.controller.snapshot()

    def _dispatch_plan(self, plan):
        targets = self.device.snapshot()['targets']
        if plan['speeds'] != targets['speed_set']:
            self._write(1052, plan['speeds'])
        # -1 is defined for H1 angle_set only. Speed writes use full valid values.
        if any(value != -1 and value != targets['angle_set'][i] for i, value in enumerate(plan['angles'])):
            self._write(1040, plan['angles'])

    def command(self, close):
        self._dispatch_plan(self.controller.request(close))
        self.phase = self.controller.phase
        if self.state is not None:
            self.state['grasp_control'] = self.controller.snapshot()

    def mark_captured(self):
        if self.state is None or not self.state.get('contact_hold_ready'):
            raise RuntimeError('Cannot mark captured before stable physical opposing contact')
        self.controller.mark_captured()
        self.state['grasp_control'] = self.controller.snapshot()

    def _feedback(self, now_s):
        # Equivalent grams-force from contacts are a sensor model assumption;
        # the H1 FORCE_ACT calibration is explicitly still unidentified.
        force = [None if value is None else int(max(0, min(3000, round(value))))
                 for value in self.state['force_g']]
        self.device.apply_feedback(angles=self.state['angles_actual'], forces=force,
            status=self.state['status_codes'], errors=self.state['error_codes'], sim_time_s=now_s,
            source='MuJoCo estimated joint mapping; contact-derived equivalent gf, not calibrated H1 FORCE_ACT')
        # Exercise the same response validation as a real transport client.
        for address in (1064, 1070, 1082, 1088):
            self._read(address)

    def step(self, dt, *, now_s, **motion):
        targets = self.device.snapshot(now_s=now_s)['targets']
        self.physics.set_command(angles=targets['angle_set'], speeds=targets['speed_set'], forces=targets['force_set'])
        self.state = self.physics.step(dt, **motion)
        self._feedback(now_s)
        plan = self.controller.advance(dt, self.state, self.device.snapshot(now_s=now_s))
        self._dispatch_plan(plan)
        self.phase = self.controller.phase
        self.state['grasp_control'] = self.controller.snapshot()
        return self.state

    def snapshot(self, now_s):
        device = self.device.snapshot(now_s=now_s)
        targets, feedback = device['targets'], device['feedback']
        return dict(model='RH56H1', profile=device['profile'], transport='in_process_sim',
            angle_unit=device['angle_unit'], channel_order=device['channel_order'],
            target_angles=targets['angle_set'], actual_angles=feedback['angle_act'],
            speeds=targets['speed_set'], force_limits_g=targets['force_set'], forces_g=feedback['force_act'],
            status_codes=feedback['status'], error_codes=feedback['error'],
            feedback_fresh=all(device['feedback_fresh'][g] for g in ('angle_act','force_act','status','error')),
            feedback_age_s=device['feedback_age_s']['angle_act'], hardware_connected=False,
            force_feedback_basis='Equivalent gf calculated from simulated contacts; H1 sensor scale not calibrated',
            grasp_control=self.controller.snapshot(),
            packets=list(self.packets), commands=list(self.commands))
