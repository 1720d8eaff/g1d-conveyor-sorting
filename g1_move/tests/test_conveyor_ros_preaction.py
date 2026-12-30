"""Actual ROS message conversion, no node, network or hardware access."""
import copy
import importlib.util
from pathlib import Path
import unittest

try:
    from control_msgs.action import FollowJointTrajectory
    ROS_AVAILABLE = True
except ImportError:
    ROS_AVAILABLE = False


@unittest.skipUnless(ROS_AVAILABLE, 'run in the existing laptop ROS environment')
class TestRealRosPreparationConversion(unittest.TestCase):
    def test_converting_both_phases_keeps_review_and_nominal_seam_immutable(self):
        root=Path(__file__).resolve().parents[1]
        spec=importlib.util.spec_from_file_location('conveyor_ros_runner',root/'tools/run_conveyor_real_first_step.py')
        runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
        names=list(runner.LEFT_JOINTS)+list(runner.WAIST_JOINTS)
        def point(yaw,sec):
            return dict(positions=[.1]*7+[yaw,0.],velocities=[],accelerations=[],effort=[],
                        time_from_start=dict(sec=sec,nanosec=0))
        phases=[dict(joint_names=names,points=[point(0.,0),point(0.,1)]),
                dict(joint_names=names,points=[point(0.,0),point(.2,1)])]
        reviewed=copy.deepcopy(phases)
        for phase in phases:
            goal=FollowJointTrajectory.Goal()
            runner.populate_goal_trajectory(goal,phase)
            self.assertEqual(list(goal.trajectory.points[-1].positions),phase['points'][-1]['positions'])
            self.assertEqual(phases,reviewed)
        sample=dict(name=names,position=phases[0]['points'][-1]['positions'])
        self.assertEqual(runner.verify_phase_transition(phases[0],phases[1],
            dict(backend_state='ARMED',stop_status={}),None,sample),0.)


if __name__=='__main__':unittest.main()
