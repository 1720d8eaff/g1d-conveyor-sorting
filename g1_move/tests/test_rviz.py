"""Replay identity checks run without importing ROS or touching hardware."""
import copy
import unittest
from g1_move.rviz_preview import preview_initial_joints, sample_positions

MODEL = {'model_id':'test-model','model_signature':'current-model',
         'joint_names':['left'], 'fixed_joint_defaults':{'lift':.1},
         'observed_fixed_joint_names':['right']}
ARTIFACT = {'model_id':'test-model','model_signature':'current-model',
            'source_state':{'joint_positions':{'left':.2,'right':.3}},
            'fixed_joints':{'lift':.15,'right':.4},
            'trajectory':{'joint_names':['left'],'points':[{'time_from_start':0.,'positions':[.2]}, {'time_from_start':1.,'positions':[.3]}]}}

class ReplayTests(unittest.TestCase):
    def test_recorded_fixed_joints_are_preserved(self):
        self.assertEqual(preview_initial_joints(MODEL, ARTIFACT, {}), {'lift':.15,'left':.2,'right':.4})
    def test_changed_or_missing_model_signature_rejected(self):
        for signature in ('different',None):
            artifact=copy.deepcopy(ARTIFACT);artifact['model_signature']=signature
            with self.assertRaisesRegex(ValueError,'模型'):
                preview_initial_joints(MODEL,artifact,{})
    def test_missing_recorded_fixed_joint_rejected(self):
        artifact=copy.deepcopy(ARTIFACT);del artifact['fixed_joints']['right']
        with self.assertRaisesRegex(ValueError,'固定关节'):
            preview_initial_joints(MODEL,artifact,{})
    def test_different_joint_order_rejected(self):
        artifact=copy.deepcopy(ARTIFACT);artifact['trajectory']['joint_names']=['right']
        with self.assertRaisesRegex(ValueError,'关节'):
            preview_initial_joints(MODEL,artifact,{})
    def test_piecewise_replay_uses_recorded_time(self):
        self.assertAlmostEqual(sample_positions(ARTIFACT['trajectory'],.5)['left'],.25)
        self.assertAlmostEqual(sample_positions(ARTIFACT['trajectory'],5.)['left'],.3)

if __name__=='__main__':unittest.main()
