#!/usr/bin/python3
"""Publish saved planning-scene/trajectory DISPLAY messages only, in isolated domain."""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from graspnet_offline.path_checks import review_display_files
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from moveit_msgs.msg import PlanningScene, DisplayTrajectory
from rosidl_runtime_py.set_message import set_message_fields
assert os.environ.get('ROS_DOMAIN_ID')=='91' and os.environ.get('ROS_LOCALHOST_ONLY')=='1'
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--run',type=Path,required=True)
p.add_argument('--candidate-id',type=int,default=0)
p.add_argument('--cycles',type=int,default=1,help='0 loops until Ctrl+C')
a=p.parse_args()
r=json.loads((a.run/'report.json').read_text())
if r.get('execution_allowed') is not False or a.cycles<0: raise ValueError('invalid display bundle')
display_files=review_display_files(r,a.candidate_id)
def load(path):
 def fix(value):
  if isinstance(value,dict):
   return {k: (v.encode('latin1') if k=='operation' and isinstance(v,str) else fix(v)) for k,v in value.items()}
  if isinstance(value,list): return [fix(v) for v in value]
  return value
 return fix(json.loads(path.read_text()))
scene=PlanningScene(); set_message_fields(scene,load(a.run/'scene.json'))
displays=[]
for filename in display_files:
 d=DisplayTrajectory(); set_message_fields(d,load(a.run/filename)); displays.append(d)
rclpy.init(); n=Node('offline_grasp_review')
q=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
s=n.create_publisher(PlanningScene,'/offline_graspnet/review_scene',q)
t=n.create_publisher(DisplayTrajectory,'/offline_graspnet/review_trajectory',q)
try:
 cycle=0
 while a.cycles==0 or cycle<a.cycles:
  for i,d in enumerate(displays):
   view=copy.deepcopy(scene); view.is_diff=False; view.robot_state=d.trajectory_start
   ids={o.object.id for o in d.trajectory_start.attached_collision_objects}
   view.world.collision_objects=[o for o in view.world.collision_objects if o.id not in ids]
   s.publish(view); t.publish(d)
   points=d.trajectory[0].joint_trajectory.points
   duration=points[-1].time_from_start.sec+points[-1].time_from_start.nanosec*1e-9
   deadline=time.monotonic()+max(3.,duration+1.)
   while time.monotonic()<deadline: rclpy.spin_once(n,timeout_sec=.2)
  cycle+=1
except KeyboardInterrupt:
 pass
finally:
 n.destroy_node(); rclpy.shutdown()
