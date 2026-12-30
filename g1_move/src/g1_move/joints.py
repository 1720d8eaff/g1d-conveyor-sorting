"""Ordered motor groups shared by planning and the single board writer."""
_PARTS = ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw')
LEFT_JOINTS = ['left_' + part + '_joint' for part in _PARTS]
RIGHT_JOINTS = ['right_' + part + '_joint' for part in _PARTS]
WAIST_JOINTS = ['torso_Joint', 'Yaw_Joint']
UPPER_JOINTS = WAIST_JOINTS + LEFT_JOINTS + RIGHT_JOINTS
GROUPS = dict(left_arm=LEFT_JOINTS, right_arm=RIGHT_JOINTS, waist=WAIST_JOINTS, upper_body=UPPER_JOINTS)
MOTOR_INDICES = dict(zip(UPPER_JOINTS, [12, 14] + list(range(15, 29))))
