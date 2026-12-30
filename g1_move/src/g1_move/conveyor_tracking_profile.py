"""Second-step velocity profiles, separate from teleop and taught preparation.

The matching board profile is explicit in start_stream. Opt-in faster grasp
profiles also have matching board acceleration; old profiles retain their limits.
"""
import math


DEFAULT_TRACKING_PROFILE = 'simulation_aligned'

_PROFILES = {
    'simulation_aligned': dict(arm_speed_rad_s=.75, waist_speed_rad_s=.75,
                               stream_arm_speed_rad_s=.75, stream_waist_speed_rad_s=.75),
    'legacy': dict(arm_speed_rad_s=.15, waist_speed_rad_s=.075,
                   stream_arm_speed_rad_s=.35, stream_waist_speed_rad_s=.075),
    'grasp_2x': dict(arm_speed_rad_s=1.5, waist_speed_rad_s=1.5,
                     stream_arm_speed_rad_s=1.5, stream_waist_speed_rad_s=1.5),
    'grasp_3x': dict(arm_speed_rad_s=2.25, waist_speed_rad_s=2.25,
                     stream_arm_speed_rad_s=2.25, stream_waist_speed_rad_s=2.25),
    'grasp_3_5x': dict(arm_speed_rad_s=2.625, waist_speed_rad_s=2.625,
                       stream_arm_speed_rad_s=2.625, stream_waist_speed_rad_s=2.625),
    'grasp_4x': dict(arm_speed_rad_s=3., waist_speed_rad_s=3.,
                     stream_arm_speed_rad_s=3., stream_waist_speed_rad_s=3.),
}


def tracking_profile(name=DEFAULT_TRACKING_PROFILE):
    if not isinstance(name, str) or name not in _PROFILES:
        raise ValueError('Unknown conveyor tracking speed profile: '+str(name))
    return dict(name=name, **_PROFILES[name])


def tracking_motion_scale(name=DEFAULT_TRACKING_PROFILE):
    tracking_profile(name)
    return {'grasp_2x': 2., 'grasp_3x': 3., 'grasp_3_5x': 3.5, 'grasp_4x': 4.}.get(name, 1.)


def predictive_execution_config(config):
    """Opt into faster predictive grasping without changing jog/preaction users.

    Only the predictive executor applies this conversion. The saved base
    profile remains usable unchanged by height teaching and legacy replay.
    """
    result = dict(config)
    scale = result.get('conveyor_grasp_speed_scale', 1.)
    if type(scale) not in (int, float) or scale not in (1., 2., 3., 3.5, 4.):
        raise ValueError('Predictive grasp speed scale must be 1, 2, 3, 3.5 or 4')
    name = result.get('conveyor_tracking_speed_profile', DEFAULT_TRACKING_PROFILE)
    if name in ('grasp_2x', 'grasp_3x', 'grasp_3_5x', 'grasp_4x') or scale == 1.:
        return result
    if name != 'simulation_aligned':
        raise ValueError('Faster grasp profiles extend simulation_aligned')
    previous = resolve_tracking_limits(result)
    result['conveyor_tracking_speed_profile'] = {
        2.: 'grasp_2x', 3.: 'grasp_3x', 3.5: 'grasp_3_5x', 4.: 'grasp_4x'}[scale]
    for key in ('arm_speed_rad_s', 'waist_speed_rad_s'):
        result[key] = previous[key]*scale
    return result


def resolve_tracking_limits(config):
    """Resolve only the second-step profile and its optional lower limits.

    General teleop/preparation limits intentionally do not participate: these
    consumers have separate timing and must not silently clamp this profile.
    """
    profile = tracking_profile(config.get('conveyor_tracking_speed_profile',
                                          DEFAULT_TRACKING_PROFILE))
    result = dict(speed_profile=profile['name'],
                  stream_arm_speed_rad_s=profile['stream_arm_speed_rad_s'],
                  stream_waist_speed_rad_s=profile['stream_waist_speed_rad_s'])
    for group in ('arm', 'waist'):
        key = group+'_speed_rad_s'
        value = float(config.get(key, profile[key]))
        if not math.isfinite(value) or not 0 < value <= profile[key]:
            raise ValueError('Dynamic '+group+' speed exceeds the selected conveyor tracking profile')
        result[key] = value
    return result
