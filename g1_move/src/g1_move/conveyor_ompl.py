"""ctypes-only OMPL RRTConnect adapter; caller owns the CAD validity callback.

Build explicitly with ``python tools/build_conveyor_ompl.py``. Importing or
calling this module never installs dependencies, compiles, or contacts devices.
"""
import ctypes
import math
from pathlib import Path

LIBRARY_PATH = Path(__file__).resolve().parents[2]/'.tools/ompl/libconveyor_ompl.so'
_POINTER = ctypes.POINTER(ctypes.c_double)
_CALLBACK = ctypes.CFUNCTYPE(ctypes.c_int, _POINTER, ctypes.c_size_t, ctypes.c_void_p)


class _Result(ctypes.Structure):
    _fields_ = [('status', ctypes.c_int), ('state_count', ctypes.c_size_t),
                ('path', _POINTER), ('elapsed_s', ctypes.c_double),
                ('validity_checks', ctypes.c_size_t), ('timed_out', ctypes.c_int),
                ('message', ctypes.c_char*512)]


def _load_library():
    library = ctypes.CDLL(str(LIBRARY_PATH))
    library.conveyor_ompl_abi_version.argtypes = []
    library.conveyor_ompl_abi_version.restype = ctypes.c_int
    if library.conveyor_ompl_abi_version() != 1:
        raise OSError('Unsupported conveyor OMPL bridge ABI; rebuild explicitly')
    library.conveyor_ompl_connect.argtypes = [ctypes.c_size_t, _POINTER, _POINTER, _POINTER,
        _POINTER, _CALLBACK, ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.POINTER(_Result)]
    library.conveyor_ompl_connect.restype = ctypes.c_int
    library.conveyor_ompl_free.argtypes = [_POINTER]
    library.conveyor_ompl_free.restype = None
    return library


def connect(start, goal, lower, upper, is_valid, timeout_s=3., max_joint_step=.02):
    """Return an exact, densely sampled path or an explicit empty-path failure.

    ``is_valid(list[float])`` must check the existing scene. Python callback
    exceptions, including cancellation, are re-raised after native cleanup.
    The deadline covers planning and validation; a blocking callback itself
    cannot be preempted, but an overrun never returns a path as successful.
    This is discrete collision checking, with maximum per-joint sample spacing
    ``max_joint_step``; it does not claim continuous swept-volume validation.
    """
    states = [tuple(float(value) for value in values) for values in (start, goal, lower, upper)]
    dimension = len(states[0])
    if not 1 <= dimension <= 64 or any(len(values) != dimension for values in states):
        raise ValueError('State and bound arrays must have the same 1..64 dimensions')
    if any(not math.isfinite(value) for values in states for value in values):
        raise ValueError('States and bounds must be finite')
    for a, b, lo, hi in zip(*states):
        if lo >= hi or not math.isfinite(hi-lo) or not lo <= a <= hi or not lo <= b <= hi:
            raise ValueError('Invalid bounds or start/goal outside joint bounds')
    if not callable(is_valid):
        raise TypeError('is_valid must be callable')
    if (not math.isfinite(timeout_s) or not 0 < timeout_s <= 3600 or
            not math.isfinite(max_joint_step) or not 0 < max_joint_step <= .02):
        raise ValueError('Expected 0 < timeout_s <= 3600 and 0 < max_joint_step <= 0.02')
    try:
        library = _load_library()
    except (OSError, AttributeError) as exc:
        return dict(status='error', path=[], elapsed_s=0., validity_checks=0, timed_out=False,
                    planner='OMPL RRTConnect', message=f'{exc}; run tools/build_conveyor_ompl.py explicitly')
    arrays = [(ctypes.c_double*dimension)(*values) for values in states]
    failures = []

    @_CALLBACK
    def validity(pointer, length, _user):
        try:
            answer = is_valid([pointer[i] for i in range(length)])
            return 1 if bool(answer) else 0
        except BaseException as exc:
            failures.append((exc, exc.__traceback__))
            return -1

    result = _Result()
    try:
        code = library.conveyor_ompl_connect(dimension, *arrays, validity, None,
                                            timeout_s, max_joint_step, ctypes.byref(result))
        if failures:
            error, traceback = failures[0]
            raise error.with_traceback(traceback)
        if code != result.status or code not in (0, 1, 2):
            raise RuntimeError('Invalid OMPL bridge status')
        path = [[result.path[row*dimension+column] for column in range(dimension)]
                for row in range(result.state_count)] if code == 0 else []
        return dict(status=('exact', 'no_solution', 'error')[code], path=path,
                    elapsed_s=result.elapsed_s, validity_checks=result.validity_checks,
                    timed_out=bool(result.timed_out), planner='OMPL RRTConnect',
                    message=result.message.decode('utf-8', errors='replace'))
    finally:
        library.conveyor_ompl_free(result.path)
