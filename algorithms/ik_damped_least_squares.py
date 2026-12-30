"""Numerical inverse kinematics with damped least squares (Levenberg-Marquardt)."""
import numpy as np

from bench import random_joints
from classic_kit import outcome, so3_log, wrap
from fk_denavit_hartenberg import forward_kinematics
from geometric_jacobian import jacobian

INFO = dict(
    type="algorithm", family="inverse kinematics",
    name="Damped least-squares IK", paper="Wampler, Manipulator inverse kinematic solutions based on vector formulations and damped least-squares, 1986",
    function="planning.path_motion_planning", nodes=["E11", "E13"], inputs="target pose, first joint guess", outputs="joint angles, success flag",
    origin="new", limits="finds one solution near the start; restart from other joints when it fails; no joint limits")


def pose_error(T, target):
    return np.r_[target[:3, 3] - T[:3, 3], so3_log(target[:3, :3] @ T[:3, :3].T)]


def ik_dls(target, q, iters=100, tol=1e-6, damping=0.1, damped=True):
    q, lam = np.array(q, float), damping
    e = pose_error(forward_kinematics(q)[-1], target)
    for _ in range(iters):
        if np.linalg.norm(e) < tol:
            return wrap(q), True
        J = jacobian(q)
        if not damped:
            q = q + np.linalg.pinv(J) @ e
            e = pose_error(forward_kinematics(q)[-1], target)
            continue
        new = q + J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), e)
        en = pose_error(forward_kinematics(new)[-1], target)
        if np.linalg.norm(en) < np.linalg.norm(e):
            q, e, lam = new, en, max(lam * 0.5, 1e-6)
        else:
            lam = min(lam * 3, 10.0)
    return wrap(q), bool(np.linalg.norm(e) < tol)


def ik_restart(target, q, rng, starts=10):
    for k in range(starts):
        s, ok = ik_dls(target, q if k == 0 else random_joints(rng))
        if ok:
            return s, True
    return s, False


def check(seed, n=100):
    rng, a, b, single = np.random.default_rng(seed), 0, 0, 0
    for _ in range(n):
        T, q0 = forward_kinematics(random_joints(rng))[-1], random_joints(rng)
        s, ok = ik_restart(T, q0, rng)
        a += ok and np.abs(forward_kinematics(s)[-1] - T).max() < 1e-5
        single += ik_dls(T, q0)[1]
        b += ik_dls(T, q0, damped=False)[1]
    return outcome("poses solved", a / n, b / n, "higher",
                   notes=f"{n} random poses and starts, up to 10 starts ({single / n:.2f} with one start); reference: one start of "
                         "undamped Newton steps")
