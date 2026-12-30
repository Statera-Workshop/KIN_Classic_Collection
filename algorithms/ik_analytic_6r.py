"""Closed-form inverse kinematics of a six-axis arm with three parallel axes (UR type)."""
import numpy as np

from bench import DH, random_joints
from classic_kit import outcome, wrap
from fk_denavit_hartenberg import dh_matrix, forward_kinematics

INFO = dict(
    type="algorithm", family="inverse kinematics",
    name="Analytic IK (6R, parallel axes)", paper="Hawkins, Analytic inverse kinematics for the Universal Robots UR-5/UR-10 arms, 2013",
    function="planning.path_motion_planning", nodes=["E11", "E13"], inputs="flange pose", outputs="up to eight joint solutions",
    origin="new", limits="only for this joint layout; joint limits and collisions must be checked afterwards")


def inverse_kinematics(T, dh=DH):
    """All solutions as an array (k x 6), empty when the pose cannot be reached."""
    d1, a2, a3, d4, d5, d6 = dh[0, 2], dh[1, 0], dh[2, 0], dh[3, 2], dh[4, 2], dh[5, 2]
    p, out = T[:3, 3] - d6 * T[:3, 2], []
    r = np.hypot(p[0], p[1])
    if r < abs(d4):
        return np.zeros((0, 6))
    for s1 in (1, -1):
        q1 = np.arctan2(p[1], p[0]) + s1 * np.arccos(d4 / r) + np.pi / 2
        c5 = (T[0, 3] * np.sin(q1) - T[1, 3] * np.cos(q1) - d4) / d6
        if abs(c5) > 1 + 1e-9:
            continue
        for s5 in (1, -1):
            q5 = s5 * np.arccos(np.clip(c5, -1, 1))
            if abs(np.sin(q5)) < 1e-9:                        # wrist singular: joint 6 is free
                q6 = 0.0
            else:
                x, y = T[:3, 0], T[:3, 1]
                n = np.array([np.sin(q1), -np.cos(q1), 0])
                q6 = np.arctan2(-(y @ n) / np.sin(q5), (x @ n) / np.sin(q5))
            T01, T45, T56 = dh_matrix(*dh[0], q1), dh_matrix(*dh[4], q5), dh_matrix(*dh[5], q6)
            T14 = np.linalg.inv(T01) @ T @ np.linalg.inv(T45 @ T56)
            w = T14[:3, 3]                                    # wrist centre: joints 2 and 3 are a planar two-link arm
            c3 = (w[0] ** 2 + w[1] ** 2 - a2 ** 2 - a3 ** 2) / (2 * a2 * a3)
            if abs(c3) > 1 + 1e-9:
                continue
            for s3 in (1, -1):
                q3 = s3 * np.arccos(np.clip(c3, -1, 1))
                q2 = np.arctan2(w[1], w[0]) - np.arctan2(a3 * np.sin(q3), a2 + a3 * np.cos(q3))
                T34 = np.linalg.inv(dh_matrix(*dh[1], q2) @ dh_matrix(*dh[2], q3)) @ T14
                out.append([q1, q2, q3, np.arctan2(T34[1, 0], T34[0, 0]), q5, q6])
    return wrap(np.array(out).reshape(-1, 6))


def check(seed, n=500):
    from ik_damped_least_squares import ik_dls
    rng, solved, ref, worst, count = np.random.default_rng(seed), 0, 0, 0.0, []
    for i in range(n):
        q = random_joints(rng)
        T = forward_kinematics(q)[-1]
        S = inverse_kinematics(T)
        count.append(len(S))
        worst = max([worst] + [np.abs(forward_kinematics(s)[-1] - T).max() for s in S])
        solved += len(S) > 0 and np.abs(wrap(S - q)).max(1).min() < 1e-4
        if i < 100:
            ref += ik_dls(T, np.zeros(6))[1]
    return outcome("poses with the original joints among the solutions", solved / n, ref / 100, "higher", ok=worst < 1e-6,
                   notes=f"{n} random poses, {np.mean(count):.1f} solutions on average, largest pose error {worst:.0e}; reference: "
                         "success rate of numerical IK from one start")
