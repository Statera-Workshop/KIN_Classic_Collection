"""Geometric Jacobian: flange velocity from joint velocity, with the manipulability measure."""
import numpy as np

from bench import random_joints
from classic_kit import outcome, so3_log
from fk_denavit_hartenberg import forward_kinematics

INFO = dict(
    type="computational_primitive", family="forward kinematics",
    name="Geometric Jacobian", paper="Whitney, Resolved motion rate control of manipulators and human prostheses, 1969",
    function="state_spatial.state_estimation", nodes=["E11", "E13"], inputs="joint angles", outputs="6 x n matrix (linear, angular)",
    origin="new", limits="revolute joints; velocities in the base frame")


def jacobian(q, dh=None):
    T = forward_kinematics(q) if dh is None else forward_kinematics(q, dh)
    p = T[-1][:3, 3]
    return np.array([np.r_[np.cross(F[:3, 2], p - F[:3, 3]), F[:3, 2]] for F in T[:-1]]).T


def manipulability(J):
    """Yoshikawa measure: zero at a singular pose."""
    return float(np.sqrt(max(np.linalg.det(J @ J.T), 0)))


def check(seed, n=300, h=1e-6):
    rng, e, ref = np.random.default_rng(seed), [], []
    for _ in range(n):
        q, qd = random_joints(rng), rng.normal(0, 1, 6)
        a, b = forward_kinematics(q - h * qd)[-1], forward_kinematics(q + h * qd)[-1]
        true = np.r_[b[:3, 3] - a[:3, 3], so3_log(b[:3, :3] @ a[:3, :3].T)] / (2 * h)
        e.append(np.linalg.norm(jacobian(q) @ qd - true))
        ref.append(np.linalg.norm(jacobian(q + rng.normal(0, np.radians(5), 6)) @ qd - true))
    return outcome("mean twist error (m/s, rad/s)", np.mean(e), np.mean(ref), ok=max(e) < 1e-6,
                   notes=f"{n} random states against finite differences; reference: Jacobian of a pose 5 degrees away")
