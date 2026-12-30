"""Compare this collection with Pinocchio on random robot states.   pip install -r requirements-check.txt"""
import sys

import numpy as np

import lib_kit
from bench import COM, DH, INERTIA, MASS, Arm, random_joints
from aba import aba
from crba import crba
from fk_denavit_hartenberg import forward_kinematics
from fk_product_of_exponentials import forward_kinematics as fk_poe, model_from_dh
from geometric_jacobian import jacobian
from ik_analytic_6r import inverse_kinematics
from ik_damped_least_squares import ik_dls
from rnea import rnea


def model():
    import pinocchio as pin
    m, parent, place = pin.Model(), 0, pin.SE3.Identity()
    for (a, al, d), k, c, I in zip(DH, MASS, COM, INERTIA):
        parent = m.addJoint(parent, pin.JointModelRZ(), place, f"j{parent}")
        T = pin.SE3(pin.utils.rotate("x", al), np.array([a, 0, d]))               # link frame of the DH table
        m.appendBodyToJoint(parent, pin.Inertia(k, c, I), T)
        place = T
    m.addFrame(pin.Frame("flange", parent, place, pin.FrameType.OP_FRAME))
    return pin, m, m.createData()


def compare(ours, theirs, tol, n=200):
    def f():
        pin, m, d = model()
        rng, worst = np.random.default_rng(777), 0.0
        for _ in range(n):
            q, v, a = random_joints(rng), rng.normal(0, 1, 6), rng.normal(0, 3, 6)
            worst = max(worst, np.abs(np.asarray(ours(q, v, a)) - theirs(pin, m, d, q, v, a)).max())
        return worst, tol
    return f


def flange(pin, m, d, q, *_):
    pin.framesForwardKinematics(m, d, q)
    return d.oMf[m.getFrameId("flange")].homogeneous


def frame_jacobian(pin, m, d, q, *_):
    return pin.computeFrameJacobian(m, d, q, m.getFrameId("flange"), pin.LOCAL_WORLD_ALIGNED)


def mass(pin, m, d, q, *_):
    M = np.triu(pin.crba(m, d, q))
    return M + np.triu(M, 1).T


def inverse(solve):
    """Joints from our solver, pose of these joints from Pinocchio."""
    def f():
        pin, m, d = model()
        rng, worst = np.random.default_rng(777), 0.0
        for _ in range(100):
            T = flange(pin, m, d, random_joints(rng)).copy()
            for q in solve(T, rng):
                worst = max(worst, np.abs(flange(pin, m, d, q) - T).max())
        return worst, 1e-5
    return f


def dls(T, rng):
    q, ok = ik_dls(T, random_joints(rng))
    return [q] if ok else []


arm, poe = Arm(), model_from_dh(DH)
sys.exit(lib_kit.run([
    ("fk_denavit_hartenberg", "pin", "flange pose", compare(lambda q, v, a: forward_kinematics(q)[-1], flange, 1e-10)),
    ("fk_product_of_exponentials", "pin", "flange pose", compare(lambda q, v, a: fk_poe(q, *poe), flange, 1e-10)),
    ("geometric_jacobian", "pin", "6 x 6 Jacobian", compare(lambda q, v, a: jacobian(q), frame_jacobian, 1e-10)),
    ("ik_analytic_6r", "pin", "pose of all solutions", inverse(lambda T, rng: inverse_kinematics(T))),
    ("ik_damped_least_squares", "pin", "pose of the solution", inverse(dls)),
    ("rnea", "pin", "joint torque (N m)", compare(lambda q, v, a: rnea(arm, q, v, a), lambda pin, m, d, q, v, a: pin.rnea(m, d, q, v, a), 1e-9)),
    ("crba", "pin", "mass matrix (kg m^2)", compare(lambda q, v, a: crba(arm, q), mass, 1e-10)),
    ("aba", "pin", "joint acceleration (rad/s^2)", compare(lambda q, v, a: aba(arm, q, v, a), lambda pin, m, d, q, v, a: pin.aba(m, d, q, v, a), 1e-7)),
]))
