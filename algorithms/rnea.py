"""Recursive Newton-Euler algorithm: joint torques for a given motion."""
import numpy as np

from bench import COM, INERTIA, MASS, Arm, cross_motion, elementary_chain, random_joints
from classic_kit import G, outcome

INFO = dict(
    type="computational_primitive", family="rigid-body dynamics",
    name="Inverse dynamics (RNEA)", paper="Luh, Walker & Paul, On-line computational scheme for mechanical manipulators, 1980",
    function="control.actuator_control", nodes=["E13", "E14"], inputs="joint position, velocity, acceleration, link inertias, tool force",
    outputs="joint torques", origin="new", limits="serial chain of revolute joints, no friction and no motor inertia")


def rnea(arm, q, qd, qdd, gravity=G, tip_force=None):
    """tip_force: spatial force of the last link on the environment, in the last link frame."""
    X, v, a, f = arm.transforms(q), np.zeros(6), np.r_[0, 0, 0, 0, 0, gravity], []
    for i in range(arm.n):
        vj = arm.S * qd[i]
        v = X[i] @ v + vj
        a = X[i] @ a + arm.S * qdd[i] + cross_motion(v) @ vj
        f.append(arm.I[i] @ a - cross_motion(v).T @ (arm.I[i] @ v))
    if tip_force is not None:
        f[-1] = f[-1] + tip_force
    tau = np.zeros(arm.n)
    for i in range(arm.n - 1, -1, -1):
        tau[i] = arm.S @ f[i]
        if i:
            f[i - 1] = f[i - 1] + X[i].T @ f[i]
    return tau


def energies(q, qd, h=1e-6):
    """Kinetic and potential energy from link poses only (finite differences): independent of the recursion."""
    A, B, C = elementary_chain(q - h * qd), elementary_chain(q + h * qd), elementary_chain(q)
    T = V = 0.0
    for i in range(len(q)):
        pa, pb, pc = (F[i + 1][:3, :3] @ COM[i] + F[i + 1][:3, 3] for F in (A, B, C))
        W = (B[i + 1][:3, :3] - A[i + 1][:3, :3]) / (2 * h) @ C[i + 1][:3, :3].T
        w = C[i + 1][:3, :3].T @ np.array([W[2, 1], W[0, 2], W[1, 0]])
        T += MASS[i] * ((pb - pa) / (2 * h)) @ ((pb - pa) / (2 * h)) / 2 + w @ INERTIA[i] @ w / 2
        V += MASS[i] * G * pc[2]
    return T, V


def check(seed, n=50, h=1e-5):
    """Power balance: torque x joint velocity equals the change of the total energy."""
    rng, arm, e, ref = np.random.default_rng(seed), Arm(), [], []
    for _ in range(n):
        q, qd, qdd = random_joints(rng), rng.normal(0, 1, 6), rng.normal(0, 3, 6)
        E = [sum(energies(q + s * qd * h + qdd * h * h / 2, qd + s * qdd * h)) for s in (1, -1)]
        power = (E[0] - E[1]) / (2 * h)
        e.append(abs(rnea(arm, q, qd, qdd) @ qd - power))
        ref.append(abs(rnea(arm, q, 0 * qd, 0 * qdd) @ qd - power))
    return outcome("mean power error (W)", np.mean(e), np.mean(ref), ok=max(e) < 1e-2,
                   notes=f"{n} random states, power balance against link energies; reference: gravity torques only")
