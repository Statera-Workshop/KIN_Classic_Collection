"""Composite rigid body algorithm: joint-space mass matrix."""
import numpy as np

from bench import Arm, random_joints
from classic_kit import outcome
from rnea import rnea

INFO = dict(
    type="computational_primitive", family="rigid-body dynamics",
    name="Mass matrix (CRBA)", paper="Featherstone, Rigid Body Dynamics Algorithms, 2008", function="control.actuator_control",
    nodes=["E13", "E14"], inputs="joint position, link inertias", outputs="n x n mass matrix", origin="new",
    limits="serial chain of revolute joints")


def crba(arm, q):
    X, I, M = arm.transforms(q), [i.copy() for i in arm.I], np.zeros((arm.n, arm.n))
    for i in range(arm.n - 1, 0, -1):
        I[i - 1] += X[i].T @ I[i] @ X[i]
    for i in range(arm.n):
        f = I[i] @ arm.S
        M[i, i] = arm.S @ f
        for j in range(i, 0, -1):
            f = X[j].T @ f
            M[i, j - 1] = M[j - 1, i] = arm.S @ f
    return M


def check(seed, n=100):
    rng, arm, e, ref, low = np.random.default_rng(seed), Arm(), [], [], np.inf
    z = np.zeros(6)
    for _ in range(n):
        q = random_joints(rng)
        M = crba(arm, q)
        true = np.stack([rnea(arm, q, z, u, gravity=0) for u in np.eye(6)], 1)
        e.append(np.abs(M - true).max()), ref.append(np.abs(np.diag(np.diag(true)) - true).max())
        low = min(low, np.linalg.eigvalsh(M)[0])
    return outcome("largest entry error (kg m^2)", max(e), np.mean(ref), ok=max(e) < 1e-10 and low > 0,
                   notes=f"{n} random poses against unit accelerations in RNEA, always positive definite; reference: diagonal matrix")
