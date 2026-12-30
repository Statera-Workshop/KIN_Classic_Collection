"""Articulated body algorithm: joint accelerations for given torques (forward dynamics)."""
import numpy as np

from bench import Arm, cross_motion, random_joints
from classic_kit import G, outcome
from crba import crba
from rnea import energies, rnea

INFO = dict(
    type="computational_primitive", family="rigid-body dynamics",
    name="Forward dynamics (ABA)", paper="Featherstone, The calculation of robot dynamics using articulated-body inertias, IJRR 1983",
    function="prediction.world_dynamics", nodes=["E13", "E14"], inputs="joint position, velocity, torque, link inertias",
    outputs="joint accelerations (for simulation and prediction)", origin="new", limits="serial chain of revolute joints, no contact")


def aba(arm, q, qd, tau, gravity=G):
    X, S, n = arm.transforms(q), arm.S, arm.n
    v, c, IA, pA = np.zeros(6), [], [i.copy() for i in arm.I], []
    for i in range(n):
        v = X[i] @ v + S * qd[i]
        c.append(cross_motion(v) @ (S * qd[i]))
        pA.append(-cross_motion(v).T @ (arm.I[i] @ v))
    U, d, u = [None] * n, np.zeros(n), np.zeros(n)
    for i in range(n - 1, -1, -1):
        U[i] = IA[i] @ S
        d[i], u[i] = S @ U[i], tau[i] - S @ pA[i]
        if i:
            Ia = IA[i] - np.outer(U[i], U[i]) / d[i]
            pa = pA[i] + Ia @ c[i] + U[i] * u[i] / d[i]
            IA[i - 1] += X[i].T @ Ia @ X[i]
            pA[i - 1] = pA[i - 1] + X[i].T @ pa
    a, qdd = np.r_[0, 0, 0, 0, 0, gravity], np.zeros(n)
    for i in range(n):
        a = X[i] @ a + c[i]
        qdd[i] = (u[i] - U[i] @ a) / d[i]
        a = a + S * qdd[i]
    return qdd


def check(seed, n=100, dt=0.001, steps=1000):
    rng, arm, e, ref = np.random.default_rng(seed), Arm(), [], []
    for _ in range(n):
        q, qd, qdd = random_joints(rng), rng.normal(0, 1, 6), rng.normal(0, 3, 6)
        tau = rnea(arm, q, qd, qdd)
        e.append(np.abs(aba(arm, q, qd, tau) - qdd).max())
        z = np.zeros(6)
        ref.append(np.abs((tau - rnea(arm, q, z, z)) / np.diag(crba(arm, q)) - qdd).max())
    q, qd = random_joints(rng), np.zeros(6)                   # free swing without torque: the energy must stay constant
    E0, f = sum(energies(q, qd)), lambda q, qd: aba(arm, q, qd, np.zeros(6))
    for _ in range(steps):
        k1 = f(q, qd)
        k2 = f(q + dt / 2 * qd, qd + dt / 2 * k1)
        k3 = f(q + dt / 2 * qd + dt * dt / 4 * k1, qd + dt / 2 * k2)
        k4 = f(q + dt * qd + dt * dt / 2 * k2, qd + dt * k3)
        q, qd = q + dt * qd + dt * dt / 6 * (k1 + k2 + k3), qd + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    T, V = energies(q, qd)
    drift = abs(T + V - E0) / max(T, 1e-9)
    return outcome("largest acceleration error (rad/s^2)", max(e), np.mean(ref), ok=max(e) < 1e-6 and drift < 0.01,
                   notes=f"{n} random states against RNEA; energy drift of a 1 s free swing {drift:.0e} of the kinetic energy; "
                         "reference: decoupled joints")
