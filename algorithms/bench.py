"""Six-axis arm used by the checks of this collection (not an algorithm).

Standard Denavit-Hartenberg parameters of a UR5-size arm. The masses and inertias are rounded values for tests: use
the calibrated kinematics and the identified dynamics of your own robot.
"""
import numpy as np

from classic_kit import skew, so3_exp

# a (m), alpha (rad), d (m) of each joint
DH = np.array([[0, np.pi / 2, 0.089159], [-0.425, 0, 0], [-0.39225, 0, 0], [0, np.pi / 2, 0.10915],
               [0, -np.pi / 2, 0.09465], [0, 0, 0.0823]])
MASS = np.array([3.7, 8.4, 2.3, 1.2, 1.2, 0.2])
COM = np.array([[0, -0.026, 0.002], [0.2125, 0, 0.113], [0.15, 0, 0.0265], [0, -0.002, 0.016], [0, 0.002, 0.016],
                [0, 0, -0.001]])                              # in the DH frame of the link
INERTIA = [np.diag(v) for v in ([0.008, 0.008, 0.005], [0.015, 0.13, 0.13], [0.004, 0.03, 0.03], [0.002, 0.001, 0.002],
                                [0.002, 0.001, 0.002], [0.0001, 0.0001, 0.0001])]
N = 6


def elementary_chain(q, dh=DH):
    """Independent forward kinematics from single rotations and shifts. Frames 0..n as 4 x 4 matrices."""
    T, out = np.eye(4), [np.eye(4)]
    for (a, al, d), th in zip(dh, q):
        Z, X = np.eye(4), np.eye(4)
        Z[:3, :3], Z[2, 3] = so3_exp(np.array([0, 0, th])), d
        X[:3, :3], X[0, 3] = so3_exp(np.array([al, 0, 0])), a
        T = T @ Z @ X
        out.append(T)
    return out


def random_joints(rng, lim=np.pi):
    return rng.uniform(-lim, lim, N)


# ---- spatial vectors: motion (angular, linear), force (moment, force)
def adjoint(R, p):
    """Motion transform from the parent to the child frame; R, p: child pose in the parent."""
    X = np.zeros((6, 6))
    X[:3, :3] = X[3:, 3:] = R.T
    X[3:, :3] = -R.T @ skew(p)
    return X


def cross_motion(v):
    M = np.zeros((6, 6))
    M[:3, :3] = M[3:, 3:] = skew(v[:3])
    M[3:, :3] = skew(v[3:])
    return M


def spatial_inertia(m, c, I):
    C = skew(c)
    return np.block([[I + m * C @ C.T, m * C], [m * C.T, m * np.eye(3)]])


class Arm:
    """Link frames for the recursive algorithms: frame i sits at the start of link i and turns about its z axis."""

    def __init__(self, dh=DH, mass=MASS, com=COM, inertia=INERTIA):
        self.n, self.S, self.I, self.tree = len(dh), np.array([0, 0, 1.0, 0, 0, 0]), [], []
        A, p = np.eye(3), np.zeros(3)
        for (a, al, d), m, c, I in zip(dh, mass, com, inertia):
            self.tree.append((A, p))                          # fixed pose of joint i in link i-1
            A, p = so3_exp(np.array([al, 0, 0])), np.array([a, 0, d])
            self.I.append(spatial_inertia(m, A @ c + p, A @ I @ A.T))

    def transforms(self, q):
        return [adjoint(A @ so3_exp(np.array([0, 0, t])), p) for (A, p), t in zip(self.tree, q)]
