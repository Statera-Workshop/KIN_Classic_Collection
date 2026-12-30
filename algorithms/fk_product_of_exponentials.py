"""Forward kinematics as a product of exponentials of joint screws."""
import numpy as np

from bench import DH, N, elementary_chain, random_joints
from classic_kit import outcome, so3_exp, so3_left_jacobian

INFO = dict(
    type="mathematical_model", family="forward kinematics",
    name="Forward kinematics (PoE)", paper="Brockett, Robotic manipulators and the product of exponentials formula, 1984",
    function="state_spatial.state_estimation", nodes=["E05", "E11", "E13"], inputs="joint angles, joint screws, home pose",
    outputs="4 x 4 flange pose", origin="new", limits="screws in the base frame at the zero pose; revolute joints in this check")


def se3_exp(xi):
    """xi = (angular, linear)."""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = so3_exp(xi[:3]), so3_left_jacobian(xi[:3]) @ xi[3:]
    return T


def revolute_screw(axis, point):
    return np.r_[axis, -np.cross(axis, point)]


def forward_kinematics(q, screws, home):
    T = np.eye(4)
    for s, th in zip(screws, q):
        T = T @ se3_exp(s * th)
    return T @ home


def model_from_dh(dh):
    F = elementary_chain(np.zeros(len(dh)), dh)
    return [revolute_screw(F[i][:3, 2], F[i][:3, 3]) for i in range(len(dh))], F[-1]


def check(seed, n=500):
    rng, e, ref = np.random.default_rng(seed), [], []
    model, worn = model_from_dh(DH), model_from_dh(DH + rng.normal(0, 1, DH.shape) * [1e-3, 0, 1e-3])
    for _ in range(n):
        q = random_joints(rng)
        true = elementary_chain(q)[N]
        e.append(np.abs(forward_kinematics(q, *model) - true).max())
        ref.append(np.linalg.norm(forward_kinematics(q, *worn)[:3, 3] - true[:3, 3]))
    return outcome("largest difference to an independent calculation", max(e), np.mean(ref), ok=max(e) < 1e-12,
                   notes=f"{n} random joint sets; reference: position error (m) of the same arm with 1 mm link errors")
