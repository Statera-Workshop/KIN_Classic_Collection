"""Forward kinematics from Denavit-Hartenberg parameters."""
import numpy as np

from bench import DH, elementary_chain, random_joints
from classic_kit import outcome

INFO = dict(
    type="mathematical_model", family="forward kinematics",
    name="Forward kinematics (DH)", paper="Denavit & Hartenberg, A kinematic notation for lower-pair mechanisms, ASME JAM 1955",
    function="state_spatial.state_estimation", nodes=["E05", "E11", "E13"], inputs="joint angles, DH table (a, alpha, d)",
    outputs="4 x 4 pose of every link frame", origin="new", limits="standard DH convention: do not mix it with modified (Craig) tables")


def dh_matrix(a, al, d, th):
    c, s, ca, sa = np.cos(th), np.sin(th), np.cos(al), np.sin(al)
    return np.array([[c, -s * ca, s * sa, a * c], [s, c * ca, -c * sa, a * s], [0, sa, ca, d], [0, 0, 0, 1.0]])


def forward_kinematics(q, dh=DH):
    """Frames 0..n in the base frame; the last one is the flange."""
    T = [np.eye(4)]
    for (a, al, d), th in zip(dh, q):
        T.append(T[-1] @ dh_matrix(a, al, d, th))
    return T


def check(seed, n=500):
    rng, e, ref = np.random.default_rng(seed), [], []
    worn = DH + rng.normal(0, 1, DH.shape) * [1e-3, 0, 1e-3]  # 1 mm link errors
    for _ in range(n):
        q = random_joints(rng)
        true = elementary_chain(q)[-1]
        e.append(np.abs(forward_kinematics(q)[-1] - true).max())
        ref.append(np.linalg.norm(forward_kinematics(q, worn)[-1][:3, 3] - true[:3, 3]))
    return outcome("largest difference to an independent calculation", max(e), np.mean(ref), ok=max(e) < 1e-12,
                   notes=f"{n} random joint sets; reference: position error (m) of the same arm with 1 mm link errors")
