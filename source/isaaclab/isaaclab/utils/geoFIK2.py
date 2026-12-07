"""
geoFIK - analytical / geometric inverse kinematics for the 7-DoF Franka Emika
(Panda) arm.  Pure-Python (NumPy) port of the C++ library GeoFIK by
Pablo Lopez-Custodio (geofik.cpp / geofik.h, v1.0).

Notation (same as the C++ source)
---------------------------------
r_PQ_O : position of point P w.r.t. point Q, measured in frame O
ROE    : rotation matrix of frame E w.r.t. frame O (3x3, or flat row-first 9)
S      : shoulder point (origin of frame O raised by d1)
E      : end-effector frame (= Franka hand TCP, i.e. flange + rot_z(-45deg)
         + 0.1034 m along z).  'F' / '8' is the flange frame.

Public API
----------
Kinematics   : franka_fk, J_from_q, J_to_q, franka_swivel
Pure IK      : franka_ik_q7, franka_ik_q4, franka_ik_q6, franka_ik_swivel (closed form / 1-D search)
Fixed joints : franka_ik_fixed_joints, franka_ik_q1, franka_ik_q2, franka_ik_q3 (numerical)
IK+Jacobian  : franka_J_ik_q7, franka_J_ik_q4, franka_J_ik_q6, franka_J_ik_swivel
Helpers      : valid_solutions, closest_solution, quat_wxyz_to_matrix,
               flange_pose_to_E

Return convention
-----------------
The C++ code fills fixed 8-row arrays and returns a count.  Here every IK
function returns an array of shape (n, 7) holding only the rows that were
produced (n is always even: every branch yields a pair of solutions, the second
being the "other" elbow/shoulder flip).  Rows that violate a joint limit are
kept but set to NaN, exactly as in the C++ code; use ``valid_solutions`` to drop
them.  The ``franka_J_ik_*`` functions return ``(Jsols, qsols)`` with shapes
(n, 7, 6) and (n, 7); each Jsols[k] is the TRANSPOSE of the 6x7 Jacobian, as in
the C++ code (so the usual Jacobian is ``Jsols[k].T``, rows = [v; w] is NOT the
layout: rows 0-2 are the angular part, 3-5 the linear part -- see ``J_from_q``).
"""
from __future__ import annotations

import functools
import logging
import math
from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "franka_fk", "J_from_q", "J_to_q", "franka_swivel",
    "franka_ik_q7", "franka_ik_q4", "franka_ik_q6", "franka_ik_swivel",
    "franka_ik_q1", "franka_ik_q2", "franka_ik_q3", "franka_ik_fixed_joints",
    "franka_J_ik_q7", "franka_J_ik_q4", "franka_J_ik_q6", "franka_J_ik_swivel",
    "valid_solutions", "closest_solution", "quat_wxyz_to_matrix",
    "flange_pose_to_E", "apply_delta_pose", "Q_LOW", "Q_UP", "Q_MID",
]

_log = logging.getLogger("geoFIK2")

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
PI = math.pi
D1 = 0.333
D3 = 0.316
A4 = 0.0825
A5 = 0.0825
D5 = 0.384
A7 = 0.088
DE = 0.2104                       # 0.107 + 0.1034
B1 = 0.3265918706887849           # sqrt(d3^2 + a4^2)
B2 = 0.39276233271534583          # sqrt(d5^2 + a5^2)
BETA1 = 0.25537561488738186       # atan(a4 / d3)
BETA2 = 0.21162680876562978       # atan(a5 / d5)

SING_TOL = 1e-5                   # tolerance for entering singularity handling
ERR_THRESH = 0.002                # swivel-angle solver error threshold
MAX_N_POINTS = 1000               # max discretisation points (swivel solver)

# NOTE: the C++ source has q_up[1] = 1.762 (typo, Franka limit is 1.7628).
Q_LOW = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
Q_UP = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
Q_MID = np.array([0.0, 0.0, 0.0, -1.5708, 0.0, 1.8675, 0.0])

# Jacobian (orientation only) at the home configuration
J0_S = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                 [0.0, 1.0, 0.0, -1.0, 0.0, -1.0, 0.0],
                 [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0]])

_Z1 = np.array([0.0, 0.0, D1])
_KZ = np.array([0.0, 0.0, 1.0])


def _quiet(fn):
    """Silence NumPy warnings: NaN/inf are handled the same way as in C++."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with np.errstate(all="ignore"):
            return fn(*args, **kwargs)
    return wrapper


# --------------------------------------------------------------------------- #
# Small math helpers
# --------------------------------------------------------------------------- #
def _vec3(x) -> np.ndarray:
    return np.asarray(x, dtype=float).reshape(3)


def _rot(ROE) -> np.ndarray:
    R = np.asarray(ROE, dtype=float)
    if R.size != 9:
        raise ValueError("ROE must be a 3x3 matrix or a flat row-first array of 9 values")
    return R.reshape(3, 3)


def _unit(u: np.ndarray) -> np.ndarray:
    return u / np.linalg.norm(u)


def R_axis_angle(s, theta: float) -> np.ndarray:
    """Rotation matrix for a rotation of ``theta`` about unit axis ``s``."""
    x, y, z = float(s[0]), float(s[1]), float(s[2])
    ct, st = math.cos(theta), math.sin(theta)
    omc = 1.0 - ct
    return np.array([
        [ct + x * x * omc, x * y * omc - z * st, x * z * omc + y * st],
        [y * x * omc + z * st, ct + y * y * omc, y * z * omc - x * st],
        [z * x * omc - y * st, z * y * omc + x * st, ct + z * z * omc],
    ])


def signed_angle(v1, v2, s) -> float:
    """Signed angle from v1 to v2 about axis s."""
    return float(np.arctan2(np.dot(np.cross(v1, v2), s), np.dot(v1, v2)))


def _check_limits(q: np.ndarray, n: int) -> None:
    """Wrap first ``n`` joints around Q_MID and NaN-out the ones outside limits."""
    for i in range(n):
        q[i] = Q_MID[i] + np.arctan2(np.sin(q[i] - Q_MID[i]), np.cos(q[i] - Q_MID[i]))
        if q[i] < Q_LOW[i] or q[i] > Q_UP[i]:
            q[i] = np.nan


def q_from_J(J: np.ndarray) -> np.ndarray:
    """q1..q6 from the full rotational part (3x7) of the Jacobian."""
    dof = 7
    q = np.zeros(dof - 1)
    J_old = J0_S.copy()
    for i in range(dof - 1):
        s = J[:, i]
        q[i] = signed_angle(J_old[:, i + 1], J[:, i + 1], s)
        if i == dof - 2:
            break
        J_old[:, i + 1:] = R_axis_angle(s, q[i]) @ J_old[:, i + 1:]
    return q


def q_from_low_J(J: np.ndarray) -> np.ndarray:
    """q1..q3 from the first 4 columns of the rotational Jacobian."""
    dof = 4
    q = np.zeros(dof - 1)
    J_old = J0_S[:, :dof].copy()
    for i in range(dof - 1):
        s = J[:, i]
        q[i] = signed_angle(J_old[:, i + 1], J[:, i + 1], s)
        if i == dof - 2:
            break
        J_old[:, i + 1:] = R_axis_angle(s, q[i]) @ J_old[:, i + 1:]
    return q


# --------------------------------------------------------------------------- #
# Forward kinematics and Jacobian from q
# --------------------------------------------------------------------------- #
def _T_rpy(r, p, y, px, py, pz) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = (math.cos(r), math.sin(r), math.cos(p),
                              math.sin(p), math.cos(y), math.sin(y))
    return np.array([
        [cp * cy, cy * sp * sr - cr * sy, sr * sy + cr * cy * sp, px],
        [cp * sy, cr * cy + sp * sr * sy, cr * sp * sy - cy * sr, py],
        [-sp, cp * sr, cp * cr, pz],
        [0.0, 0.0, 0.0, 1.0]])


def _T_rot_z(theta, px=0.0, py=0.0, pz=0.0) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0, px],
                     [s, c, 0.0, py],
                     [0.0, 0.0, 1.0, pz],
                     [0.0, 0.0, 0.0, 1.0]])


def _frame_transforms(q) -> List[np.ndarray]:
    """Transforms between adjacent frames for joint angles q."""
    return [
        _T_rpy(0, 0, 0, 0, 0, 0.333) @ _T_rot_z(q[0]),            # T01
        _T_rpy(-PI / 2, 0, 0, 0, 0, 0) @ _T_rot_z(q[1]),          # T12
        _T_rpy(PI / 2, 0, 0, 0, -0.316, 0) @ _T_rot_z(q[2]),      # T23
        _T_rpy(PI / 2, 0, 0, 0.0825, 0, 0) @ _T_rot_z(q[3]),      # T34
        _T_rpy(-PI / 2, 0, 0, -0.0825, 0.384, 0) @ _T_rot_z(q[4]),  # T45
        _T_rpy(PI / 2, 0, 0, 0, 0, 0) @ _T_rot_z(q[5]),           # T56
        _T_rpy(PI / 2, 0, 0, 0.088, 0, 0) @ _T_rot_z(q[6]),       # T67
        _T_rpy(0, 0, 0, 0, 0, 0.107),                              # T78
        _T_rot_z(-PI / 4, 0, 0, 0.1034),                           # T8E
    ]


T8E = _T_rot_z(-PI / 4, 0, 0, 0.1034)


def _ee_number(ee: str) -> int:
    if ee == "E":
        return 9
    if ee in ("F", "8"):
        return 8
    if ee in "1234567" and len(ee) == 1:
        return int(ee)
    return 9


def franka_fk(q: Sequence[float], ee: str = "E") -> np.ndarray:
    """Forward kinematics: 4x4 transform of frame ``ee`` w.r.t. frame O."""
    een = _ee_number(ee)
    Ti = _frame_transforms(q)
    T = Ti[0]
    for i in range(1, een):
        T = T @ Ti[i]
    return T


def _fk_all_frames(q) -> List[np.ndarray]:
    Ti = _frame_transforms(q)
    Ts = [Ti[0]]
    for i in range(1, 9):
        Ts.append(Ts[-1] @ Ti[i])
    return Ts


def J_from_q(q: Sequence[float], ee: str = "E") -> np.ndarray:
    """
    Transpose of the Jacobian, shape (7, 6), for joint angles q and frame ``ee``.
    Row i is joint i: [s_i (angular, 3), r x s_i (linear, 3)].
    """
    een = _ee_number(ee)
    cols = 7 if een >= 7 else een
    Ti = _frame_transforms(q)
    T = Ti[0]
    J6d = np.zeros((6, 7))
    J6d[:, 0] = [0, 0, 1, 0, 0, 0]
    for i in range(1, een):
        T = T @ Ti[i]
        if i < 7:
            s = T[:3, 2]
            r = T[:3, 3]
            J6d[:3, i] = s
            J6d[3:, i] = np.cross(r, s)
    px, py, pz = -T[0, 3], -T[1, 3], -T[2, 3]
    Adj = np.eye(6)
    Adj[3:, :3] = [[0, -pz, py], [pz, 0, -px], [-py, px, 0]]
    J6d = Adj @ J6d
    Jarr = np.zeros((7, 6))
    Jarr[:cols] = J6d[:, :cols].T
    return Jarr


def J_to_q(J: np.ndarray, R, ee: str = "E") -> np.ndarray:
    """
    Joint angles from the Jacobian transpose ``J`` (7x6) and the rotation matrix
    ``R`` of the ee frame ('E', 'F' or '8').
    """
    J = np.asarray(J, dtype=float)
    R = _rot(R)
    Jrot = J[:, :3].T                                   # 3x7
    s6, s7 = J[5, :3], J[6, :3]
    i7 = np.cross(s6, s7)
    ie = R[:, 0]
    q7 = signed_angle(i7, ie, s7) + (PI / 4 if ee == "E" else 0.0)
    q7 = math.atan2(math.sin(q7), math.cos(q7))          # wrap to (-pi, pi]
    return np.append(q_from_J(Jrot), q7)


# --------------------------------------------------------------------------- #
# Internal representation of one geometric branch
# --------------------------------------------------------------------------- #
class _Branch(NamedTuple):
    s2: np.ndarray
    s3: np.ndarray
    s4: np.ndarray
    s5: np.ndarray
    s6: np.ndarray
    s7: np.ndarray
    r4: np.ndarray      # r_4S_O
    r5: np.ndarray      # r_5S_O (= r_6S_O)
    q7: float


def _s2_from_s3(s3: np.ndarray, q1_sing: float) -> np.ndarray:
    t = s3[1] ** 2 + s3[0] ** 2
    if t > SING_TOL ** 2:
        sq = math.sqrt(t)
        return np.array([-s3[1] / sq, s3[0] / sq, 0.0])
    return np.array([math.sin(q1_sing), math.cos(q1_sing), 0.0])


def _arm_dirs(s5, r6, q1_sing):
    """Given s5 and r6 (=r_6S_O) compute s2, s3, s4 and r4."""
    s4 = _unit(np.cross(s5, r6))
    r4 = r6 - D5 * s5 + A5 * np.cross(s5, s4)
    s3 = _unit(R_axis_angle(s4, BETA1) @ r4)
    return _s2_from_s3(s3, q1_sing), s3, s4, r4


def _q_rows(b: _Branch) -> Tuple[np.ndarray, np.ndarray]:
    """The two joint-angle solutions (shoulder flip) of a branch."""
    J = np.column_stack((_KZ, b.s2, b.s3, b.s4, b.s5, b.s6, b.s7))
    sol1 = q_from_J(J)
    J[:, 1] *= -1.0
    sol2 = q_from_low_J(J)
    qa = np.append(sol1, b.q7)
    _check_limits(qa, 7)
    qb = np.array([sol2[0], sol2[1], sol2[2], qa[3], qa[4], qa[5], qa[6]])
    _check_limits(qb, 3)
    return qa, qb


def _branches_to_q(branches: List[_Branch]) -> np.ndarray:
    rows = []
    for b in branches:
        rows.extend(_q_rows(b))
    return np.array(rows).reshape(-1, 7)


def _jacobian_rows(b: _Branch, r_EO: np.ndarray, ee: str) -> Tuple[np.ndarray, np.ndarray]:
    """The two Jacobian-transpose (7x6) solutions of a branch."""
    if ee == "6":
        r1 = -b.r5
        r4e = b.r4 - b.r5
        r5e = np.zeros(3)
    elif ee in ("8", "F"):
        base = _Z1 - r_EO + 0.1034 * b.s7
        r1, r4e, r5e = base, b.r4 + base, b.r5 + base
    else:
        base = _Z1 - r_EO
        r1, r4e, r5e = base, b.r4 + base, b.r5 + base

    Ja = np.zeros((7, 6))
    Jb = np.zeros((7, 6))
    Ja[0] = Jb[0] = [0, 0, 1, r1[1], -r1[0], 0]
    m = np.cross(r1, b.s2)
    Ja[1] = np.concatenate((b.s2, m))
    Jb[1] = -Ja[1]                               # second shoulder solution
    Ja[2] = Jb[2] = np.concatenate((b.s3, np.cross(r1, b.s3)))
    Ja[3] = Jb[3] = np.concatenate((b.s4, np.cross(r4e, b.s4)))
    Ja[4] = Jb[4] = np.concatenate((b.s5, np.cross(r5e, b.s5)))
    Ja[5] = Jb[5] = np.concatenate((b.s6, np.cross(r5e, b.s6)))
    if ee != "6":
        Ja[6] = Jb[6] = np.concatenate((b.s7, np.zeros(3)))
    return Ja, Jb


def _branches_to_Jq(branches: List[_Branch], r_EO: np.ndarray, ee: str,
                    joint_angles: bool) -> Tuple[np.ndarray, np.ndarray]:
    if ee not in ("E", "F", "8", "6"):
        raise ValueError("Jacobian_ee must be one of 'E', 'F', '8', '6'")
    Js, qs = [], []
    for b in branches:
        Js.extend(_jacobian_rows(b, r_EO, ee))
        if joint_angles:
            qs.extend(_q_rows(b))
    Jsols = np.array(Js).reshape(-1, 7, 6)
    if joint_angles:
        qsols = np.array(qs).reshape(-1, 7)
    else:
        qsols = np.full((len(Js), 7), np.nan)
    return Jsols, qsols


# --------------------------------------------------------------------------- #
# Geometric cores (shared by the IK and the J-IK functions)
# --------------------------------------------------------------------------- #
def _core_q7(r, R, q7, q1_sing) -> List[_Branch]:
    i_E, k_E = R[:, 0], R[:, 2]
    i_6 = R_axis_angle(k_E, -(q7 - PI / 4)) @ i_E
    s6 = np.cross(k_E, i_6)
    r6 = r - _Z1 - DE * k_E - A7 * i_6
    l = np.linalg.norm(r6)
    tmp = (B1 * B1 - l * l - B2 * B2) / (-2 * l * B2)
    if tmp > 1:
        if (tmp - 1) ** 2 < SING_TOL ** 2:
            tmp = 1.0
        else:
            _log.debug("unable to assemble kinematic chain (q7)")
            return []
    actmp = np.arccos(tmp)
    k_C = -r6 / l
    i_C = _unit(np.cross(k_C, s6))
    j_C = np.cross(k_C, i_C)
    ry, rz = s6 @ j_C, s6 @ k_C
    n_alphs = 2 if (D3 + D5 < l < B1 + B2) else 1
    alphas = (BETA2 + actmp, BETA2 - actmp)

    s5s = []
    for ia in range(n_alphs):
        sa2, ca2 = np.sin(alphas[ia]), np.cos(alphas[ia])
        tmp = -rz * ca2 / (ry * sa2)
        if tmp * tmp > 1:
            if abs(abs(tmp) - 1.0) < 0.04:
                tmp = 1.0 if tmp > 0 else -1.0
            else:
                continue
        t = np.arcsin(tmp)
        v = (-sa2 * np.cos(t), -sa2 * np.sin(t), -ca2)
        s5a = i_C * v[0] + j_C * v[1] + k_C * v[2]
        s5b = s5a + 2 * sa2 * np.cos(t) * i_C
        s5s += [s5a, s5b]

    out = []
    for s5 in s5s:
        s2, s3, s4, r4 = _arm_dirs(s5, r6, q1_sing)
        out.append(_Branch(s2, s3, s4, s5, s6, k_E, r4, r6, q7))
    return out


def _core_q4(r, R, q4, q1_sing, q7_sing) -> List[_Branch]:
    k_E = R[:, 2]
    r_ES = r - _Z1
    if np.sum(np.cross(r_ES, k_E) ** 2) < SING_TOL:
        return _core_q7(r, R, q7_sing, q1_sing)
    r_O7S = r_ES - DE * k_E
    r_O7S_E = R.T @ r_O7S
    alpha = q4 + BETA1 + BETA2 - PI
    lo2 = B1 * B1 + B2 * B2 - 2 * B1 * B2 * math.cos(alpha)
    lp2 = lo2 - r_O7S_E[2] ** 2
    if lp2 < 0:
        if lp2 * lp2 < SING_TOL ** 2:
            lp2 = 0.0
        else:
            _log.debug("unable to assemble kinematic chain (q4, triangle)")
            return []
    gamma2 = BETA2 + np.arcsin(B1 * math.sin(alpha) / math.sqrt(lo2))
    cg2, sg2 = np.cos(gamma2), np.sin(gamma2)
    Lp2 = r_O7S_E[0] ** 2 + r_O7S_E[1] ** 2
    phi = math.atan2(-r_O7S_E[1], -r_O7S_E[0])
    tmp = (Lp2 + A7 * A7 - lp2) / (2 * math.sqrt(Lp2) * A7)
    if tmp > 1.0:
        if (tmp - 1) ** 2 < SING_TOL ** 2:
            tmp = 1.0
        else:
            _log.debug("unable to assemble kinematic chain (q4, q7)")
            return []
    psi = np.arccos(tmp)
    q7s = (-phi - psi - 3 * PI / 4, -phi + psi - 3 * PI / 4)

    out = []
    for q7 in q7s:
        tv = np.array([math.cos(-q7 + 3 * PI / 4), math.sin(-q7 + 3 * PI / 4), 0.0])
        s6 = R @ tv
        tv = np.array([-A7 * math.cos(-q7 + PI / 4), -A7 * math.sin(-q7 + PI / 4), 0.0])
        r6 = R @ tv + r_O7S
        k_C = -r6 / np.linalg.norm(r6)
        i_C = _unit(np.cross(k_C, s6))
        j_C = np.cross(k_C, i_C)
        ry, rz = s6 @ j_C, s6 @ k_C
        tmp = -rz * cg2 / (ry * sg2)
        if tmp * tmp > 1:
            continue
        t = np.arcsin(tmp)
        for gamma in (t, PI - t):
            v = (-sg2 * np.cos(gamma), -sg2 * np.sin(gamma), -cg2)
            s5 = i_C * v[0] + j_C * v[1] + k_C * v[2]
            s2, s3, s4, r4 = _arm_dirs(s5, r6, q1_sing)
            out.append(_Branch(s2, s3, s4, s5, s6, k_E, r4, r6, q7))
    return out


def _core_q6_parallel(r_ES, R, sgn, q1_sing) -> List[_Branch]:
    s7 = R[:, 2]
    r_QS = r_ES + (-DE + sgn * D5) * s7
    r_SQ_Q = -(R.T @ r_QS)
    tmp = B1 * B1 - r_SQ_Q[2] ** 2
    if tmp * tmp < SING_TOL ** 2:
        tmp = 0.0
    if tmp < 0:
        _log.debug("unable to assemble kinematic chain (q6 parallel)")
        return []
    lp = math.sqrt(tmp)
    r_SpQ_Q = np.array([r_SQ_Q[0], r_SQ_Q[1], 0.0])
    l_SpQ = math.hypot(r_SQ_Q[0], r_SQ_Q[1])
    s5_Q = np.array([0.0, 0.0, -1.0 * sgn])

    out = []
    for L in (A5 + lp, A5 - lp):
        tmp = (-L * L + A7 * A7 + l_SpQ * l_SpQ) / (2 * A7 * l_SpQ)
        if (tmp - 1) ** 2 < SING_TOL:
            tmp = 1.0
        elif (tmp + 1) ** 2 < SING_TOL:
            tmp = -1.0
        if tmp * tmp > 1:
            continue
        a0 = np.arccos(tmp)
        for alpha in (a0, -a0):
            r_O6pQ_Q = R_axis_angle(_KZ, alpha) @ r_SpQ_Q
            r_O6pQ_Q = A7 * r_O6pQ_Q / l_SpQ
            i_4_Q = r_SpQ_Q - r_O6pQ_Q
            i_4_Q = (1.0 if L >= 0 else -1.0) * i_4_Q / np.linalg.norm(i_4_Q)
            r_O4Q_Q = r_O6pQ_Q + A5 * i_4_Q
            s6_Q = np.cross(r_O6pQ_Q, _KZ)
            r_O6Q_Q = np.array([r_O6pQ_Q[0], r_O6pQ_Q[1], r_O6pQ_Q[2] - sgn * D5])
            s4_Q = np.cross(i_4_Q, s5_Q)
            s3_Q = _unit(R_axis_angle(s4_Q, BETA1) @ (r_O4Q_Q - r_SQ_Q))
            s3, s4, s5, s6 = R @ s3_Q, R @ s4_Q, R @ s5_Q, R @ s6_Q
            q7 = math.atan2(r_O6pQ_Q[1], -r_O6pQ_Q[0]) + PI / 4
            s2 = _s2_from_s3(s3, q1_sing)
            r4 = R @ r_O4Q_Q + r_QS
            r6 = R @ r_O6Q_Q + r_QS
            out.append(_Branch(s2, s3, s4, s5, s6, s7, r4, r6, q7))
    return out


def _core_q6(r, R, q6, q1_sing, q7_sing) -> List[_Branch]:
    k_E = R[:, 2]
    r_ES = r - _Z1
    if np.sum(np.cross(r_ES, k_E) ** 2) < SING_TOL:
        return _core_q7(r, R, q7_sing, q1_sing)
    if math.sin(q6) ** 2 < SING_TOL ** 2:                    # PARALLEL CASE
        return _core_q6_parallel(r_ES, R, 1 if math.cos(q6) >= 0 else -1, q1_sing)

    # NON-PARALLEL CASE
    s7 = k_E
    gamma1 = PI - q6
    cg1, sg1 = math.cos(gamma1), math.sin(gamma1)
    r_O7S = r_ES - DE * s7
    r_PS = r_O7S + (A7 / math.tan(gamma1)) * s7
    lP = np.linalg.norm(r_PS)
    lC = A7 / sg1
    Cx, Cy, Cz = -(R.T @ r_PS)
    c = math.sqrt(A5 * A5 + (lC + D5) ** 2)
    tmp = (-B1 * B1 + lP * lP + c * c) / (2 * lP * c)
    if tmp > 1.0:
        if (tmp - 1) ** 2 < SING_TOL ** 2:
            tmp = 1.0
        else:
            _log.debug("unable to assemble kinematic chain (q6)")
            return []
    tau = np.arccos(tmp)
    n_gamma = 2 if (D3 + D5 + lC < lP < B1 + c) else 1
    g0 = tau + np.arctan(A5 / (D5 + lC)) + (PI if D5 < -lC else 0.0)
    gamma2s = [g0] if n_gamma == 1 else [g0, g0 - 2 * tau]

    s5s, q7s = [], []
    for g2 in gamma2s:
        d = lP * np.cos(g2)
        tmp = (d + Cz * cg1) / math.sqrt(Cx * Cx * sg1 * sg1 + Cy * Cy * sg1 * sg1)
        if tmp > 1:
            if (tmp - 1) ** 2 < SING_TOL ** 2:
                tmp = 1.0
            else:
                continue
        elif tmp < -1:
            if (tmp + 1) ** 2 < SING_TOL ** 2:
                tmp = -1.0
            else:
                continue
        u1 = np.arcsin(tmp)
        u2 = math.atan2(Cx * sg1, Cy * sg1)
        q7s.append(5 * PI / 4 - u1 + u2)
        s5s.append(R @ np.array([-sg1 * np.cos(u1 - u2), -sg1 * np.sin(u1 - u2), cg1]))
        q7s.append(PI / 4 + u1 + u2)
        s5s.append(R @ np.array([-sg1 * np.cos(PI - u1 - u2), -sg1 * np.sin(PI - u1 - u2), cg1]))

    out = []
    for s5, q7 in zip(s5s, q7s):
        r6 = r_PS - lC * s5
        s6 = _unit(np.cross(s7, r_O7S - r6))
        s2, s3, s4, r4 = _arm_dirs(s5, r6, q1_sing)
        out.append(_Branch(s2, s3, s4, s5, s6, s7, r4, r6, q7))
    return out


# ---- swivel-angle solver ---------------------------------------------------- #
def _sw_tri(q7, i_E, k_E, r_O7S):
    i_6 = R_axis_angle(k_E, -(q7 - PI / 4)) @ i_E
    s6 = np.cross(k_E, i_6)
    r6 = r_O7S - A7 * i_6
    l = np.linalg.norm(r6)
    tri = (B1 * B1 - l * l - B2 * B2) / (-2 * l * B2)
    return s6, r6, l, tri


def _sw_cone(s6, r6, l, tri):
    actmp = np.arccos(tri)
    alpha2 = BETA2 + actmp
    k_C = -r6 / l
    i_C = _unit(np.cross(k_C, s6))
    j_C = np.cross(k_C, i_C)
    ry, rz = s6 @ j_C, s6 @ k_C
    sa2, ca2 = np.sin(alpha2), np.cos(alpha2)
    cone = -rz * ca2 / (ry * sa2)
    return cone, (i_C, j_C, k_C, sa2, ca2)


def _sw_s5s(cone, geo):
    i_C, j_C, k_C, sa2, ca2 = geo
    t = np.arcsin(cone)
    v = (-sa2 * np.cos(t), -sa2 * np.sin(t), -ca2)
    s5a = i_C * v[0] + j_C * v[1] + k_C * v[2]
    s5b = s5a + 2 * sa2 * np.cos(t) * i_C
    return s5a, s5b


def _sw_errs(cone, geo, r6, theta, n1, r_O7S, u_O7S):
    errs = []
    for s5 in _sw_s5s(cone, geo):
        s4 = _unit(np.cross(s5, r6))
        r4 = r6 - D5 * s5 + A5 * np.cross(s5, s4)
        n2 = np.cross(r_O7S, r4)
        if np.dot(n2, s4) < 0:
            n2 = -n2
        e = np.arccos(np.cos(theta - signed_angle(n1, n2, u_O7S)))
        errs.append(e * e)
    return errs


def _sw_explore(q7m, theta, i_E, k_E, n1, r_O7S, u_O7S, q7step, n_fine):
    """Fine search around q7m (used close to singular geometries)."""
    best_q7 = q7m
    min_errs = [1e15, 1e15]
    min_err = 1e15
    inc = q7step / (2 * n_fine)
    q7up = q7m + q7step / 2
    q7j = q7m - q7step / 2
    while q7j < q7up:
        s6, r6, l, tri = _sw_tri(q7j, i_E, k_E, r_O7S)
        if tri > 1:
            if (tri - 1) ** 2 < SING_TOL:
                tri = 1.0
            else:
                q7j += inc
                continue
        cone, geo = _sw_cone(s6, r6, l, tri)
        if cone * cone > 1:
            q7j += inc
            continue
        errs = _sw_errs(cone, geo, r6, theta, n1, r_O7S, u_O7S)
        if errs[0] < min_err or errs[1] < min_err:
            best_q7 = q7j
            min_errs = errs
            min_err = min(errs)
        q7j += inc
    return min_errs, best_q7


def _sw_theta_err(q7, theta, i_E, k_E, n1, r_O7S, u_O7S, q7step, n_fine):
    """Squared swivel-angle error for both branches at q7. Returns (errs, q7)."""
    explore = (lambda: _sw_explore(q7, theta, i_E, k_E, n1, r_O7S, u_O7S, q7step, n_fine))
    s6, r6, l, tri = _sw_tri(q7, i_E, k_E, r_O7S)
    if tri > 1:
        if (tri - 1) ** 2 < SING_TOL:
            tri = 1.0
        else:
            return [1e10, 1e10], q7
    elif tri > 0.9 and n_fine > 0:
        return explore()
    cone, geo = _sw_cone(s6, r6, l, tri)
    if cone * cone > 1:
        if cone * cone < 1.2 and n_fine > 0:
            return explore()
        return [1e15, 1e15], q7
    if cone * cone > 0.8 and n_fine > 0:
        return explore()
    return _sw_errs(cone, geo, r6, theta, n1, r_O7S, u_O7S), q7


def _sw_one_sol(q7, i_E, k_E, r_O7S, branch, q1_sing) -> _Branch:
    s6, r6, l, tri = _sw_tri(q7, i_E, k_E, r_O7S)
    if tri > 1:
        tri = 1.0
    cone, geo = _sw_cone(s6, r6, l, tri)
    s5a, s5b = _sw_s5s(cone, geo)
    s5 = s5b if branch == 1 else s5a
    s2, s3, s4, r4 = _arm_dirs(s5, r6, q1_sing)
    return _Branch(s2, s3, s4, s5, s6, k_E, r4, r6, q7)


def _core_swivel(r, R, theta, q1_sing, n_points, n_fine) -> List[_Branch]:
    if not (2 <= n_points <= MAX_N_POINTS):
        raise ValueError(f"n_points must be in [2, {MAX_N_POINTS}]")
    k_E = R[:, 2]
    i_E = R[:, 0]
    r_O7S = r - DE * k_E - _Z1
    tmp = math.hypot(r_O7S[0], r_O7S[1])
    if tmp < SING_TOL:
        _log.debug("n1_O is undefined")
        return []
    n1 = np.array([r_O7S[1] / tmp, -r_O7S[0] / tmp, 0.0])
    u_O7S = r_O7S / np.linalg.norm(r_O7S)
    q7_step = (Q_UP[6] - Q_LOW[6]) / (n_points - 1)

    q7s = np.zeros(n_points)
    Errs = np.zeros((n_points, 2))
    close = ([], [])
    for i in range(n_points):
        q7 = Q_LOW[6] + i * q7_step
        errs, q7s[i] = _sw_theta_err(q7, theta, i_E, k_E, n1, r_O7S, u_O7S, q7_step, n_fine)
        Errs[i] = errs
        for b in (0, 1):
            if Errs[i, b] < ERR_THRESH:
                close[b].append(i)
    if not close[0] and not close[1]:
        return []

    # group consecutive hits, keep the best of each group
    best: List[Tuple[int, int]] = []
    for b in (0, 1):
        c = close[b]
        if not c:
            continue
        mn = c[0]
        for k in range(1, len(c)):
            if c[k] == c[k - 1] + 1:
                if Errs[c[k], b] < Errs[mn, b]:
                    mn = c[k]
            else:
                best.append((mn, b))
                mn = c[k]
        best.append((mn, b))
    best = best[:4]

    out = []
    for m0, m1 in best:
        q7_opt = q7s[m0]
        if 1 < m0 < n_points - 2:
            if Errs[m0 - 2, m1] < ERR_THRESH and Errs[m0 + 2, m1] < ERR_THRESH:
                if Errs[m0 + 1, m1] < Errs[m0 - 1, m1]:
                    e0, e1, e2, e3 = Errs[m0 - 1:m0 + 3, m1]
                    q71, q72 = q7s[m0], q7s[m0 + 1]
                else:
                    e0, e1, e2, e3 = Errs[m0 - 2:m0 + 2, m1]
                    q71, q72 = q7s[m0 - 1], q7s[m0]
                t = ((e1 - e0) * q71 - (e3 - e2) * q72 + (e2 - e1) * q7_step) / (e1 - e0 - e3 + e2)
                if q71 < t < q72:
                    q7_opt = t
        out.append(_sw_one_sol(q7_opt, i_E, k_E, r_O7S, m1, q1_sing))
    return out


# --------------------------------------------------------------------------- #
# Public IK functions
# --------------------------------------------------------------------------- #
@_quiet
def franka_ik_q7(r, ROE, q7: float, q1_sing: float = PI / 2) -> np.ndarray:
    """
    IK with q7 as the free (redundancy) variable.

    r   : position of frame E w.r.t. O, shape (3,)
    ROE : rotation of frame E w.r.t. O, (3,3) or flat row-first (9,)
    q7  : joint 7 angle [rad]
    q1_sing : fallback q1 when the shoulder is singular
    Returns (n, 7) array (n = 0, 2, 4, ...); limit-violating entries are NaN.
    """
    return _branches_to_q(_core_q7(_vec3(r), _rot(ROE), float(q7), q1_sing))


@_quiet
def franka_ik_q4(r, ROE, q4: float, q1_sing: float = PI / 2, q7_sing: float = 0.0) -> np.ndarray:
    """IK with q4 as the free variable. See ``franka_ik_q7``."""
    return _branches_to_q(_core_q4(_vec3(r), _rot(ROE), float(q4), q1_sing, q7_sing))


@_quiet
def franka_ik_q6(r, ROE, q6: float, q1_sing: float = PI / 2, q7_sing: float = 0.0) -> np.ndarray:
    """IK with q6 as the free variable. See ``franka_ik_q7``."""
    return _branches_to_q(_core_q6(_vec3(r), _rot(ROE), float(q6), q1_sing, q7_sing))


@_quiet
def franka_ik_swivel(r, ROE, theta: float, q1_sing: float = PI / 2,
                     n_points: int = 500, n_fine_search: int = 3) -> np.ndarray:
    """
    IK with the swivel angle ``theta`` as the free variable (numerical; the
    range of q7 is discretised in ``n_points`` points, max 1000).
    """
    return _branches_to_q(_core_swivel(_vec3(r), _rot(ROE), float(theta), q1_sing,
                                       n_points, n_fine_search))


# ---- IK + Jacobian ----------------------------------------------------------- #
@_quiet
def franka_J_ik_q7(r, ROE, q7: float, joint_angles: bool = False, Jacobian_ee: str = "E",
                   q1_sing: float = PI / 2) -> Tuple[np.ndarray, np.ndarray]:
    """
    Jacobians (and optionally joint angles) with q7 as free variable.
    Returns (Jsols (n,7,6) = Jacobian transposes, qsols (n,7)).
    Jacobian_ee in {'E','F','8','6'} is the frame the Jacobian refers to.
    """
    r = _vec3(r)
    return _branches_to_Jq(_core_q7(r, _rot(ROE), float(q7), q1_sing), r, Jacobian_ee, joint_angles)


@_quiet
def franka_J_ik_q4(r, ROE, q4: float, joint_angles: bool = False, Jacobian_ee: str = "E",
                   q1_sing: float = PI / 2, q7_sing: float = 0.0):
    """Like ``franka_J_ik_q7`` with q4 as free variable."""
    r = _vec3(r)
    return _branches_to_Jq(_core_q4(r, _rot(ROE), float(q4), q1_sing, q7_sing), r,
                           Jacobian_ee, joint_angles)


@_quiet
def franka_J_ik_q6(r, ROE, q6: float, joint_angles: bool = False, Jacobian_ee: str = "E",
                   q1_sing: float = PI / 2, q7_sing: float = 0.0):
    """Like ``franka_J_ik_q7`` with q6 as free variable."""
    r = _vec3(r)
    return _branches_to_Jq(_core_q6(r, _rot(ROE), float(q6), q1_sing, q7_sing), r,
                           Jacobian_ee, joint_angles)


@_quiet
def franka_J_ik_swivel(r, ROE, theta: float, joint_angles: bool = False, Jacobian_ee: str = "E",
                       q1_sing: float = PI / 2, n_points: int = 600, n_fine_search: int = 3):
    """Like ``franka_J_ik_q7`` with the swivel angle as free variable."""
    r = _vec3(r)
    return _branches_to_Jq(_core_swivel(r, _rot(ROE), float(theta), q1_sing, n_points, n_fine_search),
                           r, Jacobian_ee, joint_angles)


@_quiet
def franka_swivel(q: Sequence[float]) -> float:
    """Swivel angle of configuration q (inverse of ``franka_ik_swivel``'s input)."""
    Ts = _fk_all_frames(q)
    r4 = Ts[3][:3, 3] - _Z1
    r7 = Ts[6][:3, 3] - _Z1
    s4 = Ts[3][:3, 2]
    tmp = math.hypot(r7[0], r7[1])
    if tmp < SING_TOL:
        _log.debug("n1_O is undefined")
        return float("nan")
    n1 = np.array([r7[1] / tmp, -r7[0] / tmp, 0.0])
    n2 = np.cross(r7, r4)
    if np.dot(n2, s4) < 0:
        n2 = -n2
    return signed_angle(n1, n2, r7 / np.linalg.norm(r7))



# --------------------------------------------------------------------------- #
# IK with arbitrary joints fixed (numerical, position-priority)
# --------------------------------------------------------------------------- #
def _rotvec(Re: np.ndarray) -> np.ndarray:
    """Rotation vector (axis * angle) of a rotation matrix."""
    v = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    c = np.clip((np.trace(Re) - 1.0) / 2.0, -1.0, 1.0)
    ang = math.acos(c)
    if ang < 1e-8:
        return 0.5 * v
    if math.pi - ang < 1e-4:                         # near 180 deg: use the diagonal
        axis = np.sqrt(np.maximum((np.diag(Re) + 1.0) / 2.0, 0.0))
        axis = np.where(v < 0, -axis, axis) if np.any(v) else axis
        return ang * axis / max(np.linalg.norm(axis), 1e-12)
    return ang * v / (2.0 * math.sin(ang))


def _dls_pinv(A: np.ndarray, lam: float) -> np.ndarray:
    return A.T @ np.linalg.inv(A @ A.T + lam * lam * np.eye(A.shape[0]))


@_quiet
def franka_ik_fixed_joints(r, ROE, fixed, q_init=None, max_iter: int = 100,
                           pos_tol: float = 1e-6, ori_tol: float = 1e-4,
                           damping: float = 1e-3, max_step: float = 0.3):
    """
    IK with any subset of joints held at given values.

    fixed  : dict {joint_index (0-6): value [rad]}, e.g. {0: 0.0, 3: -2.0}
    q_init : starting configuration (use the CURRENT joint angles in a control
             loop: the solver is local and converges to the nearest solution).
             Defaults to Q_MID.

    The fixed joints are returned EXACTLY as given.  The remaining joints are
    solved with damped least squares and joint-limit clipping, with strict
    priority: (1) end-effector POSITION, (2) ORIENTATION in the null space of
    the position task.  So when an exact 6D solution exists it is found; when it
    does not (e.g. fewer than 6 free joints), position error is minimised first
    and orientation is matched as well as the leftover freedom allows.

    A single fixed joint in {3 (q4), 5 (q6), 6 (q7)} first tries the closed-form
    GeoFIK solver and picks the solution closest to ``q_init``.

    Returns (q (7,), info) with info = {"pos_err", "ori_err", "exact", "iterations"}
    (errors are norms: metres / radians).
    """
    r, R = _vec3(r), _rot(ROE)
    fixed = {int(k): float(v) for k, v in dict(fixed).items()}
    for k, v in fixed.items():
        if not 0 <= k <= 6:
            raise ValueError("joint indices must be in 0..6")
        if not Q_LOW[k] <= v <= Q_UP[k]:
            raise ValueError(f"fixed value for joint {k} ({v:.4f}) is outside its limits")
    q = np.array(Q_MID if q_init is None else np.asarray(q_init, dtype=float)[:7], dtype=float)
    for k, v in fixed.items():
        q[k] = v

    def _errors(qq):
        T = franka_fk(qq)
        return r - T[:3, 3], _rotvec(R @ T[:3, :3].T)

    # closed-form shortcut (exact, global over the branches)
    if len(fixed) == 1:
        (k, v), = fixed.items()
        fn = {3: franka_ik_q4, 5: franka_ik_q6, 6: franka_ik_q7}.get(k)
        if fn is not None:
            best = closest_solution(fn(r, R, v), q)
            if best is not None:
                best = best.copy()
                best[k] = v                       # return the fixed joint bit-exactly
                pe, oe = _errors(best)
                if np.linalg.norm(pe) < 1e-4 and np.linalg.norm(oe) < 1e-3:
                    return best, {"pos_err": float(np.linalg.norm(pe)),
                                  "ori_err": float(np.linalg.norm(oe)),
                                  "exact": True, "iterations": 0}

    free = [i for i in range(7) if i not in fixed]
    lo, hi = Q_LOW[free], Q_UP[free]
    q[free] = np.clip(q[free], lo, hi)
    n_it = 0
    for n_it in range(1, max_iter + 1):
        pe, oe = _errors(q)
        if np.linalg.norm(pe) < pos_tol and np.linalg.norm(oe) < ori_tol:
            n_it -= 1
            break
        Jt = J_from_q(q, "E")
        Jw = Jt[:, :3].T[:, free]                 # angular part  (3 x n_free)
        Jv = Jt[:, 3:].T[:, free]                 # linear part   (3 x n_free)
        Jv_p = _dls_pinv(Jv, damping)
        dq_p = Jv_p @ pe                          # priority 1: position
        big = np.abs(dq_p).max()
        if big > max_step:
            dq_p *= max_step / big
        N = np.eye(len(free)) - Jv_p @ Jv         # null space of the position task
        A = Jw @ N
        dq_o = N @ (_dls_pinv(A, 10.0 * damping) @ (oe - Jw @ dq_p))   # priority 2: orientation
        big = np.abs(dq_o).max()
        if big > max_step:                        # clipped separately so it can't starve position
            dq_o *= max_step / big
        dq = dq_p + dq_o
        q_new = np.clip(q[free] + dq, lo, hi)
        if np.abs(q_new - q[free]).max() < 1e-12:
            break
        q[free] = q_new
    pe, oe = _errors(q)
    pn, on = float(np.linalg.norm(pe)), float(np.linalg.norm(oe))
    return q, {"pos_err": pn, "ori_err": on,
               "exact": pn < max(pos_tol * 10, 1e-5) and on < max(ori_tol * 10, 1e-3),
               "iterations": n_it}


def franka_ik_q1(r, ROE, q1: float, q_init=None, **kw):
    """IK with q1 held at ``q1`` (numerical, position priority). See ``franka_ik_fixed_joints``."""
    return franka_ik_fixed_joints(r, ROE, {0: q1}, q_init, **kw)


def franka_ik_q2(r, ROE, q2: float, q_init=None, **kw):
    """IK with q2 held at ``q2`` (numerical, position priority). See ``franka_ik_fixed_joints``."""
    return franka_ik_fixed_joints(r, ROE, {1: q2}, q_init, **kw)


def franka_ik_q3(r, ROE, q3: float, q_init=None, **kw):
    """IK with q3 held at ``q3`` (numerical, position priority). See ``franka_ik_fixed_joints``."""
    return franka_ik_fixed_joints(r, ROE, {2: q3}, q_init, **kw)


# --------------------------------------------------------------------------- #
# Convenience helpers (not in the C++ library)
# --------------------------------------------------------------------------- #
def apply_delta_pose(q: Sequence[float], delta6: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Target pose (r, R) of frame E obtained by applying a relative command
    [dx, dy, dz, rx, ry, rz] (base frame, rotation as axis-angle vector, as in
    Isaac Lab's relative DifferentialIKController) to the pose of E at ``q``.
    """
    T = franka_fk(q)
    d = np.asarray(delta6, dtype=float)
    ang = np.linalg.norm(d[3:6])
    R = T[:3, :3] if ang < 1e-9 else R_axis_angle(d[3:6] / ang, ang) @ T[:3, :3]
    return T[:3, 3] + d[:3], R


def valid_solutions(qsols: np.ndarray) -> np.ndarray:
    """Drop rows containing NaN (joint-limit violations / failed branches)."""
    qsols = np.asarray(qsols, dtype=float).reshape(-1, 7)
    return qsols[~np.isnan(qsols).any(axis=1)]


def closest_solution(qsols: np.ndarray, q_ref: Sequence[float]) -> Optional[np.ndarray]:
    """Valid solution closest (Euclidean) to ``q_ref``; None if there is none."""
    v = valid_solutions(qsols)
    if len(v) == 0:
        return None
    return v[np.argmin(np.linalg.norm(v - np.asarray(q_ref, dtype=float)[:7], axis=1))]


def quat_wxyz_to_matrix(quat) -> np.ndarray:
    """Quaternion (w, x, y, z) -> 3x3 rotation matrix (IsaacLab convention)."""
    w, x, y, z = np.asarray(quat, dtype=float) / np.linalg.norm(quat)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def flange_pose_to_E(T_flange: np.ndarray) -> np.ndarray:
    """4x4 pose of the flange (frame 8/F) -> pose of the Franka-hand TCP frame E."""
    return np.asarray(T_flange, dtype=float) @ T8E


# --------------------------------------------------------------------------- #
# Self test:  python geoFIK.py
# --------------------------------------------------------------------------- #
def _selftest(n: int = 200, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    fails = {"q7": 0, "q4": 0, "q6": 0, "swivel": 0, "J": 0, "Jq": 0}
    tested = {k: 0 for k in fails}
    lo, hi = Q_LOW + 0.2, Q_UP - 0.2
    for _ in range(n):
        q = rng.uniform(lo, hi)
        T = franka_fk(q)
        r, R = T[:3, 3], T[:3, :3]
        cases = {
            "q7": franka_ik_q7(r, R, q[6]),
            "q4": franka_ik_q4(r, R, q[3]),
            "q6": franka_ik_q6(r, R, q[5]),
            "swivel": franka_ik_swivel(r, R, franka_swivel(q), n_points=300),
        }
        for name, sols in cases.items():
            tested[name] += 1
            v = valid_solutions(sols)
            ok = len(v) > 0 and np.min(np.abs(v - q).max(axis=1)) < (6e-2 if name == "swivel" else 1e-6)
            # every returned solution must reproduce the pose
            for s in v:
                Ts = franka_fk(s)
                ok &= np.allclose(Ts, T, atol=2e-2 if name == "swivel" else 1e-6)
            fails[name] += not ok
        # Jacobian IK vs. J_from_q
        Js, qs = franka_J_ik_q7(r, R, q[6], joint_angles=True)
        tested["J"] += 1
        good = True
        for J, s in zip(Js, qs):
            if np.isnan(s).any():
                continue
            good &= np.allclose(J, J_from_q(s, "E"), atol=1e-6)
        fails["J"] += not good
        # J_to_q round trip
        tested["Jq"] += 1
        fails["Jq"] += not np.allclose(J_to_q(J_from_q(q), R), q, atol=1e-6)
    for k in fails:
        print(f"{k:7s}: {tested[k] - fails[k]}/{tested[k]} passed")


if __name__ == "__main__":
    _selftest()