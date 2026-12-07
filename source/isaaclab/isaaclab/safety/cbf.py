"""Whole-body Operational-Space CBF (Kinematic-OSCBF) safety filter for the Franka Panda.

Follows Morton & Pavone, "Safe, Task-Consistent Manipulation with Operational Space
Control Barrier Functions" (arXiv:2503.06736), velocity-control variant (Sec. IV-B).

    min_u   || Wj N(q) (u - qd_nom) ||^2 + || Wo J(q) (u - qd_nom) ||^2  + rho/2 ||t||^2     (Eq. 23-25)
    s.t.    grad_h_k . u + t_k >= -alpha * h_k(q)     whole-body containment (Eq. 48), joint limits (Eq. 45),
                                                      self-collision (Eq. 47), optional singularity (Eq. 43)
            qd_min <= u <= qd_max                     hard joint-velocity limits (Eq. 28)

The objective is *task-consistent*: it penalises deviation of the end-effector twist (J u) and of the
null-space motion (N u) instead of the raw joint velocity, so the filter sacrifices null-space / elbow
motion before it sacrifices the end-effector task.  Slack t (quadratic penalty) keeps the QP feasible
when constraints conflict (paper Eq. 6 / Remark).

Pure numpy; the QP is solved in its 40-ish-dim dual (Hildreth coordinate ascent), no external solver.
All coordinates are in the env/robot-base frame (world minus env_origin) -- same frame as your walls.
"""

from __future__ import annotations

import numpy as np

try:  # torch is optional; only used to accept/return tensors
    import torch
except ImportError:  # pragma: no cover
    torch = None

# --------------------------------------------------------------------------- #
# Franka kinematics (Craig / modified DH):  (alpha_{i-1}, a_{i-1}, d_i)
# --------------------------------------------------------------------------- #
_DH = np.array([
    [0.0,         0.0,     0.333],
    [-np.pi / 2,  0.0,     0.0],
    [np.pi / 2,   0.0,     0.316],
    [np.pi / 2,   0.0825,  0.0],
    [-np.pi / 2, -0.0825,  0.384],
    [np.pi / 2,   0.0,     0.0],
    [np.pi / 2,   0.088,   0.0],
])
_FLANGE_D = 0.107          # flange -> panda_hand origin (hand is rotated -45deg about z)
_TCP_D = 0.1034            # panda_hand -> fingertip centre

Q_MIN = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
Q_MAX = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
QDOT_MAX_DEFAULT = np.array([1.175, 1.175, 1.175, 1.175, 1.610, 2.610, 2.610])  # same as your teleop script


def _dh(alpha, a, d, theta):
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    return np.array([
        [ct,      -st,      0.0,  a],
        [st * ca,  ct * ca, -sa, -sa * d],
        [st * sa,  ct * sa,  ca,  ca * d],
        [0.0,      0.0,      0.0, 1.0],
    ])


def _frames(q):
    """Return list of 4x4 transforms for frames 1..7 (joint k rotates about z_k)."""
    T = np.eye(4)
    out = []
    for k in range(7):
        T = T @ _dh(_DH[k, 0], _DH[k, 1], _DH[k, 2], q[k])
        out.append(T.copy())
    return out


# --------------------------------------------------------------------------- #
# Collision spheres: (frame_index 1..7, centre in that frame [m], radius [m], group)
# Edit freely -- this is the part to tune against your USD / gripper / payload.
# Spheres whose centre lies on a joint axis that never moves them (frames 1, 2) are
# omitted: they cannot be steered, so a barrier on them would be infeasible.
# --------------------------------------------------------------------------- #
def _default_spheres():
    s = []
    # upper arm (frame 3, z along the arm)
    s += [(3, (0, 0, -0.25), 0.065, "upper"), (3, (0, 0, -0.10), 0.065, "upper")]
    # elbow
    s += [(4, (0, 0, 0.0), 0.07, "elbow")]
    # forearm (frame 5, z along the forearm)
    s += [(5, (0, 0, -0.30), 0.06, "forearm"), (5, (0, 0, -0.15), 0.065, "forearm"),
          (5, (0, 0, 0.0), 0.065, "forearm")]
    # wrist / link7
    s += [(7, (0, 0, 0.0), 0.06, "wrist")]
    # hand: hand-y axis expressed in frame 7 (hand is rotated -45deg about z)
    yh = np.array([np.sin(np.pi / 4), np.cos(np.pi / 4), 0.0])
    zp = _FLANGE_D + 0.04
    zt = _FLANGE_D + _TCP_D - 0.01
    for sgn in (+1, -1):
        s.append((7, tuple(sgn * 0.06 * yh + [0, 0, zp]), 0.05, "hand"))   # palm
        s.append((7, tuple(sgn * 0.045 * yh + [0, 0, zt]), 0.03, "hand"))   # fingertips
    return s


class WholeBodyCBF:
    def __init__(
        self,
        bounds=None,
        base_pos=(0.0, 0.0, 0.0),
        alpha_wall=10.0,       # [1/s] CBF class-K gain (paper uses 10 everywhere; bigger = later/harder braking)
        wall_margin=0.0,       # [m]   extra clearance on top of sphere radius
        active_dist=0.40,      # [m]   only constrain spheres closer than this to a wall
        alpha_joint=10.0,
        joint_margin=0.05,     # [rad]
        self_collision=True,
        alpha_self=5.0,
        self_margin=0.0,       # [m]   keep small: you work close to your own base
        qdot_max=QDOT_MAX_DEFAULT,
        W_joint=1.0,           # Wj: weight on null-space deviation  (scalar or (7,))
        W_op=1.0,              # Wo: weight on EE-twist deviation    (scalar, (6,)) -- raise to protect the EE task
        rho=1e3,               # slack penalty (higher = constraints harder)
        singularity=False,     # optional manipulability barrier h = mu(q) - eps  (Eq. 43)
        alpha_sing=10.0,
        mu_eps=0.005,
        hand_offset=_FLANGE_D, # controlled point along z7: panda_hand origin (your body_offset=[0,0,0])
        spheres=None,
        static_spheres=None,   # [(x,y,z,r)] in env frame, e.g. the pedestal; used for self-collision
    ):
        b = bounds or dict(x=(-0.2, 0.40), y=(-0.73, 0.73), z=(0.0, 0.9))
        self.lo = np.array([b["x"][0], b["y"][0], b["z"][0]], float)
        self.hi = np.array([b["x"][1], b["y"][1], b["z"][1]], float)
        self.base = np.asarray(base_pos, float)
        self.alpha_wall, self.wall_margin, self.active_dist = alpha_wall, wall_margin, active_dist
        self.alpha_joint, self.joint_margin = alpha_joint, joint_margin
        self.self_collision, self.alpha_self, self.self_margin = self_collision, alpha_self, self_margin
        self.qdot_max = np.asarray(qdot_max, float)
        self.Wj = np.broadcast_to(np.asarray(W_joint, float), (7,)).copy()
        self.Wo = np.broadcast_to(np.asarray(W_op, float), (6,)).copy()
        self.rho, self.singularity, self.alpha_sing, self.mu_eps = rho, singularity, alpha_sing, mu_eps
        self.hand_offset = hand_offset

        sph = spheres if spheres is not None else _default_spheres()
        self.s_frame = np.array([s[0] for s in sph], int)
        self.s_ctr = np.array([s[1] for s in sph], float)
        self.s_rad = np.array([s[2] for s in sph], float)
        self.s_grp = [s[3] for s in sph]
        self.static = np.array(static_spheres if static_spheres is not None else
                               [(0, 0, 0.15, 0.10), (0, 0, 0.33, 0.10)], float).reshape(-1, 4)
        self.static[:, :3] += self.base
        self._build_pairs()
        self.last_info = {}

    # ------------------------------------------------------------------ kinematics
    def sphere_kinematics(self, q):
        """centres (N,3) and position Jacobians (N,3,7) in the env frame."""
        T = _frames(q)
        origins = np.array([t[:3, 3] for t in T])
        zaxes = np.array([t[:3, 2] for t in T])
        N = len(self.s_rad)
        P = np.zeros((N, 3))
        J = np.zeros((N, 3, 7))
        for i in range(N):
            k = self.s_frame[i] - 1
            p = T[k][:3, :3] @ self.s_ctr[i] + T[k][:3, 3] + self.base
            P[i] = p
            for j in range(k + 1):                       # joints 1..k+1 move this point
                J[i, :, j] = np.cross(zaxes[j], p - (origins[j] + self.base))
        return P, J

    def tcp_position(self, q):
        T = _frames(q)[-1]
        return T[:3, :3] @ np.array([0, 0, _FLANGE_D + _TCP_D]) + T[:3, 3] + self.base

    # ------------------------------------------------------------------ self-collision pairs
    def _build_pairs(self):
        order = {"upper": 3, "elbow": 4, "forearm": 5, "wrist": 6, "hand": 7}
        self.pairs = []
        n = len(self.s_rad)
        for i in range(n):
            for j in range(i + 1, n):
                a, b = order.get(self.s_grp[i], 0), order.get(self.s_grp[j], 0)
                if abs(a - b) >= 2:                      # skip same / neighbouring links
                    self.pairs.append((i, j))
        # moving sphere vs fixed pedestal spheres: forearm / wrist / hand only
        self.static_pairs = [i for i in range(n) if self.s_grp[i] in ("forearm", "wrist", "hand")]

    # ------------------------------------------------------------------ barrier assembly
    def _constraints(self, q):
        """Return A (m,7), b (m,) with  A u >= b, plus diagnostics."""
        P, J = self.sphere_kinematics(q)
        rows, rhs, tags = [], [], []
        h_wall_min, h_self_min = np.inf, np.inf

        # --- walls: h = n.p - c - r - margin  (n inward) ---------------------------------
        for ax in range(3):
            for side, bound in ((+1, self.lo[ax]), (-1, self.hi[ax])):
                h = side * (P[:, ax] - bound) - self.s_rad - self.wall_margin
                h_wall_min = min(h_wall_min, h.min())
                for i in np.where(h < self.active_dist)[0]:
                    g = side * J[i, ax, :]
                    if np.linalg.norm(g) < 1e-6:         # uncontrollable -> skip (would be infeasible)
                        continue
                    rows.append(g); rhs.append(-self.alpha_wall * h[i])
                    tags.append(("wall", "xyz"[ax] + ("-" if side > 0 else "+"), i, h[i]))

        # --- self-collision (weak, small margin) ------------------------------------------
        if self.self_collision:
            for i, j in self.pairs:
                d = P[i] - P[j]
                dist = np.linalg.norm(d) + 1e-9
                h = dist - self.s_rad[i] - self.s_rad[j] - self.self_margin
                h_self_min = min(h_self_min, h)
                if h < 0.15:
                    g = (d / dist) @ (J[i] - J[j])
                    if np.linalg.norm(g) > 1e-6:
                        rows.append(g); rhs.append(-self.alpha_self * h)
                        tags.append(("self", f"{self.s_grp[i]}-{self.s_grp[j]}", i, h))
            for i in self.static_pairs:
                for c in self.static:
                    d = P[i] - c[:3]
                    dist = np.linalg.norm(d) + 1e-9
                    h = dist - self.s_rad[i] - c[3] - self.self_margin
                    h_self_min = min(h_self_min, h)
                    if h < 0.15:
                        g = (d / dist) @ J[i]
                        if np.linalg.norm(g) > 1e-6:
                            rows.append(g); rhs.append(-self.alpha_self * h)
                            tags.append(("self", f"{self.s_grp[i]}-base", i, h))

        # --- joint position limits, RD1 CBF  h = q - qmin_m  /  qmax_m - q   (paper Eq. 45) ---
        qlo, qhi = Q_MIN + self.joint_margin, Q_MAX - self.joint_margin
        for j in range(7):
            for sgn, h in ((+1, q[j] - qlo[j]), (-1, qhi[j] - q[j])):
                if h < 0.3:
                    g = np.zeros(7); g[j] = sgn
                    rows.append(g); rhs.append(-self.alpha_joint * h)
                    tags.append(("joint", f"q{j+1}{'-' if sgn > 0 else '+'}", j, h))

        # --- optional singularity barrier  h = mu(q) - eps  (paper Eq. 43-44), FD gradient ---
        if self.singularity:
            mu0 = self._mu(q)
            h = mu0 - self.mu_eps
            if h < 0.05:
                g = np.array([(self._mu(q + 1e-6 * np.eye(7)[j]) - mu0) / 1e-6 for j in range(7)])
                rows.append(g); rhs.append(-self.alpha_sing * h)
                tags.append(("sing", "mu", 0, h))

        A = np.array(rows).reshape(-1, 7)
        b = np.array(rhs)
        return A, b, tags, h_wall_min, h_self_min

    # ------------------------------------------------------------------ task kinematics
    def hand_jacobian(self, q):
        """Analytic 6x7 Jacobian [v; w] of the controlled point (panda_hand origin), env frame."""
        T = _frames(q)
        p = T[-1][:3, :3] @ np.array([0, 0, self.hand_offset]) + T[-1][:3, 3]
        J = np.zeros((6, 7))
        for j in range(7):
            z, o = T[j][:3, 2], T[j][:3, 3]
            J[:3, j] = np.cross(z, p - o)
            J[3:, j] = z
        return J

    def _mu(self, q):
        J = self.hand_jacobian(q)
        return float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))

    @staticmethod
    def _pinv(J, lam=1e-3):
        return J.T @ np.linalg.inv(J @ J.T + lam ** 2 * np.eye(J.shape[0]))

    # ------------------------------------------------------------------ QP (dual coordinate ascent)
    @staticmethod
    def _solve_qp(P, u_nom, A, b, rho, lb, ub, iters=300, tol=1e-9):
        """min 0.5 (u-u_nom)^T P (u-u_nom) + rho/2 |t|^2   s.t.  A u + t >= b (t>=0),  lb <= u <= ub.

        Eliminating the slack gives diag(1/rho) on the CBF rows of the dual Hessian; the box rows are hard.
        """
        n, m = len(u_nom), len(b)
        Pinv = np.linalg.inv(P)
        G = np.vstack([-A, np.eye(n), -np.eye(n)])               # G u <= h
        h = np.concatenate([-b, ub, -lb])
        H = G @ Pinv @ G.T
        H[np.arange(m), np.arange(m)] += 1.0 / rho              # slack on CBF rows only
        d = h - G @ u_nom
        diag = np.diag(H) + 1e-12
        lam = np.zeros(len(h))
        for _ in range(iters):
            moved = 0.0
            for i in range(len(h)):
                new = max(0.0, lam[i] - (H[i] @ lam + d[i]) / diag[i])
                moved = max(moved, abs(new - lam[i]))
                lam[i] = new
            if moved < tol:
                break
        return u_nom - Pinv @ G.T @ lam, lam[:m]

    # ------------------------------------------------------------------ public API
    def filter(self, q, qdot_des, J=None):
        """q (7,), qdot_des (7,) -> qdot_safe (7,). numpy or torch in / same type out.

        J : optional (6,7) jacobian of the controlled body (e.g. the sim one you already fetch);
            defaults to the analytic panda_hand Jacobian.
        """
        is_t = torch is not None and isinstance(qdot_des, torch.Tensor)
        dev = qdot_des.device if is_t else None
        dtype = qdot_des.dtype if is_t else None
        to_np = lambda x: (x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)).astype(float)
        q_np = to_np(q).reshape(-1)[:7]
        u0 = to_np(qdot_des).reshape(-1)[:7]
        J = self.hand_jacobian(q_np) if J is None else to_np(J).reshape(6, 7)

        # task-consistent objective  (Eq. 24-25):  P = N^T Wj^2 N + J^T Wo^2 J
        N = np.eye(7) - self._pinv(J) @ J
        Wj, Wo = np.diag(self.Wj), np.diag(self.Wo)
        P = N.T @ Wj.T @ Wj @ N + J.T @ Wo.T @ Wo @ J + 1e-6 * np.eye(7)

        A, b, tags, hw, hs = self._constraints(q_np)
        u0c = np.clip(u0, -self.qdot_max, self.qdot_max)
        u, lam = self._solve_qp(P, u0c, A, b, self.rho, -self.qdot_max, self.qdot_max) if len(b) else (u0c, np.zeros(0))
        u = np.clip(u, -self.qdot_max, self.qdot_max)

        du = u - u0
        self.last_info = dict(
            h_wall_min=float(hw), h_self_min=float(hs), n_constraints=len(b),
            active=[tags[i] for i in np.where(lam > 1e-6)[0]],
            ee_twist_err=float(np.linalg.norm(J @ du)),        # how much the filter bent the EE task
            nullspace_mod=float(np.linalg.norm(N @ du)),       # how much it used the null space
            slack=float(np.max(np.maximum(b - A @ u, 0.0))) if len(b) else 0.0,   # >0: conflicting constraints
        )
        return torch.as_tensor(u, device=dev, dtype=dtype) if is_t else u

    @staticmethod
    def joint_vel_to_action(jacobian, qdot_safe, dt, scale=1.0, gripper=None):
        """Safe joint velocity -> env relative-pose action (dls diff-IK with action scale `scale`).
        jacobian: (6,7) of the controlled body.  Returns (1,6[+g]) torch tensor."""
        J = jacobian.reshape(6, 7).to(qdot_safe.dtype)
        delta = ((J @ (qdot_safe.reshape(7) * dt)) / scale).reshape(1, 6)
        return delta if gripper is None else torch.cat([delta, gripper.reshape(1, -1)], dim=-1)