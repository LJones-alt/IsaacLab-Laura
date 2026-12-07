from dataclasses import dataclass
import torch

@dataclass
class SafetyFilterCfg:
    h_slow: float = 0.01          # start slowing below this
    h_crit: float = 0.002         # speed reaches 0 / critical latch sets
    h_exit: float = 0.02          # latch releases above this
    per_joint_slowdown: bool = False  # True: only slow joints with g_i*qd_i < 0
    repulsion: bool = False       # toggle: add push-away velocity
    k_rep: float = 0.5            # peak repulsion joint-speed norm (rad/s)
    improve_margin: float = 0.0   # required g·qd while critical (>0 forces recovery drift)

def _smoothstep(x):
    x = torch.clamp(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)

class APFSafetyFilter:
    def __init__(self, cfg, eval_fn, qdot_max):
        """eval_fn(q, qdot) -> (h: scalar tensor, g: (7,) tensor of dh/dqdot)"""
        self.cfg, self.eval_fn, self.qdot_max = cfg, eval_fn, qdot_max
        self.critical = False

    def reset(self):
        self.critical = False

    def __call__(self, q, qd_des):
        c, eps = self.cfg, 1e-9
        h_cmd, g = self.eval_fn(q, qd_des)                         # look-ahead with command
        h_stat, g0 = self.eval_fn(q, torch.zeros_like(qd_des))     # state-only

        # latch with hysteresis (on the static value so slowing can't cause chatter)
        if h_stat < c.h_crit:
            self.critical = True
        elif h_stat >= c.h_exit:
            self.critical = False

        qd = qd_des.clone()
        dh = torch.dot(g, qd_des)                  # first-order effect of command on safety

        # slowdown, only for motion that worsens safety
        s = _smoothstep((h_cmd - c.h_crit) / (c.h_slow - c.h_crit))
        if h_cmd < c.h_slow and dh < 0:
            if c.per_joint_slowdown:
                qd = torch.where(g * qd_des < 0, qd_des * s, qd_des)
            else:
                qd = qd_des * s

        # critical: only allow motion with g·qd >= margin (min-norm projection)
        if self.critical:
            dh_now = torch.dot(g, qd)
            if dh_now < c.improve_margin:
                qd = qd + (c.improve_margin - dh_now) / (torch.dot(g, g) + eps) * g

        # optional repulsion along the state-only safety gradient
        depth = 0.0
        if c.repulsion:
            depth = float(_smoothstep(torch.as_tensor((c.h_slow - h_stat) / (c.h_slow - c.h_crit))))
            if self.critical:
                depth = 1.0
            qd = qd + c.k_rep * depth * g0 / (torch.norm(g0) + eps)

        qd = torch.clamp(qd, -self.qdot_max, self.qdot_max)
        active = bool(h_cmd < c.h_slow or self.critical or depth > 0)
        return qd, dict(active=active, critical=self.critical, h_cmd=float(h_cmd),
                        h_static=float(h_stat), scale=float(s), repulse=depth)