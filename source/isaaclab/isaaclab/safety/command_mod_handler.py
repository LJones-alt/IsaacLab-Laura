import safety_barrier
import enum 
import isaaclab.utils.geoFIK2 as geoFIK2
from isaaclab.utils.forwards_kinematics import ForwardsDynamics

# status handler 
class Status(Enum):
    OK =0 ,
    RISK =1,
    RECOVERY =2

# Hysteresis values
class Hyst():
    H_OK = 0.01,
    H_REC = 0.001,
    H_EXIT_REC = 0.01

class SafetyHandler():
    def __init__(self, env, adjustment : float = 0.15):
        self.env = env
        self.ik_controller : DifferentialIKController 
        self.apf = JP_APF(device=env.device)
        self.q_des : torch.zeros(7, device=env.device)
        self.q_dot_des : torch.tensor(7, device = env.device)
        self.forwards_kin = ForwardsDynamics()
        self.safety_state = Status.OK # init in OK state
        self.adjustment = adjustment # how much the correction can influence the motion
        self.safety_val , self.joint_vals = self._get_safety()


    def _init():
        ik_cfg = DifferentialIKControllerCfg(
            command_type="pose", 
            use_relative_mode=True, 
            ik_method="dls"
        )
        self.ik_controller = DifferentialIKController(ik_cfg, num_envs=self.env.num_envs, device=self.env.device)

    def _comp_desired_vel(self, actions, robot):
        current_q = robot.data.joint_pos[:, 0:7]
        hand_body_idx = robot.find_bodies("panda_hand")[0]
        ee_frame = self.env.scene["ee_frame"]
        ee_pos = ee_frame.data.target_pos_w[:, 0, :] - self.env.scene.env_origins
        ee_quat = ee_frame.data.target_quat_w[:, 0, :]
        
        ee_body_idx = ee_frame.body_physx_index if hasattr(ee_frame, "body_physx_index") else 7
        jacobian = robot.root_physx_view.get_jacobians()[:, hand_body_idx, :, 0:7]
        delta_pose = actions[:, 0:6]
        self.ik_controller.set_command(delta_pose, ee_pos=ee_pos, ee_quat=ee_quat)
        q_target = self.ik_controller.compute(
            ee_pos=ee_pos,
            ee_quat=ee_quat,
            jacobian=jacobian,
            joint_pos=current_q,
        )

        dt = self.env.physics_dt
        commanded_joint_vel = (q_target - current_q) / dt
        commanded_joint_vel = torch.where(
            torch.abs(commanded_joint_vel) < 1e-5,
            torch.tensor(0.0, device=commanded_joint_vel.device, dtype=commanded_joint_vel.dtype),
            commanded_joint_vel
        )
        QDOT_MAX = torch.tensor([1.175, 1.175, 1.175, 1.175, 1.610, 2.610, 2.610], device=env.device)
        q_dot_des = torch.clamp(commanded_joint_vel, -QDOT_MAX, QDOT_MAX)
        self.q_des = q_target
        self.q_dot_des = q_dot_des
        return q_dot_des, q_target

    def _get_safety(self):
        



## PUBLIC ###
    def get_q_des(self):
        # return current goal joint position
        return self.q_des
    
    def get_q_dot_des(self):
        # return current goal joint velocity
        return self.q_dot_des