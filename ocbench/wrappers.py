"""Optional Cartesian action spaces for OCBench manipulation environments."""

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box

from ocbench import lie
from ocbench.controllers.ur5e_analytic_ik import AnalyticIKController
from ocbench.envs.manipulation_env import ManipulationEnv

# Unreachable targets are approached by bisection between the commanded pose and the target.
_BISECTION_STEPS = 8


def _validated_action(action, shape):
    action = np.asarray(action, dtype=np.float64)
    if action.shape != shape:
        raise ValueError(f'Expected action shape {shape}, got {action.shape}.')
    if not np.isfinite(action).all():
        raise ValueError('Cartesian actions must be finite.')
    return np.clip(action, -1.0, 1.0)


def _wrap_pi(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


class CartesianActionWrapper(gym.ActionWrapper):
    """Map (dx, dy, dz, dyaw, gripper) to the CPU environment's joint actions.

    Actions lie in [-1, 1]. Translation is in world axes, yaw is about world z,
    and the gripper points down. Per-step scales come from _ee_action_delta
    (normally 0.05 m, 0.3 rad, and 0.12 gripper units; five times larger in lite
    environments). Positive gripper actions close the fingers, matching the
    underlying environment.

    Deltas are added to a commanded pinch pose, so a zero action holds the arm
    in place instead of letting it sag. The commanded pose starts at the measured
    pose after reset, and is re-anchored to the measured pose when it is more than
    two steps away (e.g., when the arm is blocked). Targets are clipped to the
    environment's workspace and converted to attachment poses. If a target is
    unreachable, the arm moves as far toward it as inverse kinematics allows and
    step info sets the boolean 'ik_no_solution'. The commanded pose advances in
    step; action itself has no side effects.

    Joint deltas still obey the underlying environment's action limits, so a
    target may take multiple steps to reach. Observations, rewards, termination,
    reset, and episode limits are unchanged. Call reset before action or step.
    Released datasets contain joint actions and cannot be used as Cartesian
    actions without conversion.
    """

    def __init__(self, env):
        super().__init__(env)
        if not isinstance(env.unwrapped, ManipulationEnv):
            raise TypeError('CartesianActionWrapper requires a CPU OCBench manipulation environment.')
        self.action_space = Box(-1.0, 1.0, shape=(5,), dtype=np.float32)
        self._ik = AnalyticIKController()
        self.ik_no_solution = False
        self._target = None
        self._next_target = None

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        self.ik_no_solution = False
        self._target = None
        return result

    def _solve(self, base, pos, yaw, qpos):
        target_pinch = lie.SE3.from_rotation_and_translation(
            lie.SO3.from_z_radians(yaw) @ base._effector_down_rotation, pos
        )
        target_attach = target_pinch @ base._T_pa
        return self._ik.solve_with_status(target_attach.translation(), target_attach.rotation().wxyz, qpos)

    def action(self, action):
        base = self.env.unwrapped
        if base._data is None or base._reset_next_step:
            raise ValueError('Call reset before computing Cartesian actions.')
        delta = _validated_action(action, (5,)) * base._ee_action_delta
        data, model = base._data, base._model
        measured_pos = data.site_xpos[base._pinch_site_id].copy()
        rotation = data.site_xmat[base._pinch_site_id].reshape(3, 3)
        measured_yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        base_pos, base_yaw = measured_pos, measured_yaw
        if self._target is not None:
            yaw_offset = _wrap_pi(self._target[1] - measured_yaw)
            lead = 2 * base._ee_action_delta
            if np.all(np.abs(self._target[0] - measured_pos) <= lead[:3]) and abs(yaw_offset) <= lead[3]:
                base_pos, base_yaw = self._target[0], measured_yaw + yaw_offset
        goal_pos = np.clip(base_pos + delta[:3], *base._workspace_bounds)
        goal_yaw = base_yaw + delta[3]

        qpos = data.qpos[model.jnt_qposadr[base._arm_joint_ids]]
        self._ik.joint_limits = model.actuator_ctrlrange[base._arm_actuator_ids]
        target, self.ik_no_solution = self._solve(base, goal_pos, goal_yaw, qpos)
        reached = (goal_pos, goal_yaw)
        if self.ik_no_solution:
            # Move as far toward an unreachable goal as IK allows, instead of holding the arm.
            target, reached, found = qpos, (base_pos, base_yaw), False
            lo, hi = 0.0, 1.0
            for _ in range(_BISECTION_STEPS):
                t = 0.5 * (lo + hi)
                pos, yaw = base_pos + t * (goal_pos - base_pos), base_yaw + t * (goal_yaw - base_yaw)
                solution, failed = self._solve(base, pos, yaw, qpos)
                if failed:
                    hi = t
                else:
                    lo, target, reached, found = t, solution, (pos, yaw), True
            if not found:
                solution, failed = self._solve(base, base_pos, base_yaw, qpos)
                if not failed:
                    target = solution
        self._next_target = reached
        return base.normalize_action(np.concatenate([target - qpos, delta[4:]])).astype(np.float32)

    def step(self, action):
        joint_action = self.action(action)
        next_target = self._next_target
        ob, reward, terminated, truncated, info = self.env.step(joint_action)
        self._target = next_target
        return ob, reward, terminated, truncated, dict(info, ik_no_solution=self.ik_no_solution)


class MjWarpCartesianActionWrapper:
    """Batched counterpart of CartesianActionWrapper, with native Warp IK.

    Uses the CPU environment's workspace: by default x [0.10, 0.75],
    y [-0.65, 0.65], z [0.02, 0.45] meters in world coordinates. Like
    CartesianActionWrapper, deltas are added to a per-world commanded pinch pose
    that advances in step, and unreachable targets are approached as far as IK
    allows.

    action/step accept (nworld, 5), or broadcast a single (5,) action. The usual
    NumPy step interface copies the resulting joint actions to the host.
    action_gpu and step_cartesian_actions_gpu keep IK and actions on device;
    their input is a float32 Warp array with shape (nworld, 5). Returned device
    buffers are reused on subsequent calls, including across resets.
    ik_no_solution_gpu contains one integer failure flag per world. GPU inputs
    must be finite; invalid rows produce zero joint/gripper actions and set the
    failure flag.
    """

    def __init__(self, env):
        from ocbench.mjwarp.envs.manipulation import ManipulationMjWarpEnv

        if not isinstance(env, ManipulationMjWarpEnv):
            raise TypeError('MjWarpCartesianActionWrapper requires an OCBench MJWarp environment.')
        self.env = env
        self.single_action_space = Box(-1.0, 1.0, shape=(5,), dtype=np.float32)
        self.action_space = Box(-1.0, 1.0, shape=(env.nworld, 5), dtype=np.float32)
        self._joint_actions = None
        self._buffers_data = None
        self.ik_no_solution_gpu = None

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _ensure_buffers(self):
        if self.env._data is None:
            raise ValueError('Call reset before computing Cartesian actions.')
        if self._buffers_data is self.env._data:
            return
        from ocbench.mjwarp import analytic_ik

        self._kernels = analytic_ik
        wp = self.env._wp
        device = self.env.data.qpos.device
        cpu = self.env.cpu_env
        nworld = self.env.nworld
        self._joint_actions = wp.empty((nworld, 7), dtype=wp.float32, device=device)
        self.ik_no_solution_gpu = wp.zeros(nworld, dtype=wp.int32, device=device)
        self._target_pos = wp.zeros(nworld, dtype=wp.vec3, device=device)
        self._target_yaw = wp.zeros(nworld, dtype=wp.float32, device=device)
        self._target_valid = wp.zeros(nworld, dtype=wp.int32, device=device)
        self._next_target_pos = wp.zeros(nworld, dtype=wp.vec3, device=device)
        self._next_target_yaw = wp.zeros(nworld, dtype=wp.float32, device=device)
        self._arm_qpos_ids = wp.array(cpu.model.jnt_qposadr[cpu._arm_joint_ids], dtype=wp.int32, device=device)
        self._joint_delta = wp.array(cpu._joint_action_delta, dtype=wp.float32, device=device)
        self._ee_delta = wp.array(cpu._ee_action_delta, dtype=wp.float32, device=device)
        self._limits = wp.array(cpu.model.actuator_ctrlrange[cpu._arm_actuator_ids], dtype=wp.float32, device=device)
        self._buffers_data = self.env._data

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        self._ensure_buffers()
        self._target_valid.zero_()
        return result

    def reset_worlds(self, world_ids, **kwargs):
        result = self.env.reset_worlds(world_ids, **kwargs)
        self._ensure_buffers()
        valid = self._target_valid.numpy()
        valid[np.asarray(world_ids, dtype=int)] = 0
        self._target_valid.assign(valid)
        return result

    def action_gpu(self, action):
        """Map device Cartesian actions to a borrowed (nworld, 7) Warp buffer."""
        self._ensure_buffers()
        wp = self.env._wp
        device = self.env.data.qpos.device
        if action.shape != (self.env.nworld, 5) or action.dtype != wp.float32 or action.device != device:
            raise ValueError('Expected float32 Warp actions of shape (nworld, 5) on the simulation device.')
        cpu = self.env.cpu_env
        wp.launch(
            self._kernels.cartesian_actions,
            dim=self.env.nworld,
            inputs=[
                self.env.data.qpos,
                self.env.data.site_xpos,
                self.env.data.site_xmat,
                action,
                self._arm_qpos_ids,
                cpu._pinch_site_id,
                wp.vec3(*cpu._workspace_bounds[0]),
                wp.vec3(*cpu._workspace_bounds[1]),
                wp.vec3(*cpu._T_pa.translation()),
                wp.mat33(cpu._T_pa.rotation().as_matrix()),
                self._ee_delta,
                self._joint_delta,
                self._limits,
                self._target_pos,
                self._target_yaw,
                self._target_valid,
                self._joint_actions,
                self.ik_no_solution_gpu,
                self._next_target_pos,
                self._next_target_yaw,
            ],
            device=device,
        )
        return self._joint_actions

    def _commit_targets(self):
        wp = self.env._wp
        wp.copy(self._target_pos, self._next_target_pos)
        wp.copy(self._target_yaw, self._next_target_yaw)
        self._target_valid.fill_(1)

    def action(self, action):
        self._ensure_buffers()
        action = np.asarray(action)
        if action.shape == (5,):
            action = np.broadcast_to(action, (self.env.nworld, 5))
        action = _validated_action(action, (self.env.nworld, 5)).astype(np.float32)
        wp = self.env._wp
        return self.action_gpu(wp.array(action, dtype=wp.float32, device=self.env.data.qpos.device)).numpy()

    def step(self, action):
        joint_action = self.action(action)
        ob, reward, terminated, truncated, info = self.env.step(joint_action)
        self._commit_targets()
        return (
            ob,
            reward,
            terminated,
            truncated,
            dict(info, ik_no_solution=self.ik_no_solution_gpu.numpy().astype(bool)),
        )

    def step_cartesian_actions_gpu(self, action, done=None):
        """Map device actions and call the environment's GPU joint-action step."""
        result = self.env.step_joint_actions_gpu(self.action_gpu(action), done=done)
        self._commit_targets()
        return result
