"""Warp kernels for irregular-time sensing and delayed chunked control (see ocbench.mjwarp.timing)."""

# Explicit scalar constructors make mutable loop variables in Warp.
# ruff: noqa: UP018, RUF046

import warp as wp

from ocbench.mjwarp.analytic_ik import _attach_pose, solve_ik, vec6
from ocbench.mjwarp.primitives.primitive_kernels import _clamp_vec3

INTERP_HOLD = 0
INTERP_LINEAR = 1
INTERP_CUBIC = 2


@wp.kernel
def increment_tick(tick: wp.array(dtype=int)):
    tick[0] = tick[0] + 1


@wp.kernel
def write_pending(
    world_ids: wp.array(dtype=int),
    slots: wp.array(dtype=int),
    targets: wp.array3d[float],
    pending_targets: wp.array4d[float],
):
    """Copy submitted chunks into their pending slots."""
    i = wp.tid()
    world, slot = world_ids[i], slots[i]
    for k in range(targets.shape[1]):
        for j in range(7):
            pending_targets[world, slot, k, j] = targets[i, k, j]


@wp.kernel
def apply_chunk_control(
    tick: wp.array(dtype=int),
    alive: wp.array(dtype=int),
    pending_seq: wp.array2d[int],
    pending_start: wp.array2d[int],
    pending_len: wp.array2d[int],
    pending_targets: wp.array4d[float],
    active_seq: wp.array(dtype=int),
    active_start: wp.array(dtype=int),
    active_len: wp.array(dtype=int),
    active_targets: wp.array3d[float],
    anchor: wp.array2d[float],
    anchor_rate: wp.array2d[float],
    command: wp.array2d[float],
    rate: wp.array2d[float],
    ctrl: wp.array2d[float],
    arm_actuator_ids: wp.array(dtype=int),
    gripper_actuator_ids: wp.array(dtype=int),
    arm_ctrl_low: wp.array(dtype=float),
    arm_ctrl_high: wp.array(dtype=float),
    gripper_actuator_count: int,
    stride: int,
    interpolation: int,
):
    """Write the joint command for the physics step that starts at `tick`.

    Of the pending chunks whose start tick has come, the most recently submitted one takes effect if it is newer than
    the active chunk; it supersedes every older pending chunk. Target k of a chunk starting at tick s is reached at tick
    s + (k + 1) * stride. With linear interpolation the command moves from the previous target (or the command when the
    chunk took effect) to target k over that stride; with hold it jumps to target k at s + k * stride. Cubic
    interpolation follows a Catmull-Rom (cubic Hermite) spline through the targets: it starts with the command's
    velocity when the chunk takes effect and reaches the last target at rest. After the last target the command holds
    it.
    """
    world = wp.tid()
    if alive[world] == 0:
        return
    t = tick[0]

    best = int(-1)
    best_seq = int(active_seq[world])
    for p in range(pending_seq.shape[1]):
        if pending_seq[world, p] > best_seq and pending_start[world, p] <= t:
            best = p
            best_seq = pending_seq[world, p]
    if best >= 0:
        n = pending_len[world, best]
        for k in range(n):
            for j in range(7):
                active_targets[world, k, j] = pending_targets[world, best, k, j]
        for j in range(7):
            anchor[world, j] = command[world, j]
            anchor_rate[world, j] = rate[world, j] * float(stride)
        active_seq[world] = best_seq
        active_start[world] = pending_start[world, best]
        active_len[world] = n
        for p in range(pending_seq.shape[1]):
            if pending_seq[world, p] <= best_seq:
                pending_seq[world, p] = -1

    n = active_len[world]
    if n == 0:
        return

    rel = t - active_start[world]
    k = rel // stride
    for j in range(7):
        value = float(0.0)
        velocity = float(0.0)  # Per tick.
        if k >= n:
            value = active_targets[world, n - 1, j]
        elif interpolation == INTERP_HOLD:
            value = active_targets[world, k, j]
        else:
            start = float(anchor[world, j])
            if k > 0:
                start = active_targets[world, k - 1, j]
            end = active_targets[world, k, j]
            alpha = float(rel - k * stride + 1) / float(stride)
            if interpolation == INTERP_LINEAR:
                value = start + alpha * (end - start)
                velocity = (end - start) / float(stride)
            else:
                # Tangents in units per stride.
                before = float(anchor[world, j])
                if k > 1:
                    before = active_targets[world, k - 2, j]
                start_tangent = float(anchor_rate[world, j])
                if k > 0:
                    start_tangent = 0.5 * (end - before)
                end_tangent = float(0.0)
                if k + 1 < n:
                    end_tangent = 0.5 * (active_targets[world, k + 1, j] - start)
                a2 = alpha * alpha
                a3 = a2 * alpha
                value = (
                    (2.0 * a3 - 3.0 * a2 + 1.0) * start
                    + (a3 - 2.0 * a2 + alpha) * start_tangent
                    + (-2.0 * a3 + 3.0 * a2) * end
                    + (a3 - a2) * end_tangent
                )
                velocity = (
                    (6.0 * a2 - 6.0 * alpha) * start
                    + (3.0 * a2 - 4.0 * alpha + 1.0) * start_tangent
                    + (-6.0 * a2 + 6.0 * alpha) * end
                    + (3.0 * a2 - 2.0 * alpha) * end_tangent
                ) / float(stride)
        rate[world, j] = velocity
        command[world, j] = value

    for j in range(6):
        ctrl[world, arm_actuator_ids[j]] = wp.clamp(command[world, j], arm_ctrl_low[j], arm_ctrl_high[j])
    gripper = wp.clamp(command[world, 6], 0.0, 1.0)
    for i in range(gripper_actuator_count):
        ctrl[world, gripper_actuator_ids[i]] = 255.0 * gripper


@wp.kernel
def record_samples(
    tick: wp.array(dtype=int),
    alive: wp.array(dtype=int),
    schedule: wp.array2d[int],
    cursor: wp.array(dtype=int),
    count: wp.array(dtype=int),
    qpos: wp.array2d[float],
    qvel: wp.array2d[float],
    command: wp.array2d[float],
    mocap_pos: wp.array2d[wp.vec3],
    mocap_quat: wp.array2d[wp.quat],
    out_tick: wp.array2d[int],
    out_qpos: wp.array3d[float],
    out_qvel: wp.array3d[float],
    out_command: wp.array3d[float],
    out_mocap_pos: wp.array3d[wp.vec3],
    out_mocap_quat: wp.array3d[wp.quat],
):
    """Snapshot the state of every world whose next scheduled capture is at or before `tick`."""
    world = wp.tid()
    if alive[world] == 0:
        return
    t = tick[0]
    capacity = out_tick.shape[1]
    while cursor[world] < schedule.shape[1] and schedule[world, cursor[world]] <= t:
        slot = count[world]
        if slot < capacity:
            out_tick[world, slot] = t
            for i in range(qpos.shape[1]):
                out_qpos[world, slot, i] = qpos[world, i]
            for i in range(qvel.shape[1]):
                out_qvel[world, slot, i] = qvel[world, i]
            for i in range(7):
                out_command[world, slot, i] = command[world, i]
            for i in range(mocap_pos.shape[1]):
                out_mocap_pos[world, slot, i] = mocap_pos[world, i]
                out_mocap_quat[world, slot, i] = mocap_quat[world, i]
        count[world] = slot + 1
        cursor[world] = cursor[world] + 1


@wp.kernel
def cartesian_chunk_to_joint(
    start: wp.array2d[float],
    targets: wp.array3d[float],
    lengths: wp.array(dtype=int),
    limits: wp.array2d[float],
    workspace_low: wp.vec3,
    workspace_high: wp.vec3,
    pinch_to_attach_pos: wp.vec3,
    pinch_to_attach_rot: wp.mat33,
    joint_targets: wp.array3d[float],
    no_solution: wp.array2d[int],
):
    """Map absolute pinch poses (x, y, z, yaw, gripper) to joint targets with the analytic IK.

    Each target's IK branch is the one nearest the previous target's solution, starting from `start` (the joint target
    the arm is last commanded to reach). Unreachable targets keep the previous solution and set `no_solution`.
    """
    world = wp.tid()
    reference, low, high = vec6(), vec6(), vec6()
    for j in range(6):
        reference[j] = start[world, j]
        low[j] = limits[j, 0]
        high[j] = limits[j, 1]
    for k in range(lengths[world]):
        pos = _clamp_vec3(
            wp.vec3(targets[world, k, 0], targets[world, k, 1], targets[world, k, 2]), workspace_low, workspace_high
        )
        attach_pos, attach_rot = _attach_pose(pos, targets[world, k, 3], pinch_to_attach_pos, pinch_to_attach_rot)
        solution, failed = solve_ik(attach_pos, attach_rot, reference, low, high)
        no_solution[world, k] = failed
        if failed == 0:
            reference = solution
        for j in range(6):
            joint_targets[world, k, j] = reference[j]
        joint_targets[world, k, 6] = targets[world, k, 4]
