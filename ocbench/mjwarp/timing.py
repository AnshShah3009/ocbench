"""Irregular-time sensing and delayed, chunked position control for MJWarp manipulation environments.

`TimedMjWarpEnv` advances physics one tick (the physics timestep, e.g. 1 ms) at a time. Each sensor has its own rate,
capture-time jitter, delivery latency, and dropout, drawn independently per world, so every sample carries the exact
tick at which its state was captured and the tick at which a policy may see it. Captures happen inside the CUDA-graphed
physics loop: each one snapshots the world's state, and camera frames are rendered afterwards from these snapshots in
fixed-size batches. Images and proprioception therefore match the physics state at the capture tick exactly.

The policy commands equally strided absolute position targets in chunks. A chunk takes effect after a delay (e.g.,
inference latency); until then the world keeps executing its previous chunk.

Example:
    env = ocbench.make('visual-block-double-task1-v0', nworld=256, physics_timestep=0.001)
    timed = TimedMjWarpEnv(
        env,
        sensors={
            'proprio': SensorSpec(rate_hz=500.0, jitter=0.0002, latency=0.002),
            'front': SensorSpec(rate_hz=30.0, jitter=0.002, latency=(0.02, 0.06), dropout=0.02, camera='front'),
        },
        control=ControlSpec(target_space='joint', stride=0.02, delay=(0.03, 0.1)),
    )
    events = timed.reset(seed=0)
    while ...:
        events = timed.advance(0.1)  # Samples delivered by now, with capture and arrival times.
        timed.submit(policy(events))  # (nworld, chunk_len, 7) joint targets, starting after the sampled delay.
"""

from __future__ import annotations

import dataclasses
from typing import Optional, Union

import numpy as np

from ocbench.mjwarp import timing_kernels

Range = Union[float, tuple]
_NEVER = np.iinfo(np.int32).max
_INTERPOLATION = dict(
    hold=timing_kernels.INTERP_HOLD, linear=timing_kernels.INTERP_LINEAR, cubic=timing_kernels.INTERP_CUBIC
)


@dataclasses.dataclass(frozen=True)
class SensorSpec:
    """Timing of one sensor stream.

    Ranges (low, high) are sampled uniformly per world and episode; floats are fixed.

    Attributes:
        rate_hz: Nominal sampling rate.
        jitter: Standard deviation (s) of each capture time around the nominal grid, truncated at 0.45 periods.
        clock_drift: Standard deviation of the per-episode relative error of the sensor clock rate.
        latency: Mean delay (s) between capture and delivery to the policy.
        latency_jitter: Standard deviation (s) of each sample's latency around the mean (latency stays >= 0).
        dropout: Probability that a dropout starts at a sample; dropped samples are never captured or delivered.
        dropout_burst: Mean number of consecutive samples lost per dropout (geometric); 1 drops single samples.
        stall_prob: Probability that a capture is late by `stall_time` (e.g., a bus or driver hiccup). Later captures
            shift by the same amount, so the sensor resumes its rate from the new phase (e.g., 33, 33, 50, 33 ms).
        stall_time: Extra delay (s) of a stalled capture; a range is sampled per stall.
        camera: MuJoCo camera name. None records proprioception (qpos, qvel, and the joint command) only.
    """

    rate_hz: Range
    jitter: float = 0.0
    clock_drift: float = 0.0
    latency: Range = 0.0
    latency_jitter: float = 0.0
    dropout: float = 0.0
    dropout_burst: float = 1.0
    stall_prob: float = 0.0
    stall_time: Range = 0.0
    camera: Optional[str] = None


@dataclasses.dataclass(frozen=True)
class ControlSpec:
    """Chunked position control.

    Attributes:
        target_space: 'joint' for (6 arm joint positions, gripper opening in [0, 1]) targets, or 'cartesian' for
            absolute pinch poses (x, y, z, yaw, gripper opening), mapped to joints with the analytic UR5e IK.
        stride: Time (s) between consecutive targets of a chunk; a multiple of the physics timestep.
        max_chunk_len: Maximum number of targets per chunk.
        delay: Delay (s) between submitting a chunk and its first tick; a range is sampled per world and submission.
        interpolation: 'linear' moves to each target over one stride; 'hold' applies each target for one stride; 'cubic'
            follows a C1 Catmull-Rom spline through the targets, starting at the current command velocity and ending at
            rest.
    """

    target_space: str = 'joint'
    stride: float = 0.02
    max_chunk_len: int = 16
    delay: Range = 0.0
    interpolation: str = 'linear'


def _sample(value, rng, size):
    if isinstance(value, (tuple, list)):
        return rng.uniform(value[0], value[1], size)
    return np.full(size, float(value))


def _bursts(rng, n, start_prob, mean_length):
    """Mask of samples lost in bursts that start with `start_prob` and have geometric lengths."""
    if start_prob <= 0.0:
        return np.zeros(n, dtype=bool)
    index = np.arange(n)
    starts = rng.random(n) < start_prob
    lengths = rng.geometric(1.0 / max(mean_length, 1.0), n)
    end = np.where(starts, index + lengths, 0)
    return np.maximum.accumulate(end) > index


def _upper(value):
    return float(max(value)) if isinstance(value, (tuple, list)) else float(value)


def _ticks(seconds, dt):
    ticks = np.rint(np.asarray(seconds) / dt).astype(np.int64)
    if not np.allclose(ticks * dt, seconds, rtol=0.0, atol=1e-9):
        raise ValueError(f'{seconds} s is not a multiple of the physics timestep {dt} s.')
    return ticks


class _Sensor:
    def __init__(self, name, spec, nworld, horizon, window_ticks, dt):
        self.name = name
        self.spec = spec
        max_rate = _upper(spec.rate_hz) * (1.0 + 5.0 * spec.clock_drift)
        self.length = int(np.ceil(horizon * max_rate)) + 4
        self.capacity = int(np.ceil(window_ticks * dt * max_rate)) + 2
        self.capture = np.full((nworld, self.length), _NEVER, dtype=np.int32)
        self.arrival = np.full((nworld, self.length), _NEVER, dtype=np.int32)
        self.cursor = np.zeros(nworld, dtype=np.int64)
        self.dropped = np.zeros(nworld, dtype=np.int64)
        self.queue = []

    def draw(self, world, start_tick, horizon_ticks, dt, rng):
        spec = self.spec
        rate = _sample(spec.rate_hz, rng, 1)[0]
        period = (1.0 + spec.clock_drift * rng.standard_normal()) / rate
        n = int(horizon_ticks * dt / period) + 2
        jitter = np.clip(spec.jitter * rng.standard_normal(n), -0.45 * period, 0.45 * period)
        times = rng.uniform(0.0, period) + period * np.arange(n) + jitter
        if spec.stall_prob > 0.0:
            stalls = np.where(rng.random(n) < spec.stall_prob, _sample(spec.stall_time, rng, n), 0.0)
            times += np.cumsum(stalls)
        ticks = start_tick + 1 + np.floor(np.maximum(times, 0.0) / dt + 1e-6).astype(np.int64)
        ticks = ticks[ticks < start_tick + horizon_ticks]
        drawn = len(ticks)
        ticks = np.unique(ticks)  # Draws that round to the same tick count as dropped.
        latency = _sample(spec.latency, rng, 1)[0] + spec.latency_jitter * rng.standard_normal(len(ticks))
        arrival = ticks + np.rint(np.maximum(latency, 0.0) / dt).astype(np.int64)
        keep = ~_bursts(rng, len(ticks), spec.dropout, spec.dropout_burst)
        ticks, arrival = ticks[keep][: self.length], arrival[keep][: self.length]
        self.capture[world] = _NEVER
        self.arrival[world] = _NEVER
        self.capture[world, : len(ticks)] = ticks
        self.arrival[world, : len(ticks)] = np.minimum(arrival, _NEVER)
        self.cursor[world] = 0
        self.dropped[world] = drawn - len(ticks)


class TimedMjWarpEnv:
    """Multi-rate, jittered, delayed sensing and delayed chunked control on top of a `ManipulationMjWarpEnv`.

    Time advances in windows of `window` seconds (one CUDA graph launch each); policies query and submit between
    windows. Task logic that the environment runs once per control step (e.g., Switch and Chamber button states) runs
    once per window. Times returned to the caller are seconds since the start of each world's episode.
    """

    def __init__(
        self,
        env,
        sensors: dict,
        control: ControlSpec = ControlSpec(),
        window: Optional[float] = None,
        max_episode_time: float = 60.0,
        render_batch: int = 128,
        pending_slots: int = 8,
        record_windows: bool = False,
        seed: Optional[int] = None,
    ):
        from ocbench.mjwarp.envs.manipulation import ManipulationMjWarpEnv

        if not isinstance(env, ManipulationMjWarpEnv):
            raise TypeError('TimedMjWarpEnv requires an OCBench MJWarp manipulation environment.')
        if control.target_space not in ('joint', 'cartesian'):
            raise ValueError(f'Unsupported target space: {control.target_space}.')
        if control.interpolation not in ('linear', 'hold', 'cubic'):
            raise ValueError(f'Unsupported interpolation: {control.interpolation}.')
        self.env = env
        self.control = control
        self.dt = float(env.cpu_env.physics_timestep())
        self.stride_ticks = int(_ticks(control.stride, self.dt))
        self.window_ticks = int(_ticks(control.stride if window is None else window, self.dt))
        self.horizon_ticks = int(_ticks(max_episode_time, self.dt))
        if self.stride_ticks < 1 or self.window_ticks < 1 or control.max_chunk_len < 1:
            raise ValueError('The stride, window, and maximum chunk length must be positive.')
        self.render_batch = int(render_batch)
        self.pending_slots = int(pending_slots)
        self.rng = np.random.default_rng(seed)
        nworld = env.nworld
        self.sensors = {
            name: _Sensor(name, spec, nworld, max_episode_time, self.window_ticks, self.dt)
            for name, spec in sensors.items()
        }
        self.tick = 0
        self.start_tick = np.zeros(nworld, dtype=np.int64)
        self.episode = np.zeros(nworld, dtype=np.int64)
        self.success = np.zeros(nworld, dtype=bool)
        self.overwritten_chunks = 0  # Pending chunks discarded because all pending slots of a world were in use.
        self._seq = np.zeros(nworld, dtype=np.int64)
        self._last_target = np.zeros((nworld, 7), dtype=np.float32)
        self._task_arrays = None
        # With record_windows, the mocap poses and task state in effect during each window (they change only
        # between windows), so dense state samples can be rendered later with `StateRenderer`.
        self.record_windows = record_windows
        self.window_log = []
        self._gpu = None
        self._graph = None
        self._graph_ready = False
        self._render = {}

    @property
    def nworld(self):
        return self.env.nworld

    @property
    def target_dim(self):
        return 7 if self.control.target_space == 'joint' else 5

    def episode_time(self, world_ids=None):
        ids = slice(None) if world_ids is None else np.asarray(world_ids)
        return (self.tick - self.start_tick[ids]) * self.dt

    # Buffers.

    def _ensure_buffers(self):
        env = self.env
        if self._gpu is not None and self._gpu['data'] is env._data:
            return
        env._ensure_ik_buffers()
        env._ensure_gpu_step_buffers()
        wp = env._wp
        device = env.data.qpos.device
        nworld, h = self.nworld, self.control.max_chunk_len
        nq, nv = env.cpu_env.model.nq, env.cpu_env.model.nv
        nmocap = env.data.mocap_pos.shape[1]
        gpu = dict(
            data=env._data,
            tick=wp.zeros(1, dtype=wp.int32, device=device),
            alive=wp.ones(nworld, dtype=wp.int32, device=device),
            pending_seq=wp.full((nworld, self.pending_slots), -1, dtype=wp.int32, device=device),
            pending_start=wp.zeros((nworld, self.pending_slots), dtype=wp.int32, device=device),
            pending_len=wp.zeros((nworld, self.pending_slots), dtype=wp.int32, device=device),
            pending_targets=wp.zeros((nworld, self.pending_slots, h, 7), dtype=wp.float32, device=device),
            active_seq=wp.zeros(nworld, dtype=wp.int32, device=device),
            active_start=wp.zeros(nworld, dtype=wp.int32, device=device),
            active_len=wp.zeros(nworld, dtype=wp.int32, device=device),
            active_targets=wp.zeros((nworld, h, 7), dtype=wp.float32, device=device),
            anchor=wp.zeros((nworld, 7), dtype=wp.float32, device=device),
            anchor_rate=wp.zeros((nworld, 7), dtype=wp.float32, device=device),
            command=wp.zeros((nworld, 7), dtype=wp.float32, device=device),
            rate=wp.zeros((nworld, 7), dtype=wp.float32, device=device),
            sensors={},
        )
        for name, sensor in self.sensors.items():
            cap = sensor.capacity
            gpu['sensors'][name] = dict(
                schedule=wp.zeros((nworld, sensor.length), dtype=wp.int32, device=device),
                cursor=wp.zeros(nworld, dtype=wp.int32, device=device),
                count=wp.zeros(nworld, dtype=wp.int32, device=device),
                tick=wp.zeros((nworld, cap), dtype=wp.int32, device=device),
                qpos=wp.zeros((nworld, cap, nq), dtype=wp.float32, device=device),
                qvel=wp.zeros((nworld, cap, nv), dtype=wp.float32, device=device),
                command=wp.zeros((nworld, cap, 7), dtype=wp.float32, device=device),
                mocap_pos=wp.zeros((nworld, cap, max(nmocap, 1)), dtype=wp.vec3, device=device),
                mocap_quat=wp.zeros((nworld, cap, max(nmocap, 1)), dtype=wp.quat, device=device),
            )
        self._gpu = gpu
        self._graph = None
        self._graph_ready = False

    # Episodes.

    def reset(self, seed=None, options=None, seeds=None):
        """Reset all worlds and return the samples delivered at the start (normally none)."""
        self.env.reset(seed=seed, options=options, seeds=seeds)
        self._ensure_buffers()
        self._start_episodes(np.arange(self.nworld))
        return self._deliver()

    def reset_worlds(self, world_ids, options=None, seeds=None):
        """Reset the given worlds; their undelivered samples and chunks are dropped."""
        world_ids = np.asarray(world_ids, dtype=np.int64)
        if len(world_ids) == 0:
            return
        self.env.reset_worlds(world_ids, options=options, seeds=seeds)
        self._ensure_buffers()
        self._start_episodes(world_ids)

    def _start_episodes(self, world_ids):
        gpu = self._gpu
        self.start_tick[world_ids] = self.tick
        self.episode[world_ids] += 1
        self.success[world_ids] = False
        for name, sensor in self.sensors.items():
            for world in world_ids:
                sensor.draw(world, self.tick, self.horizon_ticks, self.dt, self.rng)
            gpu['sensors'][name]['schedule'].assign(sensor.capture)
            gpu['sensors'][name]['cursor'].assign(sensor.cursor.astype(np.int32))
            sensor.queue = [_select(events, ~np.isin(events['world'], world_ids)) for events in sensor.queue]

        # Hold the measured pose until the first chunk takes effect.
        env = self.env
        qpos = env.data.qpos.numpy()
        ctrl = env.data.ctrl.numpy()
        command = gpu['command'].numpy()
        command[world_ids, :6] = qpos[world_ids][:, env._arm_qpos_ids]
        command[world_ids, 6] = np.clip(qpos[world_ids, env._gripper_opening_joint_id] / 0.8, 0.0, 1.0)
        arm = np.clip(command[world_ids, :6], env._arm_ctrlrange[:, 0], env._arm_ctrlrange[:, 1])
        ctrl[np.ix_(world_ids, env._arm_actuator_ids)] = arm
        ctrl[np.ix_(world_ids, env._gripper_actuator_ids)] = 255.0 * command[world_ids, 6:7]
        gpu['command'].assign(command)
        env.data.ctrl.assign(ctrl)
        self._last_target[world_ids] = command[world_ids]
        # Chunks submitted in an earlier episode never take effect.
        self._seq[world_ids] += 1
        for key, value in (
            ('pending_seq', -1),
            ('active_seq', self._seq[world_ids]),
            ('active_len', 0),
            ('alive', 1),
            ('rate', 0.0),
        ):
            array = gpu[key].numpy()
            array[world_ids] = value
            gpu[key].assign(array)
        gpu['tick'].fill_(self.tick)

    def pause_worlds(self, world_ids):
        """Stop commanding and sensing the given worlds until they are reset (physics keeps running)."""
        alive = self._gpu['alive'].numpy()
        alive[np.asarray(world_ids, dtype=np.int64)] = 0
        self._gpu['alive'].assign(alive)

    # Control.

    def submit(self, targets, world_ids=None, delay=None):
        """Queue a chunk of absolute targets per world; returns each chunk's start time (s, episode time).

        Args:
            targets: (n, chunk_len, 7) joint targets or (n, chunk_len, 5) Cartesian targets, per `ControlSpec`.
            world_ids: The n worlds to command (default: all).
            delay: Delay in seconds, scalar or (n,); defaults to a sample from `ControlSpec.delay`.

        Chunks wait in per-world pending slots until their start tick. When several have started, the most recently
        submitted one takes effect and supersedes the older ones, so a chunk with a long delay never interrupts a newer
        chunk that started earlier.
        """
        if self._gpu is None:
            raise ValueError('Call `reset` before submitting chunks.')
        gpu, wp = self._gpu, self.env._wp
        device = self.env.data.qpos.device
        world_ids = np.arange(self.nworld) if world_ids is None else np.asarray(world_ids, dtype=np.int64)
        targets = np.asarray(targets, dtype=np.float32)
        n, h = len(world_ids), targets.shape[1]
        if targets.shape != (n, h, self.target_dim) or not 0 < h <= self.control.max_chunk_len:
            raise ValueError(
                f'Expected targets of shape ({n}, 1..{self.control.max_chunk_len}, {self.target_dim}), '
                f'got {targets.shape}.'
            )
        if not np.all(np.isfinite(targets)):
            raise ValueError('Targets must be finite.')
        delay = _sample(self.control.delay, self.rng, n) if delay is None else np.broadcast_to(delay, (n,))
        start = self.tick + np.rint(np.maximum(delay, 0.0) / self.dt).astype(np.int64)

        if self.control.target_space == 'cartesian':
            targets = self._cartesian_to_joint(world_ids, targets)
        self._last_target[world_ids] = targets[:, -1]

        # Use a free slot (empty, or superseded by the active chunk); otherwise overwrite the oldest pending chunk.
        seq = gpu['pending_seq'].numpy()
        active_seq = gpu['active_seq'].numpy()
        pending_start = gpu['pending_start'].numpy()
        pending_len = gpu['pending_len'].numpy()
        rows = seq[world_ids]
        free = (rows < 0) | (rows <= active_seq[world_ids, None])
        slots = np.where(free.any(axis=1), free.argmax(axis=1), rows.argmin(axis=1))
        self.overwritten_chunks += int((~free.any(axis=1)).sum())
        self._seq[world_ids] += 1
        seq[world_ids, slots] = self._seq[world_ids]
        pending_start[world_ids, slots] = start
        pending_len[world_ids, slots] = h
        gpu['pending_seq'].assign(seq)
        gpu['pending_start'].assign(pending_start)
        gpu['pending_len'].assign(pending_len)
        wp.launch(
            timing_kernels.write_pending,
            dim=n,
            inputs=[
                wp.array(world_ids.astype(np.int32), dtype=wp.int32, device=device),
                wp.array(slots.astype(np.int32), dtype=wp.int32, device=device),
                wp.array(targets, dtype=wp.float32, device=device),
                gpu['pending_targets'],
            ],
            device=device,
        )
        return (start - self.start_tick[world_ids]) * self.dt

    def _cartesian_to_joint(self, world_ids, targets):
        env, wp = self.env, self.env._wp
        cpu = env.cpu_env
        device = env.data.qpos.device
        nworld, h = self.nworld, targets.shape[1]
        full = np.zeros((nworld, h, 5), dtype=np.float32)
        full[world_ids] = targets
        lengths = np.zeros(nworld, dtype=np.int32)
        lengths[world_ids] = h
        joint = wp.zeros((nworld, h, 7), dtype=wp.float32, device=device)
        self.ik_no_solution = wp.zeros((nworld, h), dtype=wp.int32, device=device)
        wp.launch(
            timing_kernels.cartesian_chunk_to_joint,
            dim=nworld,
            inputs=[
                wp.array(self._last_target[:, :6], dtype=wp.float32, device=device),
                wp.array(full, dtype=wp.float32, device=device),
                wp.array(lengths, dtype=wp.int32, device=device),
                wp.array(cpu.model.actuator_ctrlrange[cpu._arm_actuator_ids], dtype=wp.float32, device=device),
                wp.vec3(*cpu._workspace_bounds[0]),
                wp.vec3(*cpu._workspace_bounds[1]),
                wp.vec3(*cpu._T_pa.translation()),
                wp.mat33(cpu._T_pa.rotation().as_matrix()),
                joint,
                self.ik_no_solution,
            ],
            device=device,
        )
        return joint.numpy()[world_ids]

    # Simulation.

    def _launch_window(self):
        env, gpu, wp = self.env, self._gpu, self.env._wp
        device = env.data.qpos.device
        data = env.data
        for sensor in gpu['sensors'].values():
            sensor['count'].zero_()
        env._before_control_physics()
        for _ in range(self.window_ticks):
            wp.launch(
                timing_kernels.apply_chunk_control,
                dim=self.nworld,
                inputs=[
                    gpu['tick'],
                    gpu['alive'],
                    gpu['pending_seq'],
                    gpu['pending_start'],
                    gpu['pending_len'],
                    gpu['pending_targets'],
                    gpu['active_seq'],
                    gpu['active_start'],
                    gpu['active_len'],
                    gpu['active_targets'],
                    gpu['anchor'],
                    gpu['anchor_rate'],
                    gpu['command'],
                    gpu['rate'],
                    data.ctrl,
                    env._gpu_arm_actuator_ids,
                    env._gpu_gripper_actuator_ids,
                    env._gpu_arm_ctrl_low,
                    env._gpu_arm_ctrl_high,
                    len(env._gripper_actuator_ids),
                    self.stride_ticks,
                    _INTERPOLATION[self.control.interpolation],
                ],
                device=device,
            )
            env._mjw.step(env._model, data)
            wp.launch(timing_kernels.increment_tick, dim=1, inputs=[gpu['tick']], device=device)
            for sensor in gpu['sensors'].values():
                wp.launch(
                    timing_kernels.record_samples,
                    dim=self.nworld,
                    inputs=[
                        gpu['tick'],
                        gpu['alive'],
                        sensor['schedule'],
                        sensor['cursor'],
                        sensor['count'],
                        data.qpos,
                        data.qvel,
                        gpu['command'],
                        data.mocap_pos,
                        data.mocap_quat,
                        sensor['tick'],
                        sensor['qpos'],
                        sensor['qvel'],
                        sensor['command'],
                        sensor['mocap_pos'],
                        sensor['mocap_quat'],
                    ],
                    device=device,
                )
        env._mjw.rne_postconstraint(env._model, data)
        env._after_control_physics()

    def _run_window(self):
        env, wp = self.env, self.env._wp
        if self.record_windows or any(sensor.spec.camera is not None for sensor in self.sensors.values()):
            # Mocap poses and task state (e.g., button states) change only between windows.
            self._task_arrays = env._get_task_arrays()
        if self.record_windows:
            self.window_log.append(
                dict(
                    tick=self.tick,
                    start_tick=self.start_tick.copy(),
                    mocap_pos=env.data.mocap_pos.numpy(),
                    mocap_quat=env.data.mocap_quat.numpy(),
                    **self._task_arrays,
                )
            )
        if self._graph is not None:
            wp.capture_launch(self._graph)
        elif env._use_cuda_graph and self._graph_ready:
            with wp.ScopedCapture() as capture:
                self._launch_window()
            self._graph = capture.graph
            wp.capture_launch(self._graph)
        else:
            self._launch_window()
            self._graph_ready = True
        self.tick += self.window_ticks

    def advance(self, duration):
        """Simulate `duration` seconds (a multiple of the window) and return the samples delivered since the last call.

        Returns:
            Dict from sensor name to a dict of arrays over delivered samples: world, episode, capture_time and
            arrival_time (s, episode time), qpos, qvel, command (the 7-d joint command at the capture tick), and pixels
            (uint8, H x W x 3) for cameras. Also 'success': (nworld,) bool, whether each world's task is solved now.
        """
        if self._gpu is None:
            raise ValueError('Call `reset` before advancing.')
        windows = _ticks(duration, self.dt) // self.window_ticks
        if windows * self.window_ticks != _ticks(duration, self.dt):
            raise ValueError(f'Duration {duration} s is not a multiple of the window {self.window_ticks * self.dt} s.')
        for _ in range(int(windows)):
            self._run_window()
            self._collect()
        self.env.compute_success_gpu()
        self.success = self.env._gpu_success.numpy().astype(bool)
        return self._deliver()

    def _collect(self):
        env = self.env
        env._wp.synchronize()
        for name, sensor in self.sensors.items():
            buffers = self._gpu['sensors'][name]
            count = buffers['count'].numpy().astype(np.int64)
            if np.any(count > sensor.capacity):
                raise RuntimeError(f'Sensor {name} captured more samples per window than its capacity.')
            if not np.any(count):
                continue
            world, slot = np.nonzero(np.arange(sensor.capacity)[None] < count[:, None])
            index = sensor.cursor[world] + slot
            sensor.cursor += count
            events = dict(
                world=world,
                episode=self.episode[world].copy(),
                capture_tick=buffers['tick'].numpy()[world, slot].astype(np.int64),
                arrival_tick=sensor.arrival[world, index].astype(np.int64),
                qpos=buffers['qpos'].numpy()[world, slot],
                qvel=buffers['qvel'].numpy()[world, slot],
                command=buffers['command'].numpy()[world, slot],
            )
            if sensor.spec.camera is not None:
                mocap = (buffers['mocap_pos'].numpy()[world, slot], buffers['mocap_quat'].numpy()[world, slot])
                camera = sensor.spec.camera
                if camera not in self._render:
                    self._render[camera] = StateRenderer(env, camera, self.render_batch)
                task = {key: value[world] for key, value in self._task_arrays.items()}
                events['pixels'] = self._render[camera].render(events['qpos'], *mocap, task)
            sensor.queue.append(events)

    def flush(self):
        """Return all captured samples that have not been delivered yet, regardless of their arrival time."""
        return self._deliver(everything=True)

    def _deliver(self, everything=False):
        delivered = {}
        for name, sensor in self.sensors.items():
            events = _concat(sensor.queue)
            if events is None:
                delivered[name] = None
                continue
            ready = (events['arrival_tick'] <= self.tick) | everything
            sensor.queue = [_select(events, ~ready)] if not np.all(ready) else []
            events = _select(events, ready)
            start = self.start_tick[events['world']]
            events['capture_time'] = (events.pop('capture_tick') - start) * self.dt
            events['arrival_time'] = (events.pop('arrival_tick') - start) * self.dt
            delivered[name] = events
        delivered['success'] = self.success.copy()
        return delivered


def _concat(queue):
    queue = [events for events in queue if len(events['world'])]
    if not queue:
        return None
    return {key: np.concatenate([events[key] for events in queue]) for key in queue[0]}


def _select(events, mask):
    return {key: value[mask] for key, value in events.items()}


class StateRenderer:
    """Batch-render one camera of an MJWarp manipulation environment from recorded states.

    Rendering only needs the pose state (qpos and mocap poses) and, for environments with state-dependent colors,
    their task state (e.g., `button_states`), one row per frame.
    """

    def __init__(self, env, camera, batch=128):
        if env._data is None:
            raise ValueError('Call `reset` on the environment before rendering.')
        env._ensure_ik_buffers()
        self.env = env
        cpu = env.cpu_env
        wp = env._wp
        self.batch = int(batch)
        self.width, self.height = cpu._render_width, cpu._render_height
        self.context = env._create_render_context(self.batch, [cpu.model.camera(camera).id])
        self.data = env._mjw.make_data(cpu.model, nworld=self.batch, nconmax=env._nconmax, njmax=env._njmax)
        self.pixels = wp.empty((self.batch, self.height, self.width, 3), dtype=wp.uint8, device=env.data.qpos.device)

    def render(self, qpos, mocap_pos=None, mocap_quat=None, task_arrays=None):
        """Return (n, height, width, 3) uint8 frames for n states."""
        env, wp = self.env, self.env._wp
        device = env.data.qpos.device
        data, rc, batch = self.data, self.context, self.batch
        qpos = np.asarray(qpos, dtype=np.float32)
        geom_rgba, mat_rgba = env._render_rgba(task_arrays or {})
        nmocap = env.data.mocap_pos.shape[1]
        frames = np.empty((len(qpos), self.height, self.width, 3), dtype=np.uint8)
        for begin in range(0, len(qpos), batch):
            rows = np.arange(begin, min(begin + batch, len(qpos)))
            rows = np.concatenate([rows, np.full(batch - len(rows), rows[-1])])
            data.qpos.assign(qpos[rows])
            if nmocap > 0:
                data.mocap_pos.assign(np.asarray(mocap_pos, dtype=np.float32)[rows][:, :nmocap])
                data.mocap_quat.assign(np.asarray(mocap_quat, dtype=np.float32)[rows][:, :nmocap])
            if geom_rgba is not None:
                env._model.geom_rgba = wp.array(geom_rgba[rows].astype(np.float32), dtype=wp.vec4, device=device)
            if mat_rgba is not None:
                env._model.mat_rgba = wp.array(mat_rgba[rows].astype(np.float32), dtype=wp.vec4, device=device)
            env._mjw.kinematics(env._model, data)
            env._mjw.camlight(env._model, data)
            env._mjw.refit_bvh(env._model, data, rc)
            env._mjw.render(env._model, data, rc)
            wp.launch(
                env._ik_kernels.unpack_rgb,
                dim=(batch, 1, self.width * self.height),
                inputs=[rc.rgb_data, rc.rgb_adr],
                outputs=[self.pixels],
                device=device,
            )
            n = min(batch, len(qpos) - begin)
            frames[begin : begin + n] = self.pixels.numpy()[:n]
        return frames


def resample(times, sensors, dt, rng):
    """Draw irregular sensor streams from one densely recorded episode.

    Args:
        times: (T,) capture times (s) of the dense samples, one per physics tick.
        sensors: Dict from name to `SensorSpec` (camera names are only labels here).
        dt: Physics timestep (s).
        rng: NumPy random generator.

    Returns:
        Dict from sensor name to (index, capture_time, arrival_time): indices into the dense samples, and the times of
        the delivered samples. Arrival times may exceed the episode end.
    """
    times = np.asarray(times)
    ticks = np.rint(times / dt).astype(np.int64)
    horizon = int(ticks[-1]) + 1
    out = {}
    for name, spec in sensors.items():
        sensor = _Sensor(name, spec, 1, horizon * dt, 1, dt)
        sensor.draw(0, 0, horizon, dt, rng)
        capture = sensor.capture[0][sensor.capture[0] < _NEVER].astype(np.int64)
        arrival = sensor.arrival[0][: len(capture)].astype(np.int64)
        index = np.searchsorted(ticks, capture)
        valid = (index < len(ticks)) & (ticks[np.minimum(index, len(ticks) - 1)] == capture)
        out[name] = (index[valid], capture[valid] * dt, arrival[valid] * dt)
    return out


def chunk_labels(times, command, query_times, delay, stride, chunk_len):
    """Action-chunk labels from a dense command: the targets a chunk queried at t would hold if it took effect at t + d.

    Returns (n, chunk_len, 7) commands at t + d + (k + 1) * stride, holding the last command past the episode end.
    """
    times = np.asarray(times)
    at = np.asarray(query_times)[:, None] + np.broadcast_to(delay, len(query_times))[:, None]
    at = at + stride * np.arange(1, chunk_len + 1)[None]
    index = np.clip(np.searchsorted(times, at - 1e-9), 0, len(times) - 1)
    return np.asarray(command)[index]
