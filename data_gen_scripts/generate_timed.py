"""Collect oracle episodes with irregular-time sensing and delayed chunked control (see ocbench.mjwarp.timing).

Each wave runs one episode in each of `nworld` worlds. The oracle reads the true state every `--query_period` seconds
and commands a chunk of absolute joint targets that takes effect after a sampled delay. Every sensor sample is saved
with its exact capture and arrival times; an episode's samples end when it succeeds or times out (samples captured
before then are kept even if they would arrive later).

With --dense, the only stream is 'state': the full physics state and the interpolated joint command at every tick,
with no latency or drops. Mocap poses and task state (e.g., button states), which change only between windows, are
saved per window as 'window/<field>' (time is (windows, nworld) episode time). Irregular sensor streams, rendered
frames, and delayed action-chunk labels can then be drawn from it with ocbench.mjwarp.timing.resample,
StateRenderer, and chunk_labels.

Output: one .npz per wave with keys '<sensor>/<field>' (world, capture_time, arrival_time, qpos, qvel, command, and
pixels for cameras), 'chunk/<field>' (world, issue_time, start_time, targets), and 'episode/<field>' (world,
reset_seed, success, end_time). Times are seconds since the episode start.
"""

import pathlib

import numpy as np
from absl import app, flags

import ocbench
from ocbench.mjwarp.timing import ControlSpec, SensorSpec, TimedMjWarpEnv

FLAGS = flags.FLAGS

flags.DEFINE_string('env_name', 'block-lite-double-task1-v0', 'MJWarp environment name.')
flags.DEFINE_string('save_dir', 'data/timed', 'Output directory.')
flags.DEFINE_bool('dense', False, 'Record the physics state every tick instead of irregular sensor streams.')
flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_integer('nworld', 256, 'Parallel episodes per wave.')
flags.DEFINE_integer('num_waves', 1, 'Number of waves.')
flags.DEFINE_float('physics_timestep', 0.001, 'Physics tick (s): the time resolution of all sensors and control.')
flags.DEFINE_float('episode_time', None, 'Episode time limit (s); defaults to the environment step limit.')
flags.DEFINE_float('query_period', None, 'Oracle query period (s); defaults to the environment control timestep.')
flags.DEFINE_float('proprio_rate', 500.0, 'Proprioception rate (Hz).')
flags.DEFINE_float('proprio_jitter', 0.0002, 'Proprioception capture jitter std (s).')
flags.DEFINE_float('proprio_latency', 0.002, 'Proprioception latency (s).')
flags.DEFINE_float('proprio_dropout', 0.0, 'Proprioception dropout start probability.')
flags.DEFINE_float('proprio_stall_prob', 0.0, 'Proprioception stall probability per sample.')
flags.DEFINE_list('proprio_stall_time', ['0.002', '0.01'], 'Proprioception stall time (s), or low,high.')
flags.DEFINE_list('cameras', ['front'], 'Camera sensors (MuJoCo camera names); empty for state only.')
flags.DEFINE_list('camera_rate', ['30'], 'Camera rate (Hz), or low,high sampled per world and episode.')
flags.DEFINE_float('camera_jitter', 0.002, 'Camera capture jitter std (s).')
flags.DEFINE_float('camera_drift', 0.005, 'Camera clock-rate error std (relative).')
flags.DEFINE_list('camera_latency', ['0.02', '0.06'], 'Camera latency (s), or low,high sampled per world and episode.')
flags.DEFINE_float('camera_dropout', 0.02, 'Camera frame dropout start probability.')
flags.DEFINE_float('camera_dropout_burst', 1.5, 'Mean frames lost per camera dropout.')
flags.DEFINE_float('camera_stall_prob', 0.02, 'Camera stall probability per frame.')
flags.DEFINE_list('camera_stall_time', ['0.005', '0.03'], 'Camera stall time (s), or low,high.')
flags.DEFINE_integer('width', 64, 'Camera image width.')
flags.DEFINE_integer('height', 64, 'Camera image height.')
flags.DEFINE_bool('shadows', False, 'Render shadows.')
flags.DEFINE_float('stride', 0.02, 'Time (s) between targets in a chunk.')
flags.DEFINE_list('delay', ['0.03', '0.1'], 'Control delay (s), or low,high sampled per world and chunk.')
flags.DEFINE_enum('interpolation', 'linear', ['linear', 'hold', 'cubic'], 'Command interpolation between targets.')


def _range(values):
    values = [float(v) for v in values]
    return values[0] if len(values) == 1 else tuple(values)


def _make_controller(family, env, seeds, max_steps):
    from ocbench.mjwarp.controllers import block, bowling, chamber, hanoi, switch

    controllers = dict(
        block=block.BlockMjWarpController,
        bowling=bowling.BowlingMjWarpController,
        chamber=chamber.ChamberMjWarpController,
        hanoi=hanoi.HanoiMjWarpController,
        switch=switch.SwitchMjWarpController,
    )
    return controllers[family](env, seed=seeds, max_steps=max_steps)


def _oracle_targets(env, controller):
    """The oracle's next absolute joint target, as the original OCBench collector would command it."""
    action = env.ee_target_arrays_to_joint_actions_gpu(*controller.make_targets()).numpy()
    action = np.clip(action, -1.0, 1.0) * env.cpu_env._joint_action_delta
    qpos = env.data.qpos.numpy()
    arm = np.clip(qpos[:, env._arm_qpos_ids] + action[:, :6], env._arm_ctrlrange[:, 0], env._arm_ctrlrange[:, 1])
    gripper = np.clip(qpos[:, env._gripper_opening_joint_id] / 0.8 + action[:, 6], 0.0, 1.0)
    return np.concatenate([arm, gripper[:, None]], axis=1).astype(np.float32)


def collect_wave(wave, rng):
    family, backend, env_kwargs, max_steps = ocbench.parse_env_spec(FLAGS.env_name)
    if backend != 'mjwarp':
        raise ValueError('Timed collection requires an MJWarp environment; omit `-cpu-`.')
    env_kwargs = dict(env_kwargs, ob_type='states', physics_timestep=FLAGS.physics_timestep, renderer='mjwarp')
    env_kwargs.update(width=FLAGS.width, height=FLAGS.height, render_shadows=FLAGS.shadows)
    env = ocbench.mjwarp.make_env(family, env_kwargs, FLAGS.nworld)
    control_timestep = env.cpu_env.control_timestep()
    query_period = FLAGS.query_period or control_timestep
    episode_time = FLAGS.episode_time or max_steps * control_timestep

    sensors = dict(
        proprio=SensorSpec(
            rate_hz=FLAGS.proprio_rate,
            jitter=FLAGS.proprio_jitter,
            latency=FLAGS.proprio_latency,
            dropout=FLAGS.proprio_dropout,
            stall_prob=FLAGS.proprio_stall_prob,
            stall_time=_range(FLAGS.proprio_stall_time),
        )
    )
    if FLAGS.dense:
        sensors = dict(state=SensorSpec(rate_hz=1.0 / FLAGS.physics_timestep))
    for camera in [] if FLAGS.dense else FLAGS.cameras:
        sensors[camera] = SensorSpec(
            rate_hz=_range(FLAGS.camera_rate),
            jitter=FLAGS.camera_jitter,
            clock_drift=FLAGS.camera_drift,
            latency=_range(FLAGS.camera_latency),
            dropout=FLAGS.camera_dropout,
            dropout_burst=FLAGS.camera_dropout_burst,
            stall_prob=FLAGS.camera_stall_prob,
            stall_time=_range(FLAGS.camera_stall_time),
            camera=camera,
        )
    chunk_len = int(round(query_period / FLAGS.stride))
    if chunk_len < 1:
        raise ValueError('The query period must be at least one stride.')
    control = ControlSpec(
        stride=FLAGS.stride, max_chunk_len=chunk_len, delay=_range(FLAGS.delay), interpolation=FLAGS.interpolation
    )
    timed = TimedMjWarpEnv(
        env,
        sensors,
        control,
        window=query_period,
        max_episode_time=episode_time,
        record_windows=FLAGS.dense,
        seed=int(rng.integers(2**31)),
    )
    reset_seeds = rng.integers(2**32, size=FLAGS.nworld, dtype=np.uint32)
    timed.reset(seeds=reset_seeds)
    controller = _make_controller(family, env, rng.integers(2**32, size=FLAGS.nworld, dtype=np.uint32), 10**9)
    controller.reset()

    logs = {name: [] for name in sensors}
    chunks = []
    end_time = np.full(FLAGS.nworld, episode_time)
    success = np.zeros(FLAGS.nworld, dtype=bool)
    for _ in range(int(round(episode_time / query_period))):
        running = ~success
        target = _oracle_targets(env, controller)
        command = timed._gpu['command'].numpy()
        # Equally strided targets that reach the oracle's target at the end of the chunk.
        fraction = np.arange(1, chunk_len + 1, dtype=np.float32)[None, :, None] / chunk_len
        targets = command[:, None] + fraction * (target - command)[:, None]
        world = np.flatnonzero(running)
        issue_time = timed.episode_time(world)
        start_time = timed.submit(targets[world], world_ids=world)
        chunks.append(dict(world=world, issue_time=issue_time, start_time=start_time, targets=targets[world]))
        events = timed.advance(query_period)
        for name in sensors:
            if events[name] is not None:
                logs[name].append(events[name])
        solved = np.flatnonzero(events['success'] & running)
        end_time[solved] = timed.episode_time(solved)
        success[solved] = True
        if len(solved):
            timed.pause_worlds(solved)
        if success.all():
            break
    events = timed.flush()
    for name in sensors:
        if events[name] is not None:
            logs[name].append(events[name])

    out = {}
    for name, parts in logs.items():
        if not parts:
            continue
        events = {key: np.concatenate([p[key] for p in parts]) for key in parts[0] if key != 'episode'}
        keep = events['capture_time'] <= end_time[events['world']]
        out.update({f'{name}/{key}': value[keep] for key, value in events.items()})
    if FLAGS.dense:
        out.pop('state/arrival_time')
        log = timed.window_log
        out['window/time'] = np.stack([(w['tick'] - w['start_tick']) * timed.dt for w in log])
        for key in log[0]:
            if key not in ('tick', 'start_tick'):
                out[f'window/{key}'] = np.stack([w[key] for w in log])
    for key in ('world', 'issue_time', 'start_time', 'targets'):
        out[f'chunk/{key}'] = np.concatenate([c[key] for c in chunks])
    out['episode/world'] = np.arange(FLAGS.nworld)
    out['episode/reset_seed'] = reset_seeds
    out['episode/success'] = success
    out['episode/end_time'] = end_time
    return out


def main(_):
    rng = np.random.default_rng(FLAGS.seed)
    save_dir = pathlib.Path(FLAGS.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    for wave in range(FLAGS.num_waves):
        out = collect_wave(wave, rng)
        path = save_dir / f'wave{wave:04d}.npz'
        np.savez_compressed(path, **out)
        cams = ', '.join(f'{c}: {len(out.get(f"{c}/world", []))} frames' for c in FLAGS.cameras)
        if FLAGS.dense:
            cams = f'state: {len(out["state/world"])} ticks, {path.stat().st_size / 1e6:.0f} MB'
        print(
            f'{path}: success {out["episode/success"].mean():.3f}, '
            f'proprio: {len(out.get("proprio/world", []))} samples, {cams}, chunks: {len(out["chunk/world"])}'
        )


if __name__ == '__main__':
    app.run(main)
