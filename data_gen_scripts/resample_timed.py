"""Draw irregular sensor streams, rendered frames, and delayed action-chunk labels from a dense timed recording.

The input is a wave saved by `generate_timed.py --dense`. For each episode, sensor timing (rate, jitter, drift, stalls,
dropouts, latency) is drawn anew, camera frames are rendered at their exact capture ticks from the recorded states,
and each policy query gets a chunk label: the dense joint command over the chunk, starting after a sampled delay.
Running it again with another seed gives other timing from the same physics.

Output: one .npz per episode with '<sensor>/<field>' (capture_time, arrival_time, qpos, qvel, command, and pixels for
cameras), 'query/<field>' (time, delay, targets), and the episode's 'success' and 'end_time'.
"""

import pathlib

import numpy as np
from absl import app, flags

import ocbench
from ocbench.mjwarp.timing import SensorSpec, StateRenderer, chunk_labels, resample

FLAGS = flags.FLAGS

flags.DEFINE_string('env_name', 'block-lite-double-task1-v0', 'Environment the recording came from.')
flags.DEFINE_string('dense_path', 'data/timed/wave0000.npz', 'Dense recording.')
flags.DEFINE_string('save_dir', 'data/timed_resampled', 'Output directory.')
flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_integer('num_episodes', 4, 'Number of episodes to resample (from the start of the wave).')
flags.DEFINE_float('physics_timestep', 0.001, 'Physics tick of the recording (s).')
flags.DEFINE_float('proprio_rate', 500.0, 'Proprioception rate (Hz).')
flags.DEFINE_float('proprio_jitter', 0.0002, 'Proprioception capture jitter std (s).')
flags.DEFINE_float('proprio_latency', 0.002, 'Proprioception latency (s).')
flags.DEFINE_list('cameras', ['front'], 'Cameras to render.')
flags.DEFINE_list('camera_rate', ['30'], 'Camera rate (Hz), or low,high.')
flags.DEFINE_float('camera_jitter', 0.002, 'Camera capture jitter std (s).')
flags.DEFINE_float('camera_drift', 0.005, 'Camera clock-rate error std (relative).')
flags.DEFINE_list('camera_latency', ['0.02', '0.06'], 'Camera latency (s), or low,high.')
flags.DEFINE_float('camera_dropout', 0.02, 'Camera dropout start probability.')
flags.DEFINE_float('camera_dropout_burst', 1.5, 'Mean frames lost per camera dropout.')
flags.DEFINE_float('camera_stall_prob', 0.02, 'Camera stall probability per frame.')
flags.DEFINE_list('camera_stall_time', ['0.005', '0.03'], 'Camera stall time (s), or low,high.')
flags.DEFINE_integer('width', 64, 'Camera image width.')
flags.DEFINE_integer('height', 64, 'Camera image height.')
flags.DEFINE_float('query_period', 0.1, 'Policy query period (s).')
flags.DEFINE_list('delay', ['0.03', '0.1'], 'Action delay (s), or low,high sampled per query.')
flags.DEFINE_float('stride', 0.02, 'Time (s) between chunk targets.')
flags.DEFINE_integer('chunk_len', 8, 'Targets per chunk label.')


def _range(values):
    values = [float(v) for v in values]
    return values[0] if len(values) == 1 else tuple(values)


def main(_):
    rng = np.random.default_rng(FLAGS.seed)
    dense = np.load(FLAGS.dense_path)
    dt = FLAGS.physics_timestep
    sensors = dict(proprio=SensorSpec(FLAGS.proprio_rate, jitter=FLAGS.proprio_jitter, latency=FLAGS.proprio_latency))
    for camera in FLAGS.cameras:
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

    renderers = {}
    if FLAGS.cameras:
        family, _, env_kwargs, _ = ocbench.parse_env_spec(FLAGS.env_name)
        env_kwargs = dict(env_kwargs, physics_timestep=dt, width=FLAGS.width, height=FLAGS.height)
        env = ocbench.mjwarp.make_env(family, dict(env_kwargs, renderer='mjwarp', render_shadows=False), 1)
        env.reset(seed=0)
        renderers = {camera: StateRenderer(env, camera) for camera in FLAGS.cameras}

    task_keys = [k.removeprefix('window/') for k in dense.files if k.startswith('window/') and k != 'window/time']
    save_dir = pathlib.Path(FLAGS.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    for world in range(FLAGS.num_episodes):
        mask = dense['state/world'] == world
        times = dense['state/capture_time'][mask]
        state = {key: dense[f'state/{key}'][mask] for key in ('qpos', 'qvel', 'command')}
        out = dict(success=dense['episode/success'][world], end_time=dense['episode/end_time'][world])
        for name, (index, capture, arrival) in resample(times, sensors, dt, rng).items():
            out.update({f'{name}/capture_time': capture, f'{name}/arrival_time': arrival})
            out.update({f'{name}/{key}': value[index] for key, value in state.items()})
            if name in renderers:
                # Mocap poses and task state in effect during the window that contains each capture.
                window = np.searchsorted(dense['window/time'][:, world], capture, side='left') - 1
                task = {key: dense[f'window/{key}'][window, world] for key in task_keys}
                mocap_pos, mocap_quat = task.pop('mocap_pos'), task.pop('mocap_quat')
                out[f'{name}/pixels'] = renderers[name].render(state['qpos'][index], mocap_pos, mocap_quat, task)
        query = np.arange(FLAGS.query_period, times[-1], FLAGS.query_period)
        delay = np.atleast_1d(_range(FLAGS.delay))
        delay = rng.uniform(delay[0], delay[-1], len(query))
        out['query/time'] = query
        out['query/delay'] = delay
        out['query/targets'] = chunk_labels(times, state['command'], query, delay, FLAGS.stride, FLAGS.chunk_len)
        path = save_dir / f'episode{world:05d}.npz'
        np.savez_compressed(path, **out)
        counts = ', '.join(f'{name}: {len(out[f"{name}/capture_time"])}' for name in sensors)
        print(f'{path}: {counts}, queries: {len(query)}')


if __name__ == '__main__':
    app.run(main)
