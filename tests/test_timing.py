import numpy as np
import pytest

import ocbench
from ocbench.mjwarp.timing import ControlSpec, SensorSpec, TimedMjWarpEnv, _Sensor

wp = pytest.importorskip('warp')


def test_schedule_statistics():
    rng = np.random.default_rng(0)
    spec = SensorSpec(rate_hz=30.0, jitter=0.002, latency=(0.02, 0.06), latency_jitter=0.003, dropout=0.1)
    sensor = _Sensor('cam', spec, nworld=200, horizon=20.0, window_ticks=20, dt=0.001)
    for world in range(200):
        sensor.draw(world, start_tick=1000, horizon_ticks=20000, dt=0.001, rng=rng)
    valid = sensor.capture < np.iinfo(np.int32).max
    for world in range(200):
        ticks = sensor.capture[world, valid[world]]
        assert ticks[0] >= 1001 and ticks[-1] < 21000
        assert np.all(np.diff(ticks) > 0)
    intervals = np.concatenate([np.diff(sensor.capture[w, valid[w]]) for w in range(200)]) * 1e-3
    kept = valid.sum() / (valid.sum() + sensor.dropped.sum())
    assert abs(kept - 0.9) < 0.01
    # Dropouts double some intervals; the most common interval stays at the nominal period.
    assert abs(np.median(intervals) - 1 / 30) < 0.002
    latency = (sensor.arrival - sensor.capture)[valid] * 1e-3
    assert latency.min() >= 0.0 and 0.035 < latency.mean() < 0.045
    # Each world keeps its own phase.
    assert len(np.unique(sensor.capture[:, 0])) > 20


@pytest.fixture(scope='module')
def cuda():
    wp.init()
    if not wp.is_cuda_available():
        pytest.skip('CUDA device unavailable')


def _make(env_name='block-double-task1-v0', sensors=None, control=ControlSpec(), **kwargs):
    env = ocbench.make(env_name, nworld=8, physics_timestep=0.001, **kwargs)
    sensors = sensors or {'proprio': SensorSpec(rate_hz=1000.0)}
    timed = TimedMjWarpEnv(env, sensors=sensors, control=control, max_episode_time=5.0, render_batch=8, seed=0)
    return env, timed


def _stream(events, world):
    mask = events['world'] == world
    return {key: value[mask] for key, value in events.items() if key != 'success'}


def test_delayed_chunk_execution(cuda):
    env, timed = _make(control=ControlSpec(stride=0.01, delay=0.025))
    timed.reset(seed=0)
    qpos = env.data.qpos.numpy()[:, env._arm_qpos_ids]
    gripper = env.data.qpos.numpy()[:, env._gripper_opening_joint_id] / 0.8
    targets = np.concatenate([qpos, gripper[:, None]], axis=1)[:, None].repeat(3, axis=1)
    targets[:, :, 0] += [0.01, 0.02, 0.03]
    start = timed.submit(targets)
    np.testing.assert_allclose(start, 0.025)
    events = _stream(timed.advance(0.1)['proprio'], 0)
    # Every tick is recorded with its exact time and no latency.
    np.testing.assert_allclose(events['capture_time'], np.arange(1, 101) * 1e-3, atol=1e-9)
    np.testing.assert_allclose(events['arrival_time'], events['capture_time'])
    command = events['command'][:, 0] - qpos[0, 0]
    t = events['capture_time']
    # Held until the chunk takes effect at 25 ms, then target k is reached 10 ms after target k - 1.
    np.testing.assert_allclose(command[t <= 0.025], 0.0, atol=1e-6)
    for time, value in ((0.035, 0.01), (0.03, 0.005), (0.045, 0.02), (0.055, 0.03), (0.1, 0.03)):
        np.testing.assert_allclose(command[np.argmin(np.abs(t - time))], value, atol=1e-6)


def test_snapshots_and_frames_match_state(cuda):
    sensors = {
        'proprio': SensorSpec(rate_hz=1000.0),
        'front': SensorSpec(rate_hz=40.0, jitter=0.003, latency=0.01, camera='front'),
    }
    env, timed = _make('visual-block-double-task1-v0', sensors=sensors, renderer='mjwarp', render_shadows=False)
    timed.reset(seed=0)
    qpos = env.data.qpos.numpy()[:, env._arm_qpos_ids]
    targets = np.concatenate([qpos + 0.3, np.ones((8, 1))], axis=1)[:, None]
    timed.submit(targets.astype(np.float32))
    proprio, front = [], []
    for _ in range(10):
        events = timed.advance(0.02)
        proprio.append(events['proprio'])
        if events['front'] is not None:
            front.append(events['front'])
    proprio = {key: np.concatenate([e[key] for e in proprio]) for key in proprio[0]}
    front = {key: np.concatenate([e[key] for e in front]) for key in front[0]}
    assert len(front['world']) > 8 * 5
    np.testing.assert_allclose(front['arrival_time'] - front['capture_time'], 0.01, atol=1e-9)
    # A camera snapshot is the physics state at its capture tick.
    for world, time, snapshot in zip(front['world'], front['capture_time'], front['qpos']):
        match = (proprio['world'] == world) & np.isclose(proprio['capture_time'], time)
        np.testing.assert_array_equal(proprio['qpos'][match][0], snapshot)
    # Its frame matches the environment's renderer at that state.
    sample = np.argmax(front['capture_time'])
    world = front['world'][sample]
    state = env.data.qpos.numpy()
    state[world] = front['qpos'][sample]
    env.data.qpos.assign(state)
    expected = env.get_pixel_observation([world])[0]
    if env.cpu_env._pixel_cameras is not None:
        expected = expected[list(env.cpu_env._pixel_cameras).index('front')]
    np.testing.assert_allclose(front['pixels'][sample].astype(int), expected.astype(int), atol=1)


def test_cartesian_targets_hold_pose(cuda):
    env, timed = _make(control=ControlSpec(target_space='cartesian', delay=0.0))
    timed.reset(seed=0)
    arrays = env._get_arrays()
    pinch = arrays['site_xpos'][:, env._pinch_site_id]
    yaw = env._site_yaw(arrays['site_xmat'])
    gripper = arrays['qpos'][:, env._gripper_opening_joint_id] / 0.8
    targets = np.concatenate([pinch, yaw, gripper[:, None]], axis=1)[:, None]
    timed.submit(targets.astype(np.float32))
    assert not timed.ik_no_solution.numpy().any()
    events = _stream(timed.advance(0.04)['proprio'], 0)
    np.testing.assert_allclose(events['command'][-1, :6], arrays['qpos'][0, env._arm_qpos_ids], atol=1e-3)


def test_reset_worlds_restarts_episode_clock(cuda):
    _, timed = _make(sensors={'proprio': SensorSpec(rate_hz=100.0, latency=0.05)})
    timed.reset(seed=0)
    timed.advance(0.1)
    timed.reset_worlds([2], seeds=[7])
    events = timed.advance(0.06)['proprio']
    world2 = _stream(events, 2)
    # Samples captured before the reset are dropped, and the new episode's clock starts at zero.
    assert np.all(world2['episode'] == 2)
    assert np.all(world2['capture_time'] <= 0.01 + 1e-9)
    assert np.all(_stream(events, 0)['capture_time'] > 0.05)
    np.testing.assert_allclose(timed.episode_time([0, 2]), [0.16, 0.06])


def test_chunks_longer_delay_than_query_period(cuda):
    env, timed = _make(control=ControlSpec(stride=0.01, delay=0.05))
    timed.reset(seed=0)
    qpos = env.data.qpos.numpy()[:, env._arm_qpos_ids]
    gripper = env.data.qpos.numpy()[:, env._gripper_opening_joint_id] / 0.8
    base = np.concatenate([qpos, gripper[:, None]], axis=1)[:, None].astype(np.float32)
    commands, times = [], []
    for i in range(10):
        targets = base.copy()
        targets[:, :, 0] += 0.01 * (i + 1)
        timed.submit(targets)
        events = _stream(timed.advance(0.02)['proprio'], 0)
        commands.append(events['command'][:, 0] - qpos[0, 0])
        times.append(events['capture_time'])
    command, t = np.concatenate(commands), np.concatenate(times)
    # Chunk i is submitted at 20i ms and takes effect at 20i + 50 ms, reaching its target one stride later.
    for i in range(7):
        np.testing.assert_allclose(command[np.argmin(np.abs(t - (0.02 * i + 0.06)))], 0.01 * (i + 1), atol=1e-6)


def test_newer_chunk_supersedes_older_pending_chunk(cuda):
    env, timed = _make(control=ControlSpec(stride=0.01))
    timed.reset(seed=0)
    qpos = env.data.qpos.numpy()[:, env._arm_qpos_ids]
    gripper = env.data.qpos.numpy()[:, env._gripper_opening_joint_id] / 0.8
    base = np.concatenate([qpos, gripper[:, None]], axis=1)[:, None].astype(np.float32)
    old, new = base.copy(), base.copy()
    old[:, :, 0] += 0.05
    new[:, :, 0] += 0.02
    timed.submit(old, delay=0.06)
    timed.advance(0.02)
    timed.submit(new, delay=0.01)
    events = _stream(timed.advance(0.08)['proprio'], 0)
    command = events['command'][:, 0] - qpos[0, 0]
    # The newer chunk takes effect at 30 ms; the older one, due at 60 ms, never does.
    np.testing.assert_allclose(command[-1], 0.02, atol=1e-6)
    np.testing.assert_allclose(np.max(command), 0.02, atol=1e-6)


def test_switch_buttons_toggle(cuda):
    from ocbench.mjwarp.controllers.switch import SwitchMjWarpController

    env, timed = _make('switch-3x3-task1-v0', control=ControlSpec(stride=0.02, max_chunk_len=1))
    timed.reset(seed=0)
    controller = SwitchMjWarpController(env, seed=0, max_steps=10**6)
    controller.reset()
    initial = env._gpu_button_states.numpy().copy()
    for _ in range(300):
        action = env.ee_target_arrays_to_joint_actions_gpu(*controller.make_targets()).numpy()
        action = np.clip(action, -1.0, 1.0) * env.cpu_env._joint_action_delta
        qpos = env.data.qpos.numpy()
        arm = qpos[:, env._arm_qpos_ids] + action[:, :6]
        gripper = np.clip(qpos[:, env._gripper_opening_joint_id] / 0.8 + action[:, 6], 0.0, 1.0)
        timed.submit(np.concatenate([arm, gripper[:, None]], axis=1)[:, None])
        timed.advance(0.02)
        if np.any(env._gpu_button_states.numpy() != initial):
            break
    assert np.any(env._gpu_button_states.numpy() != initial)


@pytest.mark.parametrize('interpolation', ['linear', 'cubic'])
def test_interpolation_passes_through_targets(cuda, interpolation):
    env, timed = _make(control=ControlSpec(stride=0.01, delay=0.0, interpolation=interpolation))
    timed.reset(seed=0)
    qpos = env.data.qpos.numpy()[:, env._arm_qpos_ids]
    gripper = env.data.qpos.numpy()[:, env._gripper_opening_joint_id] / 0.8
    base = np.concatenate([qpos, gripper[:, None]], axis=1)[:, None].astype(np.float32)
    offsets = np.array([[0.01, 0.03, 0.06, 0.08], [0.1, 0.11, 0.11, 0.1]])
    commands, times = [], []
    for chunk in offsets:
        targets = base.repeat(4, axis=1)
        targets[:, :, 0] += chunk
        timed.submit(targets)
        events = _stream(timed.advance(0.03)['proprio'], 0)
        commands.append(events['command'][:, 0] - qpos[0, 0])
        times.append(events['capture_time'])
    command, t = np.concatenate(commands), np.concatenate(times)
    for time, value in ((0.01, 0.01), (0.02, 0.03), (0.03, 0.06), (0.04, 0.1), (0.05, 0.11)):
        np.testing.assert_allclose(command[np.argmin(np.abs(t - time))], value, atol=1e-6)


def test_cubic_carries_velocity_across_chunks(cuda):
    env, timed = _make(control=ControlSpec(stride=0.01, delay=0.0, interpolation='cubic'))
    timed.reset(seed=0)
    qpos = env.data.qpos.numpy()[:, env._arm_qpos_ids]
    gripper = env.data.qpos.numpy()[:, env._gripper_opening_joint_id] / 0.8
    base = np.concatenate([qpos, gripper[:, None]], axis=1)[:, None].astype(np.float32)
    commands = []
    # A ramp at 1 rad/s split into two chunks; the second takes effect at 30 ms, when the first is at 0.03 rad.
    for chunk in ([0.01, 0.02, 0.03, 0.04], [0.04, 0.05, 0.06, 0.07]):
        targets = base.repeat(4, axis=1)
        targets[:, :, 0] += chunk
        timed.submit(targets)
        commands.append(_stream(timed.advance(0.03)['proprio'], 0)['command'][:, 0] - qpos[0, 0])
    velocity = np.diff(np.concatenate(commands)) / 1e-3
    # Constant velocity from the end of the first segment until the second chunk's last segment.
    np.testing.assert_allclose(velocity[12:48], 1.0, atol=1e-3)


def test_stalls_shift_later_captures():
    rng = np.random.default_rng(0)
    spec = SensorSpec(rate_hz=30.0, stall_prob=0.05, stall_time=0.017)
    sensor = _Sensor('cam', spec, nworld=50, horizon=20.0, window_ticks=20, dt=0.001)
    for world in range(50):
        sensor.draw(world, start_tick=0, horizon_ticks=20000, dt=0.001, rng=rng)
    intervals = np.concatenate([np.diff(row[row < np.iinfo(np.int32).max]) for row in sensor.capture])
    # Regular intervals of 33 or 34 ticks, and stalled ones of 50 or 51; the cadence resumes after a stall.
    regular, stalled = np.isin(intervals, (33, 34)), np.isin(intervals, (50, 51))
    assert np.all(regular | stalled)
    assert 0.03 < stalled.mean() < 0.07


def test_dropout_bursts():
    rng = np.random.default_rng(0)
    spec = SensorSpec(rate_hz=100.0, dropout=0.02, dropout_burst=3.0)
    sensor = _Sensor('cam', spec, nworld=50, horizon=20.0, window_ticks=20, dt=0.001)
    for world in range(50):
        sensor.draw(world, start_tick=0, horizon_ticks=20000, dt=0.001, rng=rng)
    gaps = np.concatenate([np.diff(row[row < np.iinfo(np.int32).max]) for row in sensor.capture]) // 10 - 1
    lost = gaps[gaps > 0]
    assert 2.5 < lost.mean() < 3.5
    assert lost.max() >= 6


def test_dense_recording_reproduces_live_frames(cuda):
    from ocbench.mjwarp.timing import StateRenderer

    sensors = {
        'state': SensorSpec(rate_hz=1000.0),
        'front': SensorSpec(rate_hz=30.0, jitter=0.004, latency=0.0, camera='front'),
    }
    env, timed = _make('visual-block-double-task1-v0', sensors=sensors, renderer='mjwarp', render_shadows=False)
    timed.record_windows = True
    timed.reset(seed=0)
    qpos = env.data.qpos.numpy()[:, env._arm_qpos_ids]
    timed.submit(np.concatenate([qpos + 0.3, np.ones((8, 1))], axis=1)[:, None].astype(np.float32))
    state, front = [], []
    for _ in range(5):
        events = timed.advance(0.02)
        state.append(events['state'])
        if events['front'] is not None:
            front.append(events['front'])
    state = {key: np.concatenate([e[key] for e in state]) for key in state[0]}
    front = {key: np.concatenate([e[key] for e in front]) for key in front[0]}
    # Every tick is recorded.
    assert len(state['world']) == 8 * 100
    # Rendering the dense state at a camera's capture tick reproduces the live frame.
    window = timed.window_log[-1]
    renderer = StateRenderer(env, 'front', batch=8)
    rows = [
        np.flatnonzero((state['world'] == w) & np.isclose(state['capture_time'], t))[0]
        for w, t in zip(front['world'], front['capture_time'])
    ]
    frames = renderer.render(
        state['qpos'][rows], window['mocap_pos'][front['world']], window['mocap_quat'][front['world']]
    )
    np.testing.assert_array_equal(frames, front['pixels'])


def test_resample_and_chunk_labels():
    from ocbench.mjwarp.timing import chunk_labels, resample

    times = np.arange(1, 5001) * 1e-3
    command = np.repeat(times[:, None], 7, axis=1)
    rng = np.random.default_rng(0)
    streams = resample(times, {'cam': SensorSpec(rate_hz=30.0, jitter=0.002, latency=0.04)}, 1e-3, rng)
    index, capture, arrival = streams['cam']
    np.testing.assert_allclose(times[index], capture)
    np.testing.assert_allclose(arrival - capture, 0.04, atol=1e-9)
    assert abs(len(index) - 150) <= 2
    labels = chunk_labels(times, command, np.array([1.0, 4.99]), np.array([0.05, 0.05]), 0.02, 3)
    np.testing.assert_allclose(labels[0, :, 0], [1.07, 1.09, 1.11])
    np.testing.assert_allclose(labels[1, :, 0], 5.0)
