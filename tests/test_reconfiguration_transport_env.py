from pathlib import Path

import mujoco
import numpy as np
import pytest

from magbotsim import PlatformStation
from magbotsim.envs_without_rl_api.magbots import reconfiguration_transport_env as transport_env_module
from magbotsim.envs_without_rl_api.magbots.reconfiguration_env import ReconfigurationEnv
from magbotsim.envs_without_rl_api.magbots.reconfiguration_transport_env import ReconfigurationTransportEnv

# Tests of the reconfiguration transport env: two movers pick up the 6D-Platform MagBot from the station and transport products from
# the supply rack to the bin (both at the bottom long side). The product is respawned in the supply rack after each delivery. The
# scripted transport task (pickup and transport cycles) is tested in the MagBotSim_Solutions repository.

NUM_CYCLES = 20
INITIAL_MOVER_XY_POS = np.array([[0.130, 0.100], [0.860, 0.100]])  # [m]
COLLISION_KEYS = {
    'mover_collision',
    'wall_collision',
    'station_proxy_collision',
    'rail_rod_collision',
    'station_pin_collision',
    'rotation_violation',
}
PRODUCT_KEYS = {'product_delivered', 'product_dropped'}


@pytest.fixture
def env() -> ReconfigurationTransportEnv:
    env = ReconfigurationTransportEnv(initial_mover_xy_pos=INITIAL_MOVER_XY_POS, render_mode=None)
    yield env
    env.close()


def initial_poses(env: ReconfigurationTransportEnv) -> np.ndarray:
    """Return the set poses of the movers at their start positions (numpy array of shape (num_movers, 6))."""
    poses = np.zeros((env.num_movers, 6))
    poses[:, :2] = env.mover_start_xy_pos
    poses[:, 2] = env.initial_mover_z_pos
    return poses


def hold(env: ReconfigurationTransportEnv, duration: float) -> list[dict[str, bool]]:
    """Hold the movers at their start positions for the given duration [s] and return the info dicts of all steps."""
    return [
        env.step(mover_setposes=initial_poses(env), num_cycles=NUM_CYCLES) for _ in range(int(duration / (env.cycle_time * NUM_CYCLES)))
    ]


def set_product_pos(env: ReconfigurationTransportEnv, pos: np.ndarray) -> None:
    """Teleport the product to a position (at rest, no rotation)."""
    env.data.qpos[env.product_qpos_adr : env.product_qpos_adr + 7] = np.concatenate([pos, [1.0, 0.0, 0.0, 0.0]])
    env.data.qvel[env.product_qvel_adr : env.product_qvel_adr + 6] = 0.0
    mujoco.mj_forward(env.model, env.data)


def test_scene(env: ReconfigurationTransportEnv) -> None:
    assert env.num_movers == 2
    assert env.num_connections == 2
    # same station as in the reconfiguration env (center of the top edge of the table)
    assert len(env.stations) == 1 and isinstance(env.stations[0], PlatformStation)
    assert np.allclose(env.stations[0].pos, [0.48, 0.72, ReconfigurationEnv.DEFAULT_STATION_Z])
    assert np.isclose(env.stations[0].yaw, ReconfigurationEnv.DEFAULT_STATION_YAW)
    reconfiguration_env = ReconfigurationEnv(magbot_types=('sixD_platform',), render_mode=None)
    assert np.allclose(env.station_mover_poses, reconfiguration_env.station_mover_poses)
    reconfiguration_env.close()
    # the MagBot is parked in the station, the movers are free at their start positions
    assert (env.connection_station_indices == 0).all() and (env.connection_mover_indices == -1).all()
    assert np.allclose(env.get_mover_qpos(mover_names=env.mover_names)[:, :2], INITIAL_MOVER_XY_POS)
    # the product is in the supply rack
    assert np.allclose(env.get_product_qpos()[:3], env.product_supply_pos)
    assert not env.is_product_in_bin() and not env.is_product_dropped()
    assert env.num_delivered_products == 0 and env.num_dropped_products == 0


def test_no_collision_after_reset(env: ReconfigurationTransportEnv) -> None:
    info = env.step(mover_setposes=initial_poses(env), num_cycles=NUM_CYCLES)
    assert set(info.keys()) == COLLISION_KEYS | PRODUCT_KEYS
    assert all(value is False for value in info.values())


def test_product_rests_in_supply(env: ReconfigurationTransportEnv) -> None:
    infos = hold(env, duration=1.0)
    assert not any(info[key] for info in infos for key in COLLISION_KEYS | PRODUCT_KEYS)
    assert np.allclose(env.get_product_qpos()[:3], env.product_supply_pos, atol=0.001)


def test_product_delivered_and_respawned(env: ReconfigurationTransportEnv) -> None:
    # the product falls into the center of the bin (center of the bin bottom: (0.1, -0.074) in the bin body frame)
    c, s = np.cos(env.bin_pose[3]), np.sin(env.bin_pose[3])
    bin_center = env.bin_pose[:2] + np.array([[c, -s], [s, c]]) @ np.array([0.1, -0.074])
    set_product_pos(env, np.array([*bin_center, env.bin_pose[2] + 0.05]))
    assert env.is_product_in_bin() and not env.is_product_dropped()
    infos = hold(env, duration=1.0)
    assert sum(info['product_delivered'] for info in infos) == 1
    assert not any(info['product_dropped'] for info in infos)
    assert env.num_delivered_products == 1 and env.num_dropped_products == 0
    # respawned in the supply rack
    assert np.allclose(env.get_product_qpos()[:3], env.product_supply_pos, atol=0.001)


def test_product_dropped_and_respawned(env: ReconfigurationTransportEnv) -> None:
    # the product falls on the table (free space between the movers)
    set_product_pos(env, np.array([0.48, 0.30, 0.05]))
    assert env.is_product_dropped()
    infos = hold(env, duration=1.0)
    assert sum(info['product_dropped'] for info in infos) == 1
    assert not any(info['product_delivered'] for info in infos)
    assert env.num_delivered_products == 0 and env.num_dropped_products == 1
    assert np.allclose(env.get_product_qpos()[:3], env.product_supply_pos, atol=0.001)
    # the counters are reset with the scene
    env.reset_scene(mover_start_xy_pos=INITIAL_MOVER_XY_POS)
    assert env.num_dropped_products == 0


def assert_bin_platform_pose_at_rotation_point(env: ReconfigurationTransportEnv) -> None:
    """Assert that mover a (connection 1) is at a rotation point if the platform is tilted at the bin."""
    dump = env.bin_platform_pose.copy()
    dump[3] = env.DUMP_PLATFORM_A_ROT
    mover_poses = env.get_mover_poses_from_magbot_setpose(magbot_setposes=dump.reshape((1, 6)))
    yaw_change = np.angle(np.exp(1j * (mover_poses[1, 5] - env.station_mover_poses[0, 1, 5])))
    assert abs(yaw_change) > np.deg2rad(10.0)
    qpos = np.zeros((1, 7))
    qpos[0, :2] = mover_poses[1, :2]
    assert env.full_rotation_possible(qpos=qpos)[0]


def test_bin_platform_pose_at_rotation_point(env: ReconfigurationTransportEnv) -> None:
    # tilting the platform rotates mover a (connection 1) by more than the max. yaw deviation, i.e. mover a must be at a rotation point
    assert_bin_platform_pose_at_rotation_point(env)


def test_task_geometry_of_default_layout(env: ReconfigurationTransportEnv) -> None:
    # the default layout (4x3 tiles) results in the positions of the 6D-Platform application example
    z = env.FRAME_Z_OFFSET
    assert np.allclose(env.supply_rack_pose, [0.66518, 0.0055, 0.03 + z, np.pi])
    assert np.allclose(env.product_supply_pos, [0.61019, 0.0673, 0.22752 + z])
    assert np.allclose(env.bin_pose, [0.22041, -0.0555, -0.037 + z, 0.0])
    assert np.allclose(env.supply_approach_platform_pose, [0.56133, 0.36, 0.205 + z, 0.0, 0.0, 0.0])
    assert np.allclose(env.supply_platform_pose, [0.61019, 0.133, 0.205 + z, 0.0, 0.0, 0.0])
    assert np.isclose(env.retract_platform_y, 0.222)
    assert np.allclose(env.bin_platform_pose, [0.32041, 0.12, env.PICK_PLATFORM_Z, 0.0, 0.0, 0.0])


@pytest.mark.parametrize(
    ('layout_tiles', 'tile_params'),
    [(np.ones((5, 4)), None), (np.ones((8, 6)), {'size': np.array([0.06, 0.06, 0.0176])})],
    ids=['5x4_tiles', 'small_tiles'],
)
def test_task_geometry_depends_on_layout(layout_tiles: np.ndarray, tile_params: dict | None) -> None:
    env = ReconfigurationTransportEnv(layout_tiles=layout_tiles, tile_params=tile_params, seed=0, render_mode=None)
    (x_min, y_min), (x_max, y_max) = env.table_xy_limits
    # station at the center of the top edge
    assert np.allclose(env.stations[0].pos[:2], [0.5 * (x_min + x_max), y_max])
    # supply rack at the bottom edge with a fixed distance to the right edge, product in the supply rack
    assert np.allclose(env.supply_rack_pose[:2], [x_max, y_min] + env.SUPPLY_RACK_XY_OFFSET)
    assert np.allclose(env.get_product_qpos()[:3], env.product_supply_pos)
    assert np.isclose(env.supply_approach_platform_pose[1], 0.5 * (y_min + y_max))
    # bin centered below the platform at the bin, mover a at a rotation point
    assert np.isclose(env.bin_pose[0], env.bin_platform_pose[0] + env.BIN_XY_OFFSET[0])
    assert np.isclose(env.bin_pose[1], y_min + env.BIN_XY_OFFSET[1])
    assert_bin_platform_pose_at_rotation_point(env)
    # the movers can start without collision and the product rests in the supply rack
    infos = hold(env, duration=0.5)
    assert not any(info[key] for info in infos for key in COLLISION_KEYS | PRODUCT_KEYS)
    env.close()


def test_random_mover_start_positions() -> None:
    env = ReconfigurationTransportEnv(seed=1, randomize_magbot_station_pos=True, render_mode=None)
    for seed in range(20):
        env.reset_scene(rng=np.random.default_rng(seed))
        assert env.mover_start_xy_pos.shape == (env.num_movers, 2)
        assert not env.check_wall_collision(mover_names=env.mover_names, c_size=env.c_size).any()
        assert not env.check_mover_collision(mover_names=env.mover_names, c_size=env.c_size)
        assert not env.check_station_proxy_collision()
        assert np.abs(env.magbot_station_x_offsets).max() <= env.magbot_station_randomization_x_range
    env.close()


def test_invalid_initial_mover_xy_pos() -> None:
    with pytest.raises(AssertionError):
        ReconfigurationTransportEnv(initial_mover_xy_pos=np.zeros((3, 2)), render_mode=None)


def test_model_xml_saved_next_to_script(env: ReconfigurationTransportEnv) -> None:
    path = env.model_xml_path
    assert path == Path(transport_env_module.__file__).resolve().with_name('reconfiguration_transport_env.xml')
    assert path.read_text() == env.model_xml_str
    # the saved file is a standalone model (absolute asset paths) and equals the model of the environment
    model = mujoco.MjModel.from_xml_path(str(path))
    assert (model.nbody, model.njnt, model.neq, model.nu) == (env.model.nbody, env.model.njnt, env.model.neq, env.model.nu)
