"""Mesh-authoritative simulation with a synchronized Gaussian-only RGB renderer.

Physics, navigation, depth and semantic sensors stay in the mesh simulator.
A separate scene graph contains only Gaussians, so mesh surfaces cannot occlude RGB.
"""

from __future__ import annotations

import numpy as np


def attach_gaussian_rgb(simulator, config, asset):
    import habitat_sim as hs
    import magnum as mn

    gaussian_config = hs.SimulatorConfiguration()
    gaussian_config.scene_id = "NONE"
    gaussian_config.gpu_device_id = config.sim_cfg.gpu_device_id
    gaussian_config.enable_physics = False
    agents = []
    for agent_config in config.agents:
        agent = hs.agent.AgentConfiguration()
        # Native specs are not pickleable. They are read-only configuration here;
        # each simulator creates its own sensor nodes from these same specs.
        agent.sensor_specifications = [
            spec
            for spec in agent_config.sensor_specifications
            if spec.sensor_type == hs.SensorType.COLOR
        ]
        agents.append(agent)
    if not any(agent.sensor_specifications for agent in agents):
        raise ValueError("Gaussian RGB requires at least one color sensor")
    companion = hs.Simulator(hs.Configuration(gaussian_config, agents))
    try:
        helper = hs.RenderInstanceHelper(companion, use_xyzw_orientations=False)
        helper.add_instance(
            asset_filepath=str(asset), semantic_id=0, scale=mn.Vector3(1)
        )
        helper.set_world_poses(
            np.zeros((1, 3), dtype=np.float32),
            np.array([[1, 0, 0, 0]], dtype=np.float32),
        )
    except BaseException:
        companion.close()
        raise
    simulator.gaussian_rgb_simulator = companion
    simulator.gaussian_rgb_helper = helper
    simulator.sensor_sources = {
        "rgb": "gaussian",
        "depth": "mesh",
        "collision": "mesh",
        "navigation": "navmesh",
    }
    return companion


def synchronize_rgb(mesh, companion, agent_ids):
    """Copy absolute sensor poses too: panorama/look actions rotate sensor nodes."""
    ids = [agent_ids] if isinstance(agent_ids, int) else agent_ids
    for agent_id in ids:
        state = mesh.get_agent(agent_id).get_state()
        color_ids = {
            spec.uuid
            for spec in companion.config.agents[agent_id].sensor_specifications
        }
        state.sensor_states = {
            key: value for key, value in state.sensor_states.items() if key in color_ids
        }
        companion.get_agent(agent_id).set_state(state, infer_sensor_states=False)
    return companion.get_sensor_observations(agent_ids=agent_ids)
