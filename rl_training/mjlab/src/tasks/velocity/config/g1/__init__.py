from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import (
  unitree_g1_flat_env_cfg,
  unitree_g1_rough_env_cfg,
  unitree_g1_stand_1b_env_cfg,
  unitree_g1_stand_1c_env_cfg,
  unitree_g1_stand_only_env_cfg,
)
from .rl_cfg import (
  unitree_g1_ppo_runner_cfg,
  unitree_g1_stand_1b_ppo_runner_cfg,
  unitree_g1_stand_1c_ppo_runner_cfg,
  unitree_g1_stand_only_ppo_runner_cfg,
)

register_mjlab_task(
  task_id="Unitree-G1-Rough",
  env_cfg=unitree_g1_rough_env_cfg(),
  play_env_cfg=unitree_g1_rough_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-Flat",
  env_cfg=unitree_g1_flat_env_cfg(),
  play_env_cfg=unitree_g1_flat_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-Stand-Only",
  env_cfg=unitree_g1_stand_only_env_cfg(),
  play_env_cfg=unitree_g1_stand_only_env_cfg(play=True),
  rl_cfg=unitree_g1_stand_only_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-Stand-1b",
  env_cfg=unitree_g1_stand_1b_env_cfg(),
  play_env_cfg=unitree_g1_stand_1b_env_cfg(play=True),
  rl_cfg=unitree_g1_stand_1b_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-Stand-1c",
  env_cfg=unitree_g1_stand_1c_env_cfg(),
  play_env_cfg=unitree_g1_stand_1c_env_cfg(play=True),
  rl_cfg=unitree_g1_stand_1c_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
