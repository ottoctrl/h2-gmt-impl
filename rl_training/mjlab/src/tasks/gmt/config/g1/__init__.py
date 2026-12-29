from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import (
  unitree_g1_gmt_current_mlp_env_cfg,
  unitree_g1_gmt_env_cfg,
  unitree_g1_gmt_flat_history_large_mlp_reward_v2_2_env_cfg,
  unitree_g1_gmt_history_gru_env_cfg,
  unitree_g1_gmt_history_tcn_reward_v2_1_env_cfg,
  unitree_g1_gmt_history_tcn_reward_v2_2_env_cfg,
  unitree_g1_gmt_history_tcn_reward_v2_3_env_cfg,
  unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_env_cfg,
  unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_v2_env_cfg,
  unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_v3_env_cfg,
  unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_v4_env_cfg,
  unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_v5_env_cfg,
  unitree_g1_gmt_history_tcn_reward_v2_2_zero_vdes_env_cfg,
  unitree_g1_gmt_history_tcn_reward_v2_env_cfg,
  unitree_g1_gmt_history_tcn_v2_env_cfg,
  unitree_g1_gmt_rgmt_reward_v2_2_clean200_zero_vdes_env_cfg,
  unitree_g1_gmt_rgmt_reward_v2_2_env_cfg,
)
from .rl_cfg import (
  unitree_g1_gmt_current_mlp_ppo_runner_cfg,
  unitree_g1_gmt_direct_dagger_runner_cfg,
  unitree_g1_gmt_flat_stack_mlp_ppo_runner_cfg,
  unitree_g1_gmt_flat_history_large_mlp_reward_v2_2_ppo_runner_cfg,
  unitree_g1_gmt_flow_dagger_runner_cfg,
  unitree_g1_gmt_flow_dagger_leg_anchor_runner_cfg,
  unitree_g1_gmt_history_gru_clean_ppo_runner_cfg,
  unitree_g1_gmt_history_gru_ppo_runner_cfg,
  unitree_g1_gmt_history_tcn_ppo_runner_cfg,
  unitree_g1_gmt_history_tcn_reward_v2_1_ppo_runner_cfg,
  unitree_g1_gmt_history_tcn_reward_v2_2_ppo_runner_cfg,
  unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_ppo_runner_cfg,
  unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_v2_ppo_runner_cfg,
  unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_v3_ppo_runner_cfg,
  unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_v4_ppo_runner_cfg,
  unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_v5_ppo_runner_cfg,
  unitree_g1_gmt_history_tcn_reward_v2_2_zero_vdes_ppo_runner_cfg,
  unitree_g1_gmt_history_tcn_reward_v2_ppo_runner_cfg,
  unitree_g1_gmt_history_tcn_v2_ppo_runner_cfg,
  unitree_g1_gmt_ppo_runner_cfg,
  unitree_g1_gmt_reference_attention_ppo_runner_cfg,
  unitree_g1_gmt_rgmt_reward_v2_2_clean200_zero_vdes_ppo_runner_cfg,
  unitree_g1_gmt_rgmt_reward_v2_2_ppo_runner_cfg,
)

register_mjlab_task(
  task_id="Unitree-G1-GMT",
  env_cfg=unitree_g1_gmt_env_cfg(),
  play_env_cfg=unitree_g1_gmt_env_cfg(play=True),
  rl_cfg=unitree_g1_gmt_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-GMT-Current-MLP",
  env_cfg=unitree_g1_gmt_current_mlp_env_cfg(),
  play_env_cfg=unitree_g1_gmt_current_mlp_env_cfg(play=True),
  rl_cfg=unitree_g1_gmt_current_mlp_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-GMT-Flat-Stack-MLP",
  env_cfg=unitree_g1_gmt_env_cfg(),
  play_env_cfg=unitree_g1_gmt_env_cfg(play=True),
  rl_cfg=unitree_g1_gmt_flat_stack_mlp_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-GMT-Flow-DAgger",
  env_cfg=unitree_g1_gmt_env_cfg(),
  play_env_cfg=unitree_g1_gmt_env_cfg(play=True),
  rl_cfg=unitree_g1_gmt_flow_dagger_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-GMT-Flow-DAgger-Leg-Anchor",
  env_cfg=unitree_g1_gmt_env_cfg(),
  play_env_cfg=unitree_g1_gmt_env_cfg(play=True),
  rl_cfg=unitree_g1_gmt_flow_dagger_leg_anchor_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-GMT-Direct-DAgger",
  env_cfg=unitree_g1_gmt_env_cfg(),
  play_env_cfg=unitree_g1_gmt_env_cfg(play=True),
  rl_cfg=unitree_g1_gmt_direct_dagger_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-GMT-History-GRU",
  env_cfg=unitree_g1_gmt_history_gru_env_cfg(),
  play_env_cfg=unitree_g1_gmt_history_gru_env_cfg(play=True),
  rl_cfg=unitree_g1_gmt_history_gru_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-GMT-History-GRU-Clean",
  env_cfg=unitree_g1_gmt_history_gru_env_cfg(),
  play_env_cfg=unitree_g1_gmt_history_gru_env_cfg(play=True),
  rl_cfg=unitree_g1_gmt_history_gru_clean_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-GMT-Reference-Attention",
  env_cfg=unitree_g1_gmt_history_gru_env_cfg(),
  play_env_cfg=unitree_g1_gmt_history_gru_env_cfg(play=True),
  rl_cfg=unitree_g1_gmt_reference_attention_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-GMT-RGMT-Reward-V2-2",
  env_cfg=unitree_g1_gmt_rgmt_reward_v2_2_env_cfg(),
  play_env_cfg=unitree_g1_gmt_rgmt_reward_v2_2_env_cfg(
    play=True
  ),
  rl_cfg=unitree_g1_gmt_rgmt_reward_v2_2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-GMT-RGMT-Reward-V2-2-Clean200-Zero-Vdes",
  env_cfg=unitree_g1_gmt_rgmt_reward_v2_2_clean200_zero_vdes_env_cfg(),
  play_env_cfg=(
    unitree_g1_gmt_rgmt_reward_v2_2_clean200_zero_vdes_env_cfg(play=True)
  ),
  rl_cfg=(
    unitree_g1_gmt_rgmt_reward_v2_2_clean200_zero_vdes_ppo_runner_cfg()
  ),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-GMT-History-TCN",
  env_cfg=unitree_g1_gmt_history_gru_env_cfg(),
  play_env_cfg=unitree_g1_gmt_history_gru_env_cfg(play=True),
  rl_cfg=unitree_g1_gmt_history_tcn_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-GMT-History-TCN-Reward-V2",
  env_cfg=unitree_g1_gmt_history_tcn_reward_v2_env_cfg(),
  play_env_cfg=unitree_g1_gmt_history_tcn_reward_v2_env_cfg(play=True),
  rl_cfg=unitree_g1_gmt_history_tcn_reward_v2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-GMT-History-TCN-Reward-V2-1",
  env_cfg=unitree_g1_gmt_history_tcn_reward_v2_1_env_cfg(),
  play_env_cfg=unitree_g1_gmt_history_tcn_reward_v2_1_env_cfg(play=True),
  rl_cfg=unitree_g1_gmt_history_tcn_reward_v2_1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-GMT-History-TCN-Reward-V2-2",
  env_cfg=unitree_g1_gmt_history_tcn_reward_v2_2_env_cfg(),
  play_env_cfg=unitree_g1_gmt_history_tcn_reward_v2_2_env_cfg(play=True),
  rl_cfg=unitree_g1_gmt_history_tcn_reward_v2_2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-GMT-History-TCN-Reward-V2-3",
  env_cfg=unitree_g1_gmt_history_tcn_reward_v2_3_env_cfg(),
  play_env_cfg=unitree_g1_gmt_history_tcn_reward_v2_3_env_cfg(play=True),
  rl_cfg=unitree_g1_gmt_history_tcn_reward_v2_2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-GMT-History-TCN-Reward-V2-2-Estimator-DR",
  env_cfg=unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_env_cfg(),
  play_env_cfg=unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_env_cfg(
    play=True
  ),
  rl_cfg=unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-GMT-History-TCN-Reward-V2-2-Estimator-DR-V2",
  env_cfg=unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_v2_env_cfg(),
  play_env_cfg=unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_v2_env_cfg(
    play=True
  ),
  rl_cfg=unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_v2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-GMT-History-TCN-Reward-V2-2-Estimator-DR-V3",
  env_cfg=unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_v3_env_cfg(),
  play_env_cfg=unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_v3_env_cfg(
    play=True
  ),
  rl_cfg=unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_v3_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-GMT-History-TCN-Reward-V2-2-Estimator-DR-V4",
  env_cfg=unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_v4_env_cfg(),
  play_env_cfg=unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_v4_env_cfg(
    play=True
  ),
  rl_cfg=unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_v4_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-GMT-History-TCN-Reward-V2-2-Estimator-DR-V5",
  env_cfg=unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_v5_env_cfg(),
  play_env_cfg=unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_v5_env_cfg(
    play=True
  ),
  rl_cfg=unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_v5_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-GMT-History-TCN-Reward-V2-2-Zero-Vdes",
  env_cfg=unitree_g1_gmt_history_tcn_reward_v2_2_zero_vdes_env_cfg(),
  play_env_cfg=unitree_g1_gmt_history_tcn_reward_v2_2_zero_vdes_env_cfg(
    play=True
  ),
  rl_cfg=unitree_g1_gmt_history_tcn_reward_v2_2_zero_vdes_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-GMT-Flat-History-Large-MLP-Reward-V2-2",
  env_cfg=unitree_g1_gmt_flat_history_large_mlp_reward_v2_2_env_cfg(),
  play_env_cfg=unitree_g1_gmt_flat_history_large_mlp_reward_v2_2_env_cfg(
    play=True
  ),
  rl_cfg=unitree_g1_gmt_flat_history_large_mlp_reward_v2_2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-GMT-History-TCN-V2",
  env_cfg=unitree_g1_gmt_history_tcn_v2_env_cfg(),
  play_env_cfg=unitree_g1_gmt_history_tcn_v2_env_cfg(play=True),
  rl_cfg=unitree_g1_gmt_history_tcn_v2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
