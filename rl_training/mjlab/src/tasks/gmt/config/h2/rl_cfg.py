"""PPO configurations for Unitree H2 GMT."""

from src.assets.robots import (
  H2_CONTACT_ADAPT_ACTION_SCALE,
  H2_CONTACT_ADAPT_LINEAR_ACTION_SCALE,
)
from src.tasks.gmt.config.g1.rl_cfg import (
  RslRlRgmtModelCfg,
  RslRlTemporalConvModelCfg,
  RslRlOnPolicyRunnerCfg,
  unitree_g1_gmt_history_tcn_reward_v2_2_ppo_runner_cfg,
  unitree_g1_gmt_history_tcn_reward_v2_2_zero_vdes_ppo_runner_cfg,
  unitree_g1_gmt_rgmt_reward_v2_2_ppo_runner_cfg,
)


def unitree_h2_gmt_history_tcn_reward_v2_2_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  cfg = unitree_g1_gmt_history_tcn_reward_v2_2_ppo_runner_cfg()
  cfg.experiment_name = "h2_gmt_history_tcn_v1_reward_v2_2"
  return cfg


def unitree_h2_gmt_history_tcn_reward_v2_3_original_53500_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """Resume model 53500 with its original PPO and unclipped-action contract."""
  cfg = unitree_h2_gmt_history_tcn_reward_v2_2_ppo_runner_cfg()
  cfg.clip_actions = None
  cfg.algorithm.learning_rate = 5.0625e-5
  cfg.algorithm.schedule = "adaptive"
  cfg.algorithm.entropy_coef = 0.01
  cfg.max_iterations = 100001
  cfg.save_interval = 500
  return cfg


def unitree_h2_gmt_history_tcn_official_mujoco_v1_zero_vdes_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """Fresh 100k run with the stable PPO/action contract and official plant."""
  cfg = unitree_h2_gmt_history_tcn_reward_v2_2_ppo_runner_cfg()
  cfg.experiment_name = "h2_gmt_history_tcn_official_mujoco_v1_zero_vdes"
  cfg.clip_actions = None
  cfg.max_iterations = 100001
  cfg.save_interval = 500
  return cfg


def unitree_h2_gmt_history_tcn_real_obs_v1_official_mujoco_zero_vdes_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """Fresh short-gate/100k runner for the independent 1154-D Real-Obs MDP."""
  cfg = unitree_h2_gmt_history_tcn_official_mujoco_v1_zero_vdes_ppo_runner_cfg()
  previous_actor = cfg.actor
  cfg.actor = RslRlTemporalConvModelCfg(
    hidden_dims=previous_actor.hidden_dims,
    activation=previous_actor.activation,
    obs_normalization=previous_actor.obs_normalization,
    distribution_cfg=previous_actor.distribution_cfg,
  )
  cfg.experiment_name = (
    "h2_gmt_history_tcn_real_obs_v1_official_mujoco_zero_vdes"
  )
  return cfg


def unitree_h2_gmt_history_tcn_real_obs_v1_reference_vertical_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """Paired 20k-resume treatment for reference-only vertical weighting."""
  cfg = (
    unitree_h2_gmt_history_tcn_real_obs_v1_official_mujoco_zero_vdes_ppo_runner_cfg()
  )
  cfg.experiment_name = (
    "h2_gmt_history_tcn_real_obs_v1_reference_vertical"
  )
  return cfg


def unitree_h2_gmt_mlp_response_latent_v1_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  cfg = (
    unitree_h2_gmt_history_tcn_real_obs_v1_official_mujoco_zero_vdes_ppo_runner_cfg()
  )
  cfg.experiment_name = "h2_gmt_mlp_response_latent_v1"
  return cfg


def unitree_h2_gmt_mlp_response_no_latent_v1_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  cfg = unitree_h2_gmt_mlp_response_latent_v1_ppo_runner_cfg()
  cfg.experiment_name = "h2_gmt_mlp_response_no_latent_v1"
  return cfg


def unitree_h2_gmt_mlp_response_latent_31_v1_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  cfg = unitree_h2_gmt_mlp_response_latent_v1_ppo_runner_cfg()
  cfg.actor.history_term_dims = (3, 3, 31, 31, 31)
  cfg.experiment_name = "h2_gmt_mlp_response_latent_31_v1"
  return cfg


def unitree_h2_gmt_real_obs_31_stable_v1_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  cfg = (
    unitree_h2_gmt_history_tcn_real_obs_v1_official_mujoco_zero_vdes_ppo_runner_cfg()
  )
  cfg.actor.history_term_dims = (3, 3, 31, 31, 31)
  cfg.experiment_name = "h2_gmt_real_obs_31_stable_v1"
  cfg.clip_actions = 5.0
  cfg.max_iterations = 100000
  cfg.save_interval = 500
  return cfg


def unitree_h2_gmt_real_obs_31_h2_mocap_v1_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  cfg = unitree_h2_gmt_real_obs_31_stable_v1_ppo_runner_cfg()
  cfg.experiment_name = "h2_gmt_real_obs_31_h2_mocap_v1"
  return cfg


def unitree_h2_gmt_real_obs_31_h2_mocap_matched29_v1_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  cfg = (
    unitree_h2_gmt_history_tcn_real_obs_v1_official_mujoco_zero_vdes_ppo_runner_cfg()
  )
  cfg.actor.history_term_dims = (3, 3, 31, 31, 31)
  cfg.experiment_name = "h2_gmt_real_obs_31_h2_mocap_matched29_v1"
  return cfg


def unitree_h2_gmt_real_obs_31_h2_mocap_matched29_sim2real_robust_v1_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """Continue the original model 187500 for 50k robust-training iterations."""
  cfg = unitree_h2_gmt_real_obs_31_h2_mocap_matched29_v1_ppo_runner_cfg()
  cfg.experiment_name = (
    "h2_gmt_real_obs_31_h2_mocap_matched29_sim2real_robust_v1"
  )
  cfg.save_interval = 500
  cfg.max_iterations = 237501
  return cfg


def unitree_h2_gmt_matched29_fast_recovery_v2_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """Continue robust model 231500 for 100k narrowly targeted iterations."""
  cfg = unitree_h2_gmt_real_obs_31_h2_mocap_matched29_sim2real_robust_v1_ppo_runner_cfg()
  cfg.experiment_name = "h2_gmt_matched29_fast_recovery_v2"
  cfg.save_interval = 500
  cfg.max_iterations = 331_501
  return cfg


def unitree_h2_gmt_real_obs_31_h2_mocap_matched29_identified_v1_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """Continue model 187500 for 100k iterations on the calibrated serial plant."""
  cfg = unitree_h2_gmt_real_obs_31_h2_mocap_matched29_v1_ppo_runner_cfg()
  cfg.experiment_name = (
    "h2_gmt_real_obs_31_h2_mocap_matched29_identified_v1"
  )
  cfg.clip_actions = None
  cfg.save_interval = 500
  cfg.max_iterations = 287501
  return cfg


def unitree_h2_gmt_real_obs_31_h2_mocap_matched29_identified_full_inertia_v1_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """Low-learning-rate continuation of model 245500 on full inertials."""
  cfg = unitree_h2_gmt_real_obs_31_h2_mocap_matched29_v1_ppo_runner_cfg()
  cfg.experiment_name = (
    "h2_gmt_real_obs_31_h2_mocap_matched29_identified_full_inertia_v1"
  )
  cfg.clip_actions = None
  cfg.algorithm.learning_rate = 1.0e-5
  cfg.save_interval = 250
  cfg.max_iterations = 255501
  return cfg


def unitree_h2_gmt_real_obs_31_h2_mocap_matched29_sonic_serial_v1_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """Runner contract for the validated SONIC-equivalent serial plant."""
  cfg = unitree_h2_gmt_real_obs_31_h2_mocap_matched29_v1_ppo_runner_cfg()
  cfg.experiment_name = (
    "h2_gmt_real_obs_31_h2_mocap_matched29_sonic_serial_v1"
  )
  cfg.clip_actions = None
  cfg.save_interval = 500
  cfg.max_iterations = 100001
  return cfg


def unitree_h2_gmt_real_obs_31_h2_mocap_matched29_padded_v1_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """Continue model 187500 for 100k iterations on the padded H2 plant."""
  cfg = unitree_h2_gmt_real_obs_31_h2_mocap_matched29_v1_ppo_runner_cfg()
  cfg.experiment_name = "h2_gmt_real_obs_31_h2_mocap_matched29_padded_v1"
  cfg.clip_actions = None
  cfg.save_interval = 500
  cfg.max_iterations = 287501
  return cfg


def unitree_h2_gmt_real_obs_31_h2_mocap_loop_tcn_finetune_v1_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """Continue model 187500 for another 100k iterations on the loop plant."""
  cfg = unitree_h2_gmt_real_obs_31_h2_mocap_matched29_v1_ppo_runner_cfg()
  cfg.experiment_name = (
    "h2_gmt_real_obs_31_h2_mocap_loop_tcn_finetune_v1"
  )
  cfg.clip_actions = None
  cfg.save_interval = 500
  cfg.max_iterations = 287501
  return cfg


def unitree_h2_gmt_real_obs_31_h2_mocap_loop_245500_finetune_v1_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """Low-learning-rate 10k continuation from identified model 245500."""
  cfg = unitree_h2_gmt_real_obs_31_h2_mocap_matched29_v1_ppo_runner_cfg()
  cfg.experiment_name = (
    "h2_gmt_real_obs_31_h2_mocap_loop_245500_finetune_v1"
  )
  cfg.clip_actions = None
  cfg.algorithm.learning_rate = 1.0e-5
  cfg.save_interval = 250
  cfg.max_iterations = 255501
  return cfg


def unitree_h2_gmt_rgmt_clean200_imu_31_h2_mocap_loop_v1_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """Fresh 100k closed-loop H2 run with the reduced-latency RGMT encoder."""
  cfg = unitree_h2_gmt_real_obs_31_h2_mocap_matched29_v1_ppo_runner_cfg()
  previous_actor = cfg.actor
  cfg.actor = RslRlRgmtModelCfg(
    hidden_dims=previous_actor.hidden_dims,
    activation=previous_actor.activation,
    obs_normalization=previous_actor.obs_normalization,
    distribution_cfg=previous_actor.distribution_cfg,
    history_term_dims=(3, 3, 31, 31, 31),
    legacy_command_dim=0,
    command_frame_dim=40,
    command_frame_count=21,
  )
  cfg.experiment_name = "h2_gmt_rgmt_clean200_imu_31_h2_mocap_loop_v1"
  cfg.clip_actions = None
  cfg.save_interval = 500
  cfg.max_iterations = 100001
  return cfg


def unitree_h2_gmt_matched29_rgmt_clean200_contact_curriculum_v1_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """Original model-187500 PPO with only the actor changed to RGMT Clean200."""
  cfg = unitree_h2_gmt_rgmt_clean200_imu_31_h2_mocap_loop_v1_ppo_runner_cfg()
  cfg.experiment_name = (
    "h2_gmt_matched29_rgmt_clean200_contact_curriculum_v1_200k"
  )
  cfg.save_interval = 500
  cfg.max_iterations = 200001
  return cfg


def unitree_h2_gmt_contact_adapt_rgmt_clean200_v1_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """From-zero ContactAdapt V1 budget on one RTX 4090."""
  cfg = unitree_h2_gmt_rgmt_clean200_imu_31_h2_mocap_loop_v1_ppo_runner_cfg()
  cfg.actor.history_term_dims = (3, 3, 31, 31, 31, 31, 31)
  cfg.actor.hidden_dims = (512, 256, 128)
  assert cfg.actor.distribution_cfg is not None
  cfg.actor.distribution_cfg["init_std"] = 0.30
  cfg.critic.hidden_dims = (512, 256, 128)
  cfg.algorithm.learning_rate = 3.0e-4
  cfg.algorithm.entropy_coef = 0.01
  cfg.algorithm.num_learning_epochs = 5
  cfg.algorithm.num_mini_batches = 4
  cfg.algorithm.gamma = 0.99
  cfg.algorithm.lam = 0.95
  cfg.algorithm.desired_kl = 0.01
  cfg.algorithm.max_grad_norm = 1.0
  cfg.algorithm.clip_param = 0.2
  cfg.algorithm.value_loss_coef = 1.0
  cfg.algorithm.use_clipped_value_loss = True
  cfg.experiment_name = "h2_gmt_contact_adapt_rgmt_clean200_v1"
  cfg.seed = 42
  cfg.clip_actions = None
  cfg.save_interval = 500
  cfg.max_iterations = 200001
  return cfg


def unitree_h2_gmt_contact_adapt_fast_rgmt_clean200_v1_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """One-epoch PPO contract for the sub-two-second ContactAdapt run."""
  cfg = unitree_h2_gmt_contact_adapt_rgmt_clean200_v1_ppo_runner_cfg()
  cfg.actor.history_term_dims = (3, 3, 31, 31, 31)
  cfg.algorithm.num_learning_epochs = 1
  cfg.experiment_name = "h2_gmt_contact_adapt_fast_rgmt_clean200_v1"
  return cfg


def unitree_h2_gmt_contact_adapt_fast_rgmt_clean200_v2_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """Bounded-action repair of V1; MDP and sampling remain unchanged."""
  cfg = unitree_h2_gmt_contact_adapt_fast_rgmt_clean200_v1_ppo_runner_cfg()
  assert cfg.actor.distribution_cfg is not None
  cfg.actor.distribution_cfg.update({
    "squash_actions": True,
    "min_std": 0.08,
    "max_std": 0.60,
  })
  cfg.algorithm.entropy_coef = 0.001
  cfg.experiment_name = "h2_gmt_contact_adapt_fast_rgmt_clean200_v2"
  return cfg


def unitree_h2_gmt_contact_adapt_fast_rgmt_clean200_residual_v3_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """From-zero 2k residual-I/O causal gate with the frozen V2 PPO contract."""
  cfg = unitree_h2_gmt_contact_adapt_fast_rgmt_clean200_v2_ppo_runner_cfg()
  cfg.experiment_name = (
    "h2_gmt_contact_adapt_fast_rgmt_clean200_residual_v3_fromzero2k"
  )
  cfg.save_interval = 250
  cfg.max_iterations = 2001
  return cfg


def unitree_h2_gmt_contact_adapt_fast_rgmt_clean200_fulltarget_v4_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """Reference-centered full-target ContactAdapt training to 200k."""
  cfg = unitree_h2_gmt_contact_adapt_fast_rgmt_clean200_v2_ppo_runner_cfg()
  assert isinstance(cfg.actor, RslRlRgmtModelCfg)
  cfg.actor.reference_centered_full_target = True
  cfg.actor.reference_action_scale = tuple(
    float(value) for value in H2_CONTACT_ADAPT_ACTION_SCALE.values()
  )
  cfg.actor.reference_joint_offset = 9
  cfg.actor.reference_action_clip = 0.995
  cfg.actor.learned_logit_limit = 3.0
  assert cfg.actor.distribution_cfg is not None
  action_scales = tuple(
    float(value) for value in H2_CONTACT_ADAPT_ACTION_SCALE.values()
  )
  cfg.actor.distribution_cfg.update({
    "init_std": tuple(0.075 / scale for scale in action_scales),
    "min_std": tuple(0.020 / scale for scale in action_scales),
    "max_std": tuple(0.150 / scale for scale in action_scales),
  })
  cfg.algorithm.num_learning_epochs = 5
  cfg.algorithm.learning_rate = 1.0e-3
  cfg.experiment_name = (
    "h2_gmt_contact_adapt_fast_rgmt_clean200_fulltarget_v4_200k"
  )
  cfg.save_interval = 500
  cfg.max_iterations = 200001
  return cfg


def unitree_h2_gmt_contact_adapt_fast_rgmt_clean200_fulltarget_linear_v5_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """Linear FullTarget PPO with H2-derived action normalization."""
  cfg = unitree_h2_gmt_contact_adapt_fast_rgmt_clean200_fulltarget_v4_ppo_runner_cfg()
  assert isinstance(cfg.actor, RslRlRgmtModelCfg)
  cfg.actor.reference_centered_full_target = False
  cfg.actor.reference_action_scale = tuple()
  assert cfg.actor.distribution_cfg is not None
  # Preserve the proven 187.5k per-joint exploration shape.  The 1.6x ceiling
  # leaves the from-zero policy more room while preventing cheap upper-body
  # entropy from sitting at one global raw-std cap.
  matched29_std_187500 = (
    0.1909, 0.2733, 0.1546, 0.2061, 1.4314, 0.6660,
    0.1890, 0.2744, 0.1552, 0.2056, 1.3957, 0.6510,
    0.5633, 0.6666, 0.4992, 0.9118, 0.9290, 1.1290,
    1.1715, 1.1116, 1.1261, 1.1421, 1.1995, 1.2135,
    1.1112, 1.1625, 1.1248, 1.1004, 1.1393, 1.1890, 1.1998,
  )
  action_scales = tuple(
    float(value) for value in H2_CONTACT_ADAPT_LINEAR_ACTION_SCALE.values()
  )
  cfg.actor.distribution_cfg.update({
    "init_std": matched29_std_187500,
    "squash_actions": False,
    "min_std": tuple(0.020 / scale for scale in action_scales),
    "max_std": tuple(1.6 * value for value in matched29_std_187500),
  })
  cfg.algorithm.entropy_coef = 0.01
  cfg.algorithm.num_learning_epochs = 5
  cfg.algorithm.learning_rate = 1.0e-3
  cfg.experiment_name = (
    "h2_gmt_contact_adapt_fast_rgmt_clean200_fulltarget_linear_v5_200k"
  )
  cfg.clip_actions = None
  cfg.save_interval = 500
  cfg.max_iterations = 200001
  return cfg


def unitree_h2_gmt_contact_adapt_fulltarget_linear_v6_recovery_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """V5 continuation with mature exploration caps and an adaptive-LR floor."""
  cfg = unitree_h2_gmt_contact_adapt_fast_rgmt_clean200_fulltarget_linear_v5_ppo_runner_cfg()
  assert cfg.actor.distribution_cfg is not None
  v5_max_std = cfg.actor.distribution_cfg["max_std"]
  cfg.actor.distribution_cfg["max_std"] = tuple(
    float(value) / 1.6 for value in v5_max_std
  )
  cfg.algorithm.min_learning_rate = 5.0e-5
  cfg.experiment_name = (
    "h2_gmt_contact_adapt_fast_rgmt_clean200_fulltarget_linear_v5_200k"
  )
  return cfg


def unitree_h2_gmt_contact_adapt_phase0_recovery_v1_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """Independent fine-tuning lineage for deployment-like Phase 0 entry."""
  cfg = unitree_h2_gmt_contact_adapt_fast_rgmt_clean200_fulltarget_linear_v5_ppo_runner_cfg()
  cfg.experiment_name = "h2_gmt_contact_adapt_phase0_recovery_v1"
  cfg.save_interval = 500
  return cfg


def unitree_h2_gmt_real_obs_31_native_recovery_v1_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  cfg = unitree_h2_gmt_real_obs_31_h2_mocap_matched29_v1_ppo_runner_cfg()
  cfg.experiment_name = "h2_gmt_real_obs_31_native_recovery_v1"
  return cfg


def unitree_h2_gmt_real_obs_31_native_recovery_v2_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  cfg = unitree_h2_gmt_real_obs_31_native_recovery_v1_ppo_runner_cfg()
  cfg.experiment_name = "h2_gmt_real_obs_31_native_recovery_v2"
  return cfg


def unitree_h2_gmt_history_tcn_reward_v2_2_zero_vdes_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  cfg = unitree_g1_gmt_history_tcn_reward_v2_2_zero_vdes_ppo_runner_cfg()
  cfg.experiment_name = "h2_gmt_history_tcn_v1_reward_v2_2_zero_vdes"
  return cfg


def unitree_h2_gmt_rgmt_reward_v2_2_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  cfg = unitree_g1_gmt_rgmt_reward_v2_2_ppo_runner_cfg()
  cfg.experiment_name = "h2_gmt_rgmt_v1_reward_v2_2"
  return cfg
