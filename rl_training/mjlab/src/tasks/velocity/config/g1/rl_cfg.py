"""RL configuration for Unitree G1 velocity task."""

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


def unitree_g1_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create RL runner configuration for Unitree G1 velocity task."""
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.01,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="g1_velocity",
    save_interval=100,
    num_steps_per_env=24,
    max_iterations=10001,
  )


def unitree_g1_stand_only_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """RL runner for free-base stand-only skill."""
  cfg = unitree_g1_ppo_runner_cfg()
  cfg.experiment_name = "g1_stand_only"
  cfg.save_interval = 200
  cfg.max_iterations = 8001
  return cfg


def unitree_g1_stand_1b_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Fine-tune stand skill under upper-body disturbance (phase 1b)."""
  cfg = unitree_g1_stand_only_ppo_runner_cfg()
  cfg.experiment_name = "g1_stand_1b"
  cfg.save_interval = 200
  cfg.max_iterations = 4001
  cfg.algorithm.learning_rate = 5.0e-4
  return cfg


def unitree_g1_stand_1c_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Fine-tune stand skill under GMR upper replay (phase 1c)."""
  cfg = unitree_g1_stand_1b_ppo_runner_cfg()
  cfg.experiment_name = "g1_stand_1c"
  cfg.save_interval = 200
  cfg.max_iterations = 4001
  cfg.algorithm.learning_rate = 3.0e-4
  return cfg
