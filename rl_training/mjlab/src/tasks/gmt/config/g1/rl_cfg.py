"""RL configuration for our G1 GMT task."""

from dataclasses import dataclass
from pathlib import Path

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)

from .env_cfgs import (
  GMT_ACTION_CLIP,
  GMT_COMMAND_DYNAMICS_DIM,
  GMT_COMMAND_DIM,
  GMT_COMMAND_OFFSET,
  GMT_HISTORY_LENGTH,
  GMT_HISTORY_TERMS,
  GMT_HISTORY_TERMS_WITH_COMMAND,
  GMT_V21_HISTORY_TERMS,
  GMT_REFERENCE_FUTURE_FRAMES,
  GMT_REFERENCE_POSE_DIM,
  GMT_RGMT_COMMAND_FRAME_COUNT,
  GMT_RGMT_COMMAND_FRAME_DIM,
)

_MJLAB_ROOT = Path(__file__).resolve().parents[5]
_REPO_ROOT = _MJLAB_ROOT.parents[1]


@dataclass
class RslRlHistoryModelCfg(RslRlModelCfg):
  """Configuration passed to the finite-history GRU actor."""

  class_name: str = "HistoryActorCritic"
  history_length: int = GMT_HISTORY_LENGTH
  history_term_dims: tuple[int, ...] = tuple(
    term_dim for _, term_dim in GMT_HISTORY_TERMS
  )
  history_latent_dim: int = 128


@dataclass
class RslRlReferenceAttentionModelCfg(RslRlHistoryModelCfg):
  """Configuration for dynamics-conditioned reference-pose attention."""

  class_name: str = "ReferenceAttentionActorCritic"
  command_offset: int = GMT_COMMAND_OFFSET
  reference_pose_dim: int = GMT_REFERENCE_POSE_DIM
  reference_frame_count: int = 1 + len(GMT_REFERENCE_FUTURE_FRAMES)
  command_dynamics_dim: int = GMT_COMMAND_DYNAMICS_DIM
  reference_latent_dim: int = 128
  attention_heads: int = 4


@dataclass
class RslRlRgmtModelCfg(RslRlModelCfg):
  """Paper-aligned RGMT architecture adapted to the v2.2 observation set."""

  class_name: str = "RgmtActorCritic"
  history_length: int = GMT_HISTORY_LENGTH
  history_term_dims: tuple[int, ...] = tuple(
    term_dim for _, term_dim in GMT_V21_HISTORY_TERMS
  )
  legacy_command_offset: int = GMT_COMMAND_OFFSET
  legacy_command_dim: int = GMT_COMMAND_DIM
  command_frame_dim: int = GMT_RGMT_COMMAND_FRAME_DIM
  command_frame_count: int = GMT_RGMT_COMMAND_FRAME_COUNT
  latent_dim: int = 128
  attention_heads: int = 4
  reference_centered_full_target: bool = False
  reference_action_scale: tuple[float, ...] = ()
  reference_joint_offset: int = 9
  reference_action_clip: float = 0.995
  learned_logit_limit: float = 3.0


@dataclass
class RslRlTemporalConvModelCfg(RslRlHistoryModelCfg):
  """Configuration for the controlled causal TemporalCNN candidate."""

  class_name: str = "TemporalConvActorCritic"
  history_kernel_size: int = 3
  history_dilations: tuple[int, ...] = (1, 2, 4)


@dataclass
class RslRlTemporalConvV2ModelCfg(RslRlTemporalConvModelCfg):
  """TemporalCNN with command included in the history encoder contract."""

  history_term_dims: tuple[int, ...] = tuple(
    term_dim for _, term_dim in GMT_HISTORY_TERMS_WITH_COMMAND
  )


@dataclass
class RslRlTemporalConvV21ModelCfg(RslRlTemporalConvModelCfg):
  """TCN-v1 plus deployable base-linear-velocity history."""

  history_term_dims: tuple[int, ...] = tuple(
    term_dim for _, term_dim in GMT_V21_HISTORY_TERMS
  )


@dataclass
class RslRlFlowModelCfg(RslRlModelCfg):
  """Compact five-step flow actor for specialist DAgger aggregation."""

  class_name: str = "FlowActorCritic"
  history_length: int = GMT_HISTORY_LENGTH
  history_term_dims: tuple[int, ...] = tuple(
    term_dim for _, term_dim in GMT_HISTORY_TERMS_WITH_COMMAND
  )
  flow_token_dim: int = 256
  flow_transformer_layers: int = 2
  flow_transformer_heads: int = 4
  flow_hidden_dims: tuple[int, ...] = (512, 512, 256)
  flow_integration_steps: int = 5
  flow_normalizer_eps: float = 1.0e-2


@dataclass
class RslRlDirectActionModelCfg(RslRlFlowModelCfg):
  """Same history encoder with one deterministic action-regression head."""

  class_name: str = "DirectActionActorCritic"
  flow_integration_steps: int = 1


@dataclass
class RslRlFlowDistillationAlgorithmCfg:
  """Training-only multi-expert DAgger/Flow contract."""

  class_name: str = "FlowDistillation"
  num_learning_epochs: int = 5
  num_mini_batches: int = 4
  learning_rate: float = 3.0e-4
  max_grad_norm: float = 1.0
  beta_alpha: float = 1.0
  beta_beta: float = 1.0
  optimizer: str = "adamw"
  share_cnn_encoders: bool = False
  joint_teacher_checkpoint: str = (
    str(
      _MJLAB_ROOT
      / "logs/rsl_rl/gmt_flat_stack_mlp_v1/"
      "2026-08-21_13-22-22_formal_seed42/model_4000.pt"
    )
  )
  reward_teacher_checkpoint: str = (
    str(
      _MJLAB_ROOT
      / "logs/rsl_rl/gmt_flat_stack_reward_balance_v1/"
      "2026-08-21_15-17-18_formal_seed42/model_4000.pt"
    )
  )
  expert_assignment_report: str = (
    str(
      _REPO_ROOT
      / "experiments/g1_gmt_v1/eval_runs/"
      "flat_stack_expert_routing_oracle_full_nominal.json"
    )
  )
  anchor_joint_leg_targets: bool = False
  anchored_leg_action_count: int = 12


@dataclass
class RslRlDirectDistillationAlgorithmCfg(RslRlFlowDistillationAlgorithmCfg):
  """Safety-target DAgger with deterministic endpoint regression."""

  class_name: str = "DirectDistillation"


@dataclass
class RslRlConsolidationPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
  """Optional GMT consolidation and multi-objective PPO mechanisms."""

  min_learning_rate: float = 1.0e-5
  consolidation_teacher_checkpoint: str = ""
  consolidation_action_indices: tuple[int, ...] = tuple(range(12))
  consolidation_loss_coef: float = 0.0
  consolidation_action_margin: float = 0.0
  consolidation_teacher_observation_key: str = ""
  consolidation_teacher_weight_observation_key: str = ""
  consolidation_freeze_actor_backbone: bool = False
  consolidation_trainable_action_indices: tuple[int, ...] = tuple(range(12, 29))
  multi_objective_gradient_projection: bool = False
  multi_objective_leg_terms: tuple[str, ...] = ("track_leg",)
  multi_objective_nonleg_terms: tuple[str, ...] = (
    "track_waist",
    "track_upper",
  )
  multi_objective_root_projection: bool = False
  multi_objective_root_terms: tuple[str, ...] = (
    "track_lin_xy",
    "track_yaw_rate",
    "track_heading",
    "track_height",
  )
  multi_objective_value_baseline: bool = False
  objective_value_loss_coef: float = 1.0


def unitree_g1_gmt_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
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
    algorithm=RslRlConsolidationPpoAlgorithmCfg(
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
    experiment_name="g1_gmt_ladder",
    save_interval=100,
    num_steps_per_env=24,
    max_iterations=1000,
    clip_actions=GMT_ACTION_CLIP,
  )


def unitree_g1_gmt_history_gru_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Controlled GRU ablation: keep PPO and MLP widths equal to baseline."""
  cfg = unitree_g1_gmt_ppo_runner_cfg()
  cfg.actor = RslRlHistoryModelCfg(
    hidden_dims=cfg.actor.hidden_dims,
    activation=cfg.actor.activation,
    obs_normalization=cfg.actor.obs_normalization,
    distribution_cfg=cfg.actor.distribution_cfg,
  )
  cfg.experiment_name = "gmt_history_gru_v1"
  return cfg


def unitree_g1_gmt_history_gru_clean_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Clean formal GRU run, isolated from interrupted diagnostic checkpoints."""
  cfg = unitree_g1_gmt_history_gru_ppo_runner_cfg()
  cfg.experiment_name = "gmt_history_gru_clean_v1"
  return cfg


def unitree_g1_gmt_current_mlp_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Fresh current-observation MLP control for the GRU ablation."""
  cfg = unitree_g1_gmt_ppo_runner_cfg()
  cfg.experiment_name = "gmt_current_mlp_v1"
  return cfg


def unitree_g1_gmt_flat_stack_mlp_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Historical strong baseline: flat MLP over ten complete observations."""
  cfg = unitree_g1_gmt_ppo_runner_cfg()
  cfg.experiment_name = "gmt_flat_stack_mlp_v1"
  return cfg


def unitree_g1_gmt_reference_attention_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Controlled reference-attention candidate with unchanged PPO and critic."""
  cfg = unitree_g1_gmt_ppo_runner_cfg()
  cfg.actor = RslRlReferenceAttentionModelCfg(
    hidden_dims=cfg.actor.hidden_dims,
    activation=cfg.actor.activation,
    obs_normalization=cfg.actor.obs_normalization,
    distribution_cfg=cfg.actor.distribution_cfg,
  )
  cfg.experiment_name = "gmt_reference_attention_v1"
  return cfg


def unitree_g1_gmt_rgmt_reward_v2_2_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """RGMT causal Transformer and command aggregation under v2.2."""
  cfg = unitree_g1_gmt_ppo_runner_cfg()
  cfg.actor = RslRlRgmtModelCfg(
    hidden_dims=cfg.actor.hidden_dims,
    activation=cfg.actor.activation,
    obs_normalization=cfg.actor.obs_normalization,
    distribution_cfg=cfg.actor.distribution_cfg,
  )
  cfg.experiment_name = "gmt_rgmt_v1_reward_v2_2"
  return cfg


def unitree_g1_gmt_rgmt_reward_v2_2_clean200_zero_vdes_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """Thirty-thousand-update clean 200 ms RGMT pilot with zero Vdes."""
  cfg = unitree_g1_gmt_rgmt_reward_v2_2_ppo_runner_cfg()
  assert isinstance(cfg.actor, RslRlRgmtModelCfg)
  cfg.actor.legacy_command_dim = 0
  cfg.experiment_name = (
    "gmt_rgmt_v1_reward_v2_2_clean200_zero_vdes_qcmd_softcoll"
  )
  cfg.clip_actions = None
  cfg.save_interval = 500
  cfg.max_iterations = 30000
  return cfg


def unitree_g1_gmt_history_tcn_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Controlled TemporalCNN ablation with unchanged PPO and critic."""
  cfg = unitree_g1_gmt_ppo_runner_cfg()
  cfg.actor = RslRlTemporalConvModelCfg(
    hidden_dims=cfg.actor.hidden_dims,
    activation=cfg.actor.activation,
    obs_normalization=cfg.actor.obs_normalization,
    distribution_cfg=cfg.actor.distribution_cfg,
  )
  cfg.experiment_name = "gmt_history_tcn_v1"
  return cfg


def unitree_g1_gmt_history_tcn_reward_v2_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Fresh formal TCN-v1 run for the balanced Cartesian reward."""
  cfg = unitree_g1_gmt_history_tcn_ppo_runner_cfg()
  cfg.experiment_name = "gmt_history_tcn_v1_reward_v2"
  return cfg


def unitree_g1_gmt_history_tcn_reward_v2_1_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Fresh formal TCN run for the complete floating-base reward v2.1."""
  cfg = unitree_g1_gmt_ppo_runner_cfg()
  cfg.actor = RslRlTemporalConvV21ModelCfg(
    hidden_dims=cfg.actor.hidden_dims,
    activation=cfg.actor.activation,
    obs_normalization=cfg.actor.obs_normalization,
    distribution_cfg=cfg.actor.distribution_cfg,
  )
  cfg.experiment_name = "gmt_history_tcn_v1_reward_v2_1"
  return cfg


def unitree_g1_gmt_history_tcn_reward_v2_2_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Fresh TCN run for the v2.2 timing and stance-contact MDP."""
  cfg = unitree_g1_gmt_history_tcn_reward_v2_1_ppo_runner_cfg()
  cfg.experiment_name = "gmt_history_tcn_v1_reward_v2_2"
  return cfg


def unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """Fresh 100k TCN run with coherent estimator-level randomization."""
  cfg = unitree_g1_gmt_history_tcn_reward_v2_2_ppo_runner_cfg()
  cfg.experiment_name = "gmt_history_tcn_v1_reward_v2_2_estimator_dr"
  cfg.max_iterations = 100000
  return cfg


def unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_v2_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """Short clean-checkpoint continuation for state-only Estimator-DR v2."""
  cfg = unitree_g1_gmt_history_tcn_reward_v2_2_ppo_runner_cfg()
  cfg.experiment_name = "gmt_history_tcn_v1_reward_v2_2_estimator_dr_v2"
  cfg.max_iterations = 102000
  cfg.save_interval = 500
  algorithm = cfg.algorithm
  assert isinstance(algorithm, RslRlConsolidationPpoAlgorithmCfg)
  algorithm.consolidation_teacher_checkpoint = str(
    _MJLAB_ROOT
    / "logs/rsl_rl/gmt_history_tcn_v1_reward_v2_2/"
    "2026-08-26_12-33-46_flat2730_v22_from_zero_seed42/model_99999.pt"
  )
  algorithm.consolidation_action_indices = tuple(range(29))
  algorithm.consolidation_loss_coef = 0.05
  algorithm.consolidation_action_margin = 0.05
  return cfg


def unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_v3_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """Paired clean-teacher/noisy-student continuation for the +500 gate."""
  cfg = unitree_g1_gmt_history_tcn_reward_v2_2_ppo_runner_cfg()
  cfg.experiment_name = "gmt_history_tcn_v1_reward_v2_2_estimator_dr_v3"
  cfg.max_iterations = 100500
  cfg.save_interval = 100
  algorithm = cfg.algorithm
  assert isinstance(algorithm, RslRlConsolidationPpoAlgorithmCfg)
  algorithm.consolidation_teacher_checkpoint = str(
    _MJLAB_ROOT
    / "logs/rsl_rl/gmt_history_tcn_v1_reward_v2_2/"
    "2026-08-26_12-33-46_flat2730_v22_from_zero_seed42/model_99999.pt"
  )
  algorithm.consolidation_teacher_observation_key = "clean_teacher"
  algorithm.consolidation_action_indices = tuple(range(29))
  algorithm.consolidation_loss_coef = 0.10
  algorithm.consolidation_action_margin = 0.02
  return cfg


def unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_v4_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """High-dynamic protected paired-teacher continuation for the +200 gate."""
  cfg = unitree_g1_gmt_history_tcn_reward_v2_2_ppo_runner_cfg()
  cfg.experiment_name = "gmt_history_tcn_v1_reward_v2_2_estimator_dr_v4"
  cfg.max_iterations = 100200
  cfg.save_interval = 25
  algorithm = cfg.algorithm
  assert isinstance(algorithm, RslRlConsolidationPpoAlgorithmCfg)
  algorithm.consolidation_teacher_checkpoint = str(
    _MJLAB_ROOT
    / "logs/rsl_rl/gmt_history_tcn_v1_reward_v2_2/"
    "2026-08-26_12-33-46_flat2730_v22_from_zero_seed42/model_99999.pt"
  )
  algorithm.consolidation_teacher_observation_key = "clean_teacher"
  algorithm.consolidation_teacher_weight_observation_key = (
    "consolidation_weight"
  )
  algorithm.consolidation_action_indices = tuple(range(29))
  algorithm.consolidation_loss_coef = 0.10
  algorithm.consolidation_action_margin = 0.02
  return cfg


def unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_v5_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """Bounded no-lag EstDR continuation with clean high-dynamic protection."""
  cfg = unitree_g1_gmt_history_tcn_reward_v2_2_ppo_runner_cfg()
  cfg.experiment_name = "gmt_history_tcn_v1_reward_v2_2_estimator_dr_v5"
  cfg.max_iterations = 100100
  cfg.save_interval = 10
  algorithm = cfg.algorithm
  assert isinstance(algorithm, RslRlConsolidationPpoAlgorithmCfg)
  algorithm.consolidation_teacher_checkpoint = str(
    _MJLAB_ROOT
    / "logs/rsl_rl/gmt_history_tcn_v1_reward_v2_2/"
    "2026-08-26_12-33-46_flat2730_v22_from_zero_seed42/model_99999.pt"
  )
  algorithm.consolidation_teacher_observation_key = "clean_teacher"
  algorithm.consolidation_teacher_weight_observation_key = (
    "consolidation_weight"
  )
  algorithm.consolidation_action_indices = tuple(range(29))
  algorithm.consolidation_loss_coef = 0.10
  algorithm.consolidation_action_margin = 0.02
  return cfg


def unitree_g1_gmt_history_tcn_reward_v2_2_zero_vdes_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """Formal 40k TCN ablation with qdot_des fixed to zero."""
  cfg = unitree_g1_gmt_history_tcn_reward_v2_2_ppo_runner_cfg()
  cfg.experiment_name = "gmt_history_tcn_v1_reward_v2_2_zero_vdes"
  cfg.max_iterations = 40000
  return cfg


def unitree_g1_gmt_flat_history_large_mlp_reward_v2_2_ppo_runner_cfg(
) -> RslRlOnPolicyRunnerCfg:
  """MimicLite-inspired large MLP over the unchanged v2.2 actor input."""
  cfg = unitree_g1_gmt_ppo_runner_cfg()
  cfg.actor.hidden_dims = (1024, 1024, 1024)
  cfg.experiment_name = "gmt_flat_history_large_mlp_reward_v2_2"
  return cfg


def unitree_g1_gmt_history_tcn_v2_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """TCN-v2: same TemporalCNN, history contract includes command."""
  cfg = unitree_g1_gmt_ppo_runner_cfg()
  cfg.actor = RslRlTemporalConvV2ModelCfg(
    hidden_dims=cfg.actor.hidden_dims,
    activation=cfg.actor.activation,
    obs_normalization=cfg.actor.obs_normalization,
    distribution_cfg=cfg.actor.distribution_cfg,
  )
  cfg.experiment_name = "gmt_history_tcn_v2"
  return cfg


def unitree_g1_gmt_flow_dagger_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Specialist-to-single-policy flow-matching DAgger probe."""
  cfg = unitree_g1_gmt_ppo_runner_cfg()
  cfg.actor = RslRlFlowModelCfg(
    hidden_dims=(512, 256, 128),
    activation="elu",
    obs_normalization=False,
    distribution_cfg={
      "class_name": "GaussianDistribution",
      "init_std": 0.01,
      "std_type": "scalar",
    },
  )
  cfg.algorithm = RslRlFlowDistillationAlgorithmCfg()
  cfg.experiment_name = "gmt_flow_dagger_v1"
  cfg.save_interval = 25
  cfg.num_steps_per_env = 24
  cfg.max_iterations = 200
  return cfg


def unitree_g1_gmt_flow_dagger_leg_anchor_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Flow DAgger with joint-teacher labels fixed for all leg actions."""
  cfg = unitree_g1_gmt_flow_dagger_runner_cfg()
  cfg.algorithm.anchor_joint_leg_targets = True
  cfg.algorithm.anchored_leg_action_count = 12
  cfg.experiment_name = "gmt_flow_dagger_leg_anchor_v1"
  return cfg


def unitree_g1_gmt_direct_dagger_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Controlled direct-action alternative to the safety-anchored Flow actor."""
  cfg = unitree_g1_gmt_flow_dagger_runner_cfg()
  cfg.actor = RslRlDirectActionModelCfg(
    hidden_dims=(512, 256, 128),
    activation="elu",
    obs_normalization=False,
    distribution_cfg={
      "class_name": "GaussianDistribution",
      "init_std": 0.01,
      "std_type": "scalar",
    },
  )
  cfg.algorithm = RslRlDirectDistillationAlgorithmCfg(
    anchor_joint_leg_targets=True,
    anchored_leg_action_count=12,
  )
  cfg.experiment_name = "gmt_direct_dagger_v1"
  cfg.max_iterations = 50
  return cfg
