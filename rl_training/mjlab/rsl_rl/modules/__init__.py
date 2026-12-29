# Copyright (c) 2021-2024, The RSL-RL Project Developers.
# All rights reserved.
# Original code is licensed under the BSD-3-Clause license.
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The TienKung-Lab Project Developers.
# All rights reserved.
# Modifications are licensed under the BSD-3-Clause license.
#
# This file contains code derived from the RSL-RL, Isaac Lab, and Legged Lab Projects,
# with additional modifications by the TienKung-Lab Project,
# and is distributed under the BSD-3-Clause license.

"""Definitions for neural-network components for RL-agents."""

from .actor_critic import ActorCritic
from .actor_critic_recurrent import ActorCriticRecurrent
from .direct_action_actor_critic import DirectActionActorCritic
from .flow_actor_critic import FlowActorCritic
from .history_actor_critic import HistoryActorCritic
from .h2_state_estimator import (
    H2EstimatorHistory,
    H2EstimatorLossWeights,
    H2MlpStateEstimator,
    H2MlpStateEstimatorCfg,
    H2MlpResponseEstimator,
    H2MlpResponseEstimatorCfg,
    H2StateEstimator,
    H2StateEstimatorCfg,
    h2_estimator_loss,
)
from .normalizer import EmpiricalNormalization
from .reference_attention_actor_critic import ReferenceAttentionActorCritic
from .rgmt_actor_critic import RgmtActorCritic
from .rnd import RandomNetworkDistillation
from .student_teacher import StudentTeacher
from .student_teacher_recurrent import StudentTeacherRecurrent
from .temporal_conv_actor_critic import TemporalConvActorCritic

__all__ = [
    "ActorCritic",
    "ActorCriticRecurrent",
    "DirectActionActorCritic",
    "FlowActorCritic",
    "HistoryActorCritic",
    "H2EstimatorHistory",
    "H2EstimatorLossWeights",
    "H2MlpStateEstimator",
    "H2MlpStateEstimatorCfg",
    "H2MlpResponseEstimator",
    "H2MlpResponseEstimatorCfg",
    "H2StateEstimator",
    "H2StateEstimatorCfg",
    "EmpiricalNormalization",
    "RandomNetworkDistillation",
    "ReferenceAttentionActorCritic",
    "RgmtActorCritic",
    "StudentTeacher",
    "StudentTeacherRecurrent",
    "TemporalConvActorCritic",
    "h2_estimator_loss",
]
