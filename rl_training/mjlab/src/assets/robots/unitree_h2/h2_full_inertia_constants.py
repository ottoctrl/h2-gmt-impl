"""Calibrated serial H2 with H2_loop-equivalent full-body inertials."""

from __future__ import annotations

import mujoco

from mjlab.entity import EntityCfg

from .h2_constants import HOME_KEYFRAME
from .h2_identified_constants import (
  H2_IDENTIFIED_31_ARTICULATION,
  H2_IDENTIFIED_ACTION_SCALE,
  get_h2_identified_31_spec,
)
from .h2_loop_inertia import (
  H2_LOOP_ONLY_INERTIA_TARGETS,
  apply_h2_loop_full_body_inertials,
)

H2_FULL_INERTIA_ACTION_SCALE = dict(H2_IDENTIFIED_ACTION_SCALE)

_apply_loop_full_body_inertials = apply_h2_loop_full_body_inertials


def get_h2_identified_full_inertia_31_spec() -> mujoco.MjSpec:
  """Keep the serial/calibrated plant and replace only rigid-body inertials."""
  spec = get_h2_identified_31_spec()
  apply_h2_loop_full_body_inertials(spec)
  return spec


def get_h2_identified_full_inertia_31_robot_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    spec_fn=get_h2_identified_full_inertia_31_spec,
    articulation=H2_IDENTIFIED_31_ARTICULATION,
  )
