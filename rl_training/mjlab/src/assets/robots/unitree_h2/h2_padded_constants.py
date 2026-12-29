"""H2 plant approximating the robot with its external padding installed."""

from __future__ import annotations

import hashlib
from pathlib import Path

import mujoco

from mjlab.entity import EntityCfg
from mjlab.utils.os import update_assets

from .h2_constants import HOME_KEYFRAME
from .h2_official_constants import (
  H2_OFFICIAL_31_ACTION_SCALE,
  H2_OFFICIAL_31_ARTICULATION,
)

_HERE = Path(__file__).parent
H2_PADDED_31_XML = (
  _HERE
  / "xmls"
  / "aligned_to_wukong"
  / "h2_with_neck_arms_plus_0p5kg.xml"
)
H2_PADDED_31_XML_SHA256 = (
  "f1a39f887a961be0217e3e93b0a2f4965cd8d264c61c366634be7a820337e588"
)
H2_PADDED_31_ACTION_SCALE = dict(H2_OFFICIAL_31_ACTION_SCALE)


def get_h2_padded_31_spec() -> mujoco.MjSpec:
  if not H2_PADDED_31_XML.is_file():
    raise FileNotFoundError(f"Padded H2 model missing: {H2_PADDED_31_XML}")

  digest = hashlib.sha256(H2_PADDED_31_XML.read_bytes()).hexdigest()
  if digest != H2_PADDED_31_XML_SHA256:
    raise RuntimeError(
      "Padded H2 XML changed; review and update its pinned training contract: "
      f"expected {H2_PADDED_31_XML_SHA256}, got {digest}"
    )

  spec = mujoco.MjSpec.from_file(str(H2_PADDED_31_XML))
  assets: dict[str, bytes] = {}
  update_assets(assets, H2_PADDED_31_XML.parent.parent / "assets", spec.meshdir)
  spec.assets = assets
  return spec


def get_h2_padded_31_robot_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    spec_fn=get_h2_padded_31_spec,
    articulation=H2_OFFICIAL_31_ARTICULATION,
  )
