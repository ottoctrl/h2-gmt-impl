# Unitree H2 closed-loop model source

This directory is a verbatim asset snapshot for the MJLab H2 closed-loop training
work. The source XML is intentionally kept unchanged; the MJLab loader must remove
standalone scene elements such as `floor` and `light` at load time instead of editing
this reference copy.

## Provenance

- Source repository: `https://github.com/QinnyuLan/SONIC_unitree_h2.git`
- Imported repository revision: `dc7656cd4d454ad878e23ff55f7335e3600dc213`
- Last source commit touching `H2_loop.xml`: `a2db18d301127e5b01e1a979e4793eadc81714a4`
- Original asset path: `assets/robots/h2/`
- Original simulator configuration: `config/sim/h2.yaml`

## Snapshot checksums

| File | SHA-256 |
|---|---|
| `H2_loop.xml` | `399284179c4b7067b82cc5dc910b832936f35c0d7981dc8954897251f731e458` |
| `H2_loop.urdf` | `5bf8f8cc30cce3feaf7acca8a727cf5a768ea981a4cac55c547ca2dd49927c42` |
| `reference/sonic_h2_sim.yaml` | `4b02147ccd75771f7cdd99d68e53b90ad032204214f76fe9115eca5b168cd66e` |

The XML compiles with the repository's MJLab environment (`mujoco==3.10.0`) as:

- `nq = 68`
- `nv = 61`
- `njnt = 44` including the floating base
- `nu = 31`
- `neq = 6`

## Included material

- `H2_loop.xml`: MuJoCo closed-loop model used by the SONIC H2 simulator.
- `H2_loop.urdf`: source robot-description reference.
- `meshes/`: the exact mesh set referenced by the XML/URDF.
- `reference/sonic_h2_sim.yaml`: upstream simulator configuration retained as a
  behavior and mapping reference. It is not an h2-gmt-impl training config.
- `h2_loop_31d_mapping.yaml`: h2-gmt-impl's 31-dimensional logical interface
  contract and closed-loop transmission grouping.
- `licenses/`: relevant upstream license texts retained with the imported assets.

## Important interface distinction

The upstream SONIC policy controls 29 body joints and handles the two head joints
separately. The h2-gmt-impl integration does not inherit that policy interface.
It exposes all 31 logical joints, including `head_pitch_joint` and
`head_yaw_joint`, to the policy, observations, motion reference, action offset and
action scale. Only the internal plant representation and torque transmission are
borrowed from the closed-loop simulator.

