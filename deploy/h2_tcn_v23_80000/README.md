# H2 v2.3 model_80000 sim2sim

这是一套独立的 H2 MuJoCo sim2sim 部署包，同时包含 Python 和 C++ 实现。

策略来源：

`rl_training/mjlab/logs/rsl_rl/h2_gmt_history_tcn_v1_reward_v2_2/2026-09-10_10-17-20_direct2498_v23_original53500_to100000_retry2_from70000_buffers_seed42/model_80000.pt`

`policy.onnx` 是直接加载上述 `model_80000.pt` 后重新导出的固定版本，不引用训练目录中会被后续 checkpoint 覆盖的 `policy.onnx`。checkpoint 合同检查结果为 iteration `80000`、版本 `history_tcn_v1_reward_v2_3_original_53500`；ONNX 输入为 `[1, 1194]`，输出为 `[1, 29]`。32 组随机输入的 PyTorch/ONNX 最大绝对误差为 `2.48e-5`。

## Python

在仓库根目录运行普通走路：

```bash
<CONDA_ROOT>/envs/AMP_mjlab/bin/python \
  deploy/h2_tcn_v23_80000/sim2sim.py
```

运行 T17 连续拳击和踢腿：

```bash
<CONDA_ROOT>/envs/AMP_mjlab/bin/python \
  deploy/h2_tcn_v23_80000/sim2sim.py \
  --motion deploy/h2_tcn_v23_80000/motions/t17_punching_kicking.npz
```

窗口启动后会直接播放；空格键或左上角按钮用于暂停/继续。无窗口检查可加 `--headless`，短跑可再加 `--max-steps 100`。

## C++

首次构建：

```bash
export ONNXRUNTIME_ROOT=<THIRD_PARTY_ROOT>/onnxruntime-linux-x64-1.22.0
export MUJOCO_ROOT=<CONDA_ROOT>/envs/AMP_mjlab/lib/python3.11/site-packages/mujoco
cmake -S deploy/h2_tcn_v23_80000/cpp \
  -B deploy/h2_tcn_v23_80000/cpp/build \
  -DCMAKE_BUILD_TYPE=Release
cmake --build deploy/h2_tcn_v23_80000/cpp/build -j2
```

普通走路：

```bash
deploy/h2_tcn_v23_80000/cpp/build/h2_tcn_80000_sim2sim \
  --model deploy/h2_tcn_v23_80000/model/scene_h2.xml \
  --policy deploy/h2_tcn_v23_80000/policy.onnx \
  --motion deploy/h2_tcn_v23_80000/motions/normal_walk.rgmt
```

T17：

```bash
deploy/h2_tcn_v23_80000/cpp/build/h2_tcn_80000_sim2sim \
  --model deploy/h2_tcn_v23_80000/model/scene_h2.xml \
  --policy deploy/h2_tcn_v23_80000/policy.onnx \
  --motion deploy/h2_tcn_v23_80000/motions/t17_punching_kicking.rgmt
```

同样可加 `--headless --max-steps 100`。

### H2 Real-Obs v1 100k

GMT Studio 的 ONNX sim2sim 选择这套权重时，Python 后端的辅助线速度继续直接使用 MuJoCo 真值，姿态和角速度从模拟 IMU 读取。C++ 后端从 MuJoCo 的 IMU、29 个关节状态与执行器力矩更新 H2 InEKF，再对其机体线速度和相对朝向施加 `experiments/h2_gmt_v1/h2_real_obs_aux_noise_v1.json` 中的逐回合偏置、相关噪声及短时无效段。接触由力矩估计，不读取 MuJoCo 接触真值。辅助量的有效位由 InEKF 健康状态和噪声配置决定。

C++ 运行时需同时传入 `--contact-config <WORKSPACE>/wbc_fsm/config/h2_contact_estimator.yaml`、`--inekf-config <WORKSPACE>/wbc_fsm/config/h2_inekf_estimator.yaml` 和 `--aux-calibration experiments/h2_gmt_v1/h2_real_obs_aux_noise_v1.json`；Studio 会自动传入。启动时使用当前姿态生成 500 帧静态 IMU 样本初始化 InEKF，之后每个 200 Hz 物理步使用仿真传感器实测值。无窗口输出包含有效辅助步数、InEKF 足端校正次数以及相对 MuJoCo 真值的线速度 RMSE，仅用于诊断，真值不进入 Real-Obs 辅助输入。

训练时的辅助噪声原本是加在 MuJoCo 真值上的；这里按要求叠加在 InEKF 输出上，因此总误差可能高于训练时的噪声水平。

Real-Obs 的 actor 角速度取 MuJoCo IMU gyro，重力方向由同一 IMU site 的四元数计算；C++ InEKF 也读取此四元数和 IMU 加速度。29 个关节的 `q/dq` 取当前仿真关节状态，含义对应真机 LowState 的实时电机状态；策略侧的 `dq` 仍使用 50 Hz、30 Hz 截止频率的一阶滤波。每个控制步在 200 Hz 物理子步结束、传感器刷新后读取观测。Python 的辅助线速度仍为 MuJoCo 真值，C++ 的辅助线速度和相对朝向仍由 InEKF 加校准噪声给出。

Python 和 C++ 都可加 `--obs-csv /path/to/observations.csv`，记录每个控制步的 `sim_time_s`、`reference_step` 和完整的 `obs_0...` 输入。记录时会检查传感器采样时刻与 50 Hz 参考帧是否一致。该回放验证信号来源与时序；训练中的重力方向仍由仿真机体姿态计算并施加训练噪声，MuJoCo IMU 和关节状态尚未模拟真机的校准误差、传输延迟及丢包。

GMT Studio 中选择“ONNX sim2sim”及“H2 Real-Obs v1 · model_100000”，再选 Python 或 C++ 后端；勾选“保存完整观测 CSV”，回放结束或停止后点击“下载本次观测 CSV”。停止回放会等当前记录写完再关闭文件。页面会标明两种后端的辅助速度来源。

使用同一段 285 帧动作的 clip 78 回放前 100 步，Python/C++ 均有 100 条有限值观测，传感器时间和参考帧逐步对齐；全部 100 步的参考输入最大差 `1.1e-7`。首帧逐项最大绝对差：IMU 角速度 `2.2e-9`、重力方向 `2.2e-8`、关节位置 `1.3e-8`、关节速度 `0`、上一动作 `0`、参考输入 `1.3e-8`；五组历史项的差与对应当前项相同。辅助量最大差 `0.231`，来自预期的 Python 真值与 C++ InEKF 加噪声路径。此结果仅验证仿真两端组装一致，不代表已验证真机 IMU 或 LowState 的噪声分布。

## 已对齐的训练合同

- 50 Hz 策略、200 Hz MuJoCo，TCN 历史长度 10。
- 当前观测 234 维，加 960 维按 term 排列的历史，共 1194 维。
- 参考关节当前帧及未来 `5/10/20` 帧，关节命令每步最大变化 `0.12 rad`。
- H2 的 29 关节顺序、PD 参数、力矩上限、`0.01` armature、碰撞维数和足底摩擦均按本次训练配置设置。
- ONNX 的 action scale 元数据只保留三位小数；两个实现都使用 checkpoint 配置中的精确值。
- 配置会写入 `qdot_ref`，但训练使用的 `BuiltinPositionActuator` 实际只消费位置目标。因此这里保留训练时的真实 plant：`Kp(qdes-q)-Kd*qdot`，不额外加入 `Kd*qdot_ref`。

## 当前验证结果

- Python/C++ 首个控制步：骨盆高度一致到小数点后 9 位，关节状态和动作仅有浮点舍入差异。
- 独立 sim2sim 首帧 1194 维观测与原 MJLab 首帧逐项比较：最大绝对误差 `2.87e-6`，没有任何一项超过 `1e-5`；首帧动作最大绝对误差 `1.41e-6`。
- 普通走路完整 194 帧和真正的 T17（`HUMAN4D/Subject2_Aude/INF_PunchingKicking_S2_01`）完整 956 帧均在 Python/C++ 中完成，无 NaN 或 MuJoCo 数值异常；T17 的最低/结束骨盆高度分别为 Python `0.762/0.898 m`、C++ `0.769/0.897 m`。
- `punchboxing_kick.*` 是来自 `Transitions/mazen_c3d` 的另一条 375 帧高动态动作，只保留为补充验证，不再标记为 T17。

这里采用名义参数，不施加训练时的随机推力、摩擦、编码器偏置或质心扰动。
