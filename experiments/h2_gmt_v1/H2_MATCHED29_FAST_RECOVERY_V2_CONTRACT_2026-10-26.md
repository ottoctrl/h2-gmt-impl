# H2 Matched29 Fast Recovery V2：231.5k → 331.5k 训练合同

> 日期：2026-10-26（Asia/Shanghai）  
> 状态：批准启动  
> 目标：从 robust `model_231500.pt` 续训 100,000 iterations，在保留成熟 GMT 跟踪能力的前提下，补齐已有真机证据直接支持的 Phase 0 差距。

## 1. 固定身份

- 任务：`Unitree-H2-GMT-Matched29-Fast-Recovery-V2`
- experiment：`h2_gmt_matched29_fast_recovery_v2`
- seed：42
- 并行环境：3840
- 母 checkpoint：
  `rl_training/mjlab/logs/rsl_rl/h2_gmt_real_obs_31_h2_mocap_matched29_sim2real_robust_v1/2026-10-20_22-52-36_matched29_sim2real_robust_resume187500_to237500_seed42_from188500/model_231500.pt`
- 母 checkpoint SHA256：
  `c3aa3dcd1e524a72e3cf2c49b6851e9ef685867acc3a43b10b524ffc90292c09`
- checkpoint 内 iteration：231500
- checkpoint optimizer LR：`1.1390625e-4`
- 目标 checkpoint：`model_331500.pt`
- `max_iterations=331501`
- 保存间隔：500 iterations
- 日志：TensorBoard event + 独立文本日志 + supervisor 日志

## 2. 保持不变的合同

- 动作语义保持 `q_des = q_ref + scale * action`。
- 不迁移 80k FullTarget 的 `q_default + action` 语义。
- actor/critic 网络、31 DoF 顺序、观测维度与历史结构保持 231.5k 合同。
- 数据集、family-balanced/adaptive sampling、奖励和 termination 保持 231.5k 合同。
- PPO 保持 5 epochs、4 minibatches、adaptive LR、entropy coefficient 0.01。
- 物理 200 Hz，策略 50 Hz，24 steps/rollout。

## 3. 继承自 231.5k 的随机化

- reset q：±0.04 rad；dq：±0.20 rad/s。
- root position：±(0.02, 0.02, 0.015) m。
- root RPY：±(0.04, 0.04, 0.08) rad。
- root linear velocity：±(0.12, 0.12, 0.05) m/s。
- root angular velocity：±(0.12, 0.12, 0.18) rad/s。
- IMU mount roll/pitch bias：±2°。
- foot friction：0.2–1.5。
- encoder bias：±0.025 rad。
- base COM：x/y ±0.04 m，z ±0.05 m。
- 全连杆质量与惯量：`pseudo_inertia alpha=(-0.025, 0.025)`；质量和惯量共同缩放约 `0.951–1.051`。
- Kp scale：0.9–1.1；Kd scale：0.85–1.15。
- effort limit scale：0.9–1.1。
- joint friction scale：0.5–1.5。

说明：231.5k 已经包含全连杆质量和惯量约 ±5% 随机化。本训练不再叠加第二套质量/惯量事件。

## 4. V2 新增因素

### 4.1 真实 Phase 0 episode

- 25% episode 使用 Phase 0。
- 该类 episode 强制从动作 frame 0 开始。
- 保持首帧 2–3 秒，期间关节 reference、未来窗口、根速度和足端速度 reference 均静止。
- 其余 75% episode 保持原随机起点。
- 关闭 80% rewind；不启用 failure adaptive sampling。

### 4.2 真实首帧姿态

Phase 0 episode 从三次真机日志对应的相对 H2_loop 首帧 RPY 偏移中等概率采样：

```text
(0.047951881, 0.075804157, 0.0) rad
(0.043862487, 0.064256525, 0.0) rad
(0.041562738, 0.056288143, 0.0) rad
```

Phase 0 在三个实测偏移上仅叠加 `(±0.006, ±0.006, ±0.010) rad`
的小抖动；非 Phase 0 episode 继续使用 231.5k 的完整 reset RPY 噪声。

### 4.3 左右踝 Phase 0 等效响应

|关节|低频增益|时间常数|附加离散延迟|
|---|---:|---:|---:|
|left ankle roll|0.7304|87.5 ms|2 policy frames|
|left ankle pitch|0.8876|64.1 ms|2 policy frames|
|right ankle roll|0.9380|74.3 ms|0 frames|
|right ankle pitch|0.9696|51.2 ms|1 frame|

- 上述响应仅在 Phase 0 激活。
- 每个 episode 的 Phase 0 control authority 再乘 0.95–1.05。
- 离开 Phase 0 后直接恢复原 residual target 路径。
- 数值来自原始 400 Hz 激励/观测的低频描述，只作为窄范围训练代理，不解释为电机内部参数。

### 4.4 短目标延迟

- 0 帧：70%。
- 1 帧：28%。
- 2 帧：2%。
- 每个 episode 采样一次。
- 延迟只在 Phase 0 保持阶段生效；普通轨迹跟踪保持 231.5k 的零延迟目标路径。

## 5. 明确排除

- 不加入 FullTarget direct policy I/O。
- 不加入 Kp 0.5–1.5、Kd 0.5–2.0 的宽范围。
- 不加入 20% 极端单侧 tail。
- 不加入 failure sampling、failure rewind、单侧 1.5 kg payload。
- 不同时加入地面倾斜、脚几何、contact solref 和大 push 新课程。
- 不修改 reward 语义或网络结构。

## 6. 恢复与监督

- supervisor 只接受本 experiment、指定 run family 下的 finite checkpoint。
- 若没有可用的新 lineage checkpoint，只回退到固定的 `model_231500.pt`，绝不 fresh start。
- 文本日志 20 分钟无更新时停止并从最新 finite checkpoint 恢复。
- supervisor 收到 INT/TERM 时同步停止训练子进程。
- smoke experiment 与正式 selector、GMTStudio 均隔离。

## 7. 评测约束

训练存活不作为唯一指标。后续 milestone 至少比较：

- clean joint/foot/root tracking；
- root orientation 与 XY 漂移；
- foot slip；
- Phase 0 姿态是否持续发散；
- q_des、力矩和关节速度峰值；
- 真实首帧与左右踝响应条件下的恢复时间。

本合同记录的是启动时的实际意图。训练 run 保存的 `params/env.yaml`、`params/agent.yaml`、checkpoint 和源码 diff 是实际行为的最终证据。

## 8. 启动记录

- 启动时间：2026-10-26 15:41:44 +0800。
- 首个宽分布 run：`2026-10-26_15-41-51_matched29_fast_recovery_v2_from231500_to331500_seed42_resume231500`，在约 232k 停止并保留审计。
- 正式窄分布 run family：`matched29_fast_recovery_v2_narrow_from231500_to331500_seed42`，固定从干净的 231500 重启。
- 启动前用 16 个环境完成一次隔离 smoke 更新：从 231500 恢复并成功生成 231501，无 NaN。
- 正式训练确认恢复了 GMT adaptive sampling 与 optimizer learning rate `1.1390625e-4`。
- 首个宽分布版本检查时已到 231518；Mean reward 54.85，Phase 0 active fraction 0.1038，target delay mean 0.2718 frames。
- TensorBoard event、文本日志和 watchdog 均已产生；GMTStudio 已注册为 live training。
- 旧 FullTarget Linear V5 训练及其 systemd 自启动单元已停止，GPU 仅保留本训练和桌面服务。
- 独立 CPU watcher 在 236500 起每 5000 iterations 导出一次 ONNX，执行 PyTorch/ONNX parity，并更新 `policy_sim2sim_compare` 的 Fast Recovery 最新里程碑入口；历史导出按 iteration 独立保留。
