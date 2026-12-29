# H2 GMT

Unitree H2 的全身参考动作跟踪器。策略以 50 Hz 读取全身参考轨迹和机器人自身状态，输出 31 个关节的位置修正。可在 MJLab 中训练，也可通过 ONNX 在原生 MuJoCo 中回放。

[![H2 GMT 276.5k · 六段全身跟踪 · 35.28 秒](docs/media/h2-gmt-tracking.jpg)](https://github.com/ottoctrl/h2-gmt-impl/raw/refs/heads/main/docs/media/h2-gmt-tracking.mp4)

[▶ 播放 H2 GMT 276.5k · 六段全身跟踪 · 35.28 秒](https://github.com/ottoctrl/h2-gmt-impl/raw/refs/heads/main/docs/media/h2-gmt-tracking.mp4)

从 20 条候选中选了六条验证动作，每段从其起点连续回放。

| 起点 | 动作 | 验证集 clip |
|---|---|---:|
| 0:00 | 过肩投掷 | 75 |
| 0:05.80 | 开合跳 | 53 |
| 0:15.68 | 俯身搬箱姿态 | 69 |
| 0:20.36 | 倒走 | 25 |
| 0:25.04 | 蹲起 | 4 |
| 0:30.96 | 原地纵跳 | 44 |

紫色模型显示输入的全身参考动作，原色机器人显示 ONNX 策略在 MuJoCo 中的实际表现。两者横向错开以便对照，视频按原速播放。

## 策略怎么控制机器人

每个控制时刻，策略读取角速度、重力方向、关节位置与速度、上一拍动作、状态估计辅助量，以及包含未来第 5、10、20 帧的参考命令。时间卷积编码 10 帧本体历史，结合当前观测预测关节修正。导出策略输入共 1228 维。控制器按关节缩放修正量，加到对应参考关节角上，再由关节 PD 执行。最远的参考帧需要提前 0.4 秒可用。

训练使用 RSL-RL 的 PPO。MJLab 从 2810 条动作中采样参考片段，并行仿真机器人执行策略后的状态，利用跟踪奖励更新策略。部署时只运行 actor。这里的输入是完整参考动作，不能直接给策略输入五个孤立的笛卡尔点。

## 已包含的 ONNX 策略权重

| 策略 | ONNX 文件 | 大小 | 说明 |
|---|---|---:|---|
| **H2 GMT 276.5k（默认主线 / 教师）** | [`deploy/h2_matched29_fast_recovery_v2_276500/policy.onnx`](deploy/h2_matched29_fast_recovery_v2_276500/policy.onnx) | 2.10 MB | 视频展示与默认回放权重 |
| H2 GMT 281.5k | [`deploy/h2_matched29_fast_recovery_v2_281500/policy.onnx`](deploy/h2_matched29_fast_recovery_v2_281500/policy.onnx) | 2.10 MB | 同系列对照权重 |
| H2 TCN v2.3 80k | [`deploy/h2_tcn_v23_80000/policy.onnx`](deploy/h2_tcn_v23_80000/policy.onnx) | 2.09 MB | 早期 TCN 基线 |

## 回放与训练

以下命令在仓库根目录执行。默认回放使用曾作为 H2 教师的 276500 权重。另保留同系列的 281500 权重，可在相同动作上对照。

```bash
./scripts/play-h2 --headless --no-realtime --max-steps 150
./scripts/play-h2 --onnx deploy/h2_matched29_fast_recovery_v2_281500/policy.onnx --headless --no-realtime --max-steps 150
./scripts/play-h2
./scripts/train-h2 --env.scene.num-envs=8 --agent.max-iterations=1
```

最后一条会新建一次训练并完成一次 PPO 更新。正式训练通过同一脚本调整环境数与训练轮数。保留的训练权重和原始超参数在 `rl_training/mjlab/logs/rsl_rl/h2_gmt_matched29_fast_recovery_v2/`，已导出的策略在 `deploy/`。旧版 80k 回放工具在 `deploy/h2_tcn_v23_80000/`。控制端模型在 `deploy/model31/`。

## 迁移到另一台机器

Git 保存代码、配置与校验清单。训练动作、检查点、ONNX、部分模型资产和打包的 Python 环境随本地目录复制。目标机需要兼容的 Linux x86-64 系统，GPU 训练还需要可用的 NVIDIA 驱动。先在源机执行第一条，再在目标机仓库根目录执行后两条。

```bash
rsync -a --exclude='/.h2-env/' h2-gmt-impl/ user@host:~/Workspace/h2-gmt-impl/
./scripts/restore-environment
./scripts/play-h2 --headless --no-realtime --max-steps 150
```

恢复脚本先验证 [本地资产校验清单](local-assets.sha256)，然后在新路径解包环境。默认回放路径和训练路径均以本仓库为根目录。已在本机隔离原工作区验证两份策略各 150 步以及一次 PPO 更新，跨机器运行仍取决于驱动和系统兼容性。
