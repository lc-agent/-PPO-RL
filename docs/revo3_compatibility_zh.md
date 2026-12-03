# Revo3 模型适配说明

已接入 **`Revo3_Reorient`：Revo3 右手 21 自由度掌内方块翻转**，并在服务器 `braincorl` 中完成 1024 个环境、10 轮 PPO 和实时策略刷新验证。
完整启动命令见 [Revo3 掌内 RL 训练](revo3_training_zh.md)。当前 SIM 任务所需文件已经齐全。

检查来源：`/home/lwc/revo3_g7_minimal_20261118/ros_ws/src/brainco_revo3_ros2/revo3_description/`。
左右手及对应 ROS URDF 均已检查，所有网格引用可解析到存在的文件。

| 项目 | Revo3 URDF | 当前 Wuji 任务 |
|---|---|---|
| 可转动关节 / 动作维度 | 21 个 revolute 关节 | 20 维动作 |
| 拇指 | CMP、CMR、MCP、PIP、DIP，共 5 个 | 4 个 |
| 其余每指 | MPR、MCP、PIP、DIP，共 4 个 | 4 个 |
| mimic 耦合 | 未声明 | 按 Wuji 的执行器配置 |
| 模型命名 | `right_thumb_CMP_joint` 等 | `right_finger1_joint1` 等任务名 |

`revo3_right.urdf` 有 21 个转动关节和 36 个固定关节，58 个 link。
ROS 版本少一个用于挂接的固定关节和根 link，转动关节仍为 21 个。
URDF 中未声明 transmission，因此运动学上的 21 个转动关节能否全部独立驱动，仍需与硬件控制接口核对。

完整描述目录及许可证已复制到 `src/wuji_mjlab/assets/robots/revo3/data/description/`，运行时不再依赖仓库外的 ROS 目录。

这份 Revo3 不能只替换模型文件后直接加载原 Wuji 策略。现在新增了独立任务和 21 维执行器配置，保留源 URDF 的关节名称、轴、限位、惯量及网格；连杆另有任务所需的别名。模型转换记录在 `data/asset_manifest.json`。

## 已完成的 SIM 适配

1. 转换全部 21 个转动关节，新增 21 个位置执行器；动作顺序与模型关节顺序一致。
2. 使用提供的 `pad_tips_v2.json` 设置五个指尖位置，并核对它绑定的 URDF SHA256。
3. 设置掌面朝上、固定手掌、自由方块；重力和物体碰撞正常开启。
4. 为训练配置掌面盒体、指节胶囊和指腹球体碰撞代理，避免将复杂 CAD 网格直接作为训练接触面。
5. 根据 Revo3 几何重新拟合并经过物理稳定后的初始抓取姿态；配置 50 Hz 控制、奖励、终止条件及小幅重置噪声。
6. 配置独立 PPO 实验 `revo3_reorient`，支持训练期间自动刷新浏览器中的策略。

原 URDF 的 effort 和 velocity 为零，当前使用明确写入 `data/simulation_defaults.json` 的仿真驱动参数：Kp=2.0、Kd=0.08、每关节力矩上限 0.5 Nm。这些与碰撞代理共同构成当前 SIM 训练基线。

已验证源 URDF 与 MuJoCo 指尖正运动学一致、全部关节限位及质量保持一致、零动作时重力下持块 5 秒通过，以及 GPU PPO 能正常更新和保存 21 维策略。短训练仅验证流程跑通，尚不代表掌内翻转策略收敛。
