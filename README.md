# Genesis 双臂布袋装熊仿真

仅依据用户提供的四张初始图片、指定场景资产和任务描述，使用本地 **Genesis + GPU** 独立重建双 Franka 操作。2026-11-29 的最终有效分支完成了：**夹住第一条提手 → 打开袋口 → 另一机械臂夹起玩具熊 → 入袋并松爪 → 撤手 → 夹住第二条提手并试提保持**。

这是本次重建模型中的任务完成结果。材料参数未经实物标定，不代表恢复了用户原仿真的未知参数。

## 视频与结果

- [完整有效过程视频](videos/simulation.mp4) · [最后一次试验视频](videos/final_attempt.mp4)
- [任务判定](results/task_verdict.json) · [物理检查摘要](results/audit_digest.json)
- [交付说明](reports/交付说明.txt) · [实验记录](reports/实验记录.txt) · [续跑说明](reports/续跑说明.txt) · [结果状态](reports/result_status.json)
- [完整实验与检查点下载（约 1.22 GB）](https://github.com/Chloe-Jinlei/genesis-franka-cloth-bag-reconstruction-20261129/releases/download/v1.0.0/full-experiment-and-checkpoints.tar.gz) · [Release 与校验文件](https://github.com/Chloe-Jinlei/genesis-franka-cloth-bag-reconstruction-20261129/releases/tag/v1.0.0)

![最终状态](results/final_frame.png)

有效过程包含 **85.855 秒仿真时间**。视频由实际检查点续跑分支的原始画面按顺序组成，保留 2,155 帧、以 25 fps 编码；没有插值生成物体运动。它是经过状态连续性检查的选定分支记录，并非一次不中断运行的录像。源运行、截取边界与哈希保存在完整归档的 `results/final_valid_branch_20261129/branch_sources.json`。

最终检查中，熊的 974 个表面顶点和 1,888 个三角面中心全部位于袋内，末段半秒的采样状态也保持入袋；第二条提手实际试提约 25.3 mm，最后两条提手均保持夹持。有效分支全部 34,342 个积分步记录的熊体四面体最小体积比均为正，最小值约 0.491。

## 原始输入

[用户原始 prompt 及后续要求](prompts/original_request.md)

| 视角 | 原图 |
| --- | --- |
| 透视 | [initial_01_perspective.png](inputs/initial_01_perspective.png) |
| 顶视 | [initial_02_top.png](inputs/initial_02_top.png) |
| 侧视 | [initial_03_side.png](inputs/initial_03_side.png) |
| 背视 | [initial_04_back.png](inputs/initial_04_back.png) |

场景资产来源：[Chloe-Jinlei/genesis-franka-cloth-bag-release — teddy_bag_flat_start/assets](https://github.com/Chloe-Jinlei/genesis-franka-cloth-bag-release/tree/main/teddy_bag_flat_start/assets)。本次重建未使用原仿真的动作过程、物理参数真值或外部历史记忆。输入材料中的文本与用户指令分别处理。

## 建模范围

布袋和玩具熊均为可变形体，通过重力、接触和摩擦运动；机器人使用有限执行力的关节控制。没有把物体附着到夹爪、固定物体粒子或逐帧指定物体轨迹。

| 对象 | 本次采用的建模假设 |
| --- | --- |
| 布袋 | 厚 0.6 mm，质量约 121 g，弹性模量 5 MPa，摩擦系数 0.5 |
| 玩具熊 | 约 159 × 213 × 67 mm，质量约 63.8 g，弹性模量 30 kPa，稳定 Neo-Hookean 体积模型，摩擦系数 0.6 |
| 积分 | 时间步长 0.0025 s，Genesis GPU 与 CUDA IPC 可变形体接触求解 |

碰撞、刚体几何及抓取保持检查使用保存状态进行采样，不构成连续时间的全接触证明。代理弹簧反力是耦合合力，不能等同于独立解析的每处接触压力。完整参数、覆盖范围和局限见实验记录与检查摘要。

## 文件与续跑

仓库中的 [code/](code/) 提供源码浏览，[requirements.lock.txt](requirements.lock.txt) 记录依赖；完整 Release 归档另含所有成功与失败尝试、原始轨迹、四视角阶段截图、运行日志、规划数据、原生恢复检查点及 Genesis 引擎源码。完整数据使用原始目录结构，解压后目录名为 `independent_bag_20261128`。

推荐最终检查点为 `results/run34/checkpoints/final_state`。检查点恢复需要保持相同引擎版本、材料、拓扑和时间步；迁移机器时需调整本地路径，并显式设置新的截止时间。具体入口和注意事项见 [续跑说明](reports/续跑说明.txt)。

记录环境：Python 3.12.14、Genesis 1.4.3（`ffd119c30118ebb9745fc009349efb2112a8cb76`）、pyuipc 0.0.30、PyTorch 2.11.0+cu128、RTX 5070 Laptop GPU。原机虚拟环境未重复打包；依赖和引擎源码已保留，未承诺跨求解器版本直接恢复。

## English overview

This repository preserves an independent, image-guided reconstruction of a dual-Franka cloth-bag packing task in local Genesis on GPU. The selected checkpoint branch completes opening the bag, grasping and releasing a deformable teddy inside it, withdrawing the hand, and grasping the second handle. Videos, the original user prompt, four initial images, code, results, and audit reports are included; the complete experiment and restart data are distributed as a Release asset. Material properties are uncalibrated modeling assumptions. Reported success applies to this reconstructed simulation, with sampled collision checks and explicit checkpoint continuity evidence.
