# 用户原始任务 prompt

以下代码块保留用户任务正文；它是本实验的输入记录。

```text
这个任务独立完成，不要参考任何历史记忆。现在我给你4张同一仿真初始状态的但是不同视角的images,我已经有这个仿真的所有过程和数据和物理属性，但你没有，你现在只有我给你的场景的assets[https://github.com/Chloe-Jinlei/genesis-franka-cloth-bag-release/tree/main/teddy\_bag\_flat\_start/assets](https://github.com/Chloe-Jinlei/genesis-franka-cloth-bag-release/tree/main/teddy_bag_flat_start/assets)和4张initial images以及我给你的对于这个仿真的描述：用本地有的仿真器genesis，和GPU做仿真，要先夹取布袋子的一个带子，使得把布袋子的袋口被打开，然后另一个机械臂去夹取玩具熊，对准打开的布袋子袋口，然后把玩具熊放进布袋子里，最后再夹取另一个布袋子的带子，仿真结束。仿真的结果和过程要符合物理世界的规律，布袋子和玩具熊的物理属性也要符合物理世界规律 。
```

资产来源：[用户指定的 assets 目录](https://github.com/Chloe-Jinlei/genesis-franka-cloth-bag-release/tree/main/teddy_bag_flat_start/assets)。

## 同时提供的四张初始图片

上传文件保持原始图像字节，没有重画或修改。原始消息展示顺序为 back → side → top → perspective。

| 原文件名 | 视角 | 仓库文件 |
| --- | --- | --- |
| `initial_04_back.png` | 后视 | [图片](../inputs/initial_04_back.png) |
| `initial_03_side.png` | 侧视 | [图片](../inputs/initial_03_side.png) |
| `initial_02_top.png` | 俯视 | [图片](../inputs/initial_02_top.png) |
| `initial_01_perspective.png` | 透视 | [图片](../inputs/initial_01_perspective.png) |

后续时间与执行要求见 [followup_requests.md](followup_requests.md)。不包含应用自动注入的工具、项目或系统说明。
