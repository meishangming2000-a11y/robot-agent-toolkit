# Robot Agent Demo

让 coding agent 在仿真中操作机械臂和灵巧手，使用工具完成任务，并保存可回放的操作示范。

项目基于 MuJoCo、Panda 机械臂和 Shadow Hand，提供动作接口、内置演示、数据记录和物理结果检查。

[English](README.md) · [Agent 操作指引](.agents/skills/dexhand-tool-use/SKILL.md) · [数据接口](docs/demonstrations.md)

![机械臂与灵巧手的工具操作示例](media/toolkit.png)

## 可以做什么

- 让 coding agent 查看图像和机器人状态，选择抓握、移动和工具操作动作。
- 直接运行内置参考控制器，观察完整任务过程。
- 保存 RGB、状态、动作和检查结果，输出视频与报告。
- 重放已记录的动作，核对执行结果。

| 工具 | 操作示例 |
| --- | --- |
| 锤子 | 按压按钮、敲击鸡蛋 |
| 螺丝刀 | 转动槽轮并退出 |
| 镊子 | 夹取、搬运和释放小物体 |
| 扳手 | 转动螺母，重新啮合后继续转动 |

## 快速运行

需要 Python 3.12 和可用的 OpenGL 环境；已在 Windows 上验证。在仓库目录运行：

```sh
python quickstart.py --task all
```

命令会建立 `.venv`、安装依赖、下载固定版本的公开机器人模型，再运行锤子、扳手和镊子的内置演示，输出带视频的 HTML 报告。

环境准备好后，可以单独采集螺丝刀示范并重放检查。每次使用新的输出目录：

```sh
.venv/Scripts/python.exe -m dexhand_agent.migration_collection --task screwdriver --output runs/screwdriver_demo --video
.venv/Scripts/python.exe tools/check_migration.py runs/screwdriver_demo
```

在 macOS/Linux 上，将 `.venv/Scripts/python.exe` 换为 `.venv/bin/python`。

## 让 coding agent 操作

在 coding agent 中打开仓库，给它一个目标，例如：

```text
读取 .agents/skills/dexhand-tool-use/SKILL.md，完成一次 wrench_turn 示范。
每次先查看新观测再选择动作，保存录像、动作记录和任务结果。
```

## 文档与许可

[任务说明](docs/task-contract.md) · [动作与数据记录](docs/demonstrations.md) · [机器人资产来源](docs/robot-provenance.md) · [参与开发](CONTRIBUTING.md)

原创代码和文档采用 [MIT](LICENSE)。公开机器人模型由工具按固定版本下载，保留各自的 [第三方许可与署名](THIRD_PARTY_NOTICES.md)。
