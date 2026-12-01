# Robot Agent Toolkit

让编程助手操作仿真机械臂和灵巧手，使用工具完成任务，并生成可回放的操作示范。

项目基于 MuJoCo、Panda 机械臂和 Shadow Hand。你可以先运行内置演示，再让 agent 根据观测选择动作，也可以采集图像和控制记录，用于自己的数据流程。

[快速开始](#快速开始) · [Agent 操作指南](docs/agent-guide.zh-CN.md) · [数据采集指南](docs/demonstrations.zh-CN.md) · [English](README.md)

[![检查状态](https://github.com/meishangming2000-a11y/robot-agent-toolkit/actions/workflows/checks.yml/badge.svg)](https://github.com/meishangming2000-a11y/robot-agent-toolkit/actions/workflows/checks.yml)
[![许可证：MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

![Panda 机械臂和 Shadow Hand 在仿真中持扳手转动螺母](media/wrench-reference.png)

*内置扳手演示，由参考控制程序操作。[图片来源](media/toolkit-sources.json)。*

<details>
<summary>查看更多工具操作画面</summary>

![锤子、扳手与弹簧镊的操作示例，图中标明各自的控制来源](media/toolkit.png)

锤子画面来自编程助手的在线操作；扳手和弹簧镊画面来自参考控制程序。[查看工具任务](docs/index.zh-CN.md#工具任务)。

</details>

## 可以做什么

- **运行演示**：用随项目提供的控制程序，观察完整工具操作。
- **让 agent 操作**：让编程助手读取图像和机器人状态，选择下一步动作。
- **采集和检查数据**：保存图像、状态、动作和任务结果，再回放控制记录进行核对。

## 快速开始

准备 **Python 3.12**、Git 和可用的 OpenGL 环境。桌面运行已在 Windows 上验证。

```sh
git clone https://github.com/meishangming2000-a11y/robot-agent-toolkit.git
cd robot-agent-toolkit
python quickstart.py --task wrench_turn
```

首次运行会建立 `.venv`、安装依赖并下载固定版本的公开机器人模型，然后运行内置扳手控制程序。这个演示不需要模型账户。

打开终端打印的 `Report:` 路径，即可查看录像和任务结果。每次运行都会在 `runs/` 下新建目录。

[第一次运行的详细步骤](docs/getting-started.zh-CN.md) · [运行全部三个内置演示](docs/getting-started.zh-CN.md#尝试其他演示)

## 让编程助手操作

完成 quickstart 后，在 Codex 中打开仓库，给它一个目标：

```text
读取 .agents/skills/dexhand-tool-use/SKILL.md，完成一次 wrench_turn 示范。
每次先查看新观测，再选择动作。
保存录像、动作记录和实测任务结果。
```

agent 读取图像和仿真状态，选择动作并检查执行结果。运行时会记录它的决策，以及调用过的局部控制程序。

[按步骤使用 agent](docs/agent-guide.zh-CN.md)。

## 采集示范数据

需要图像、状态和动作配对的数据，可以从[螺丝刀采集示例](docs/demonstrations.zh-CN.md#采集一条螺丝刀示范)开始：运行采集命令、独立回放检查，再用 Python 查看记录。

[数据指南](docs/demonstrations.zh-CN.md)还说明了批量采集、输出文件，以及学生输入和仿真审计数据的区别。

## 查看工具任务

| 工具 | 操作示例 | 说明 |
| --- | --- | --- |
| 锤子 | 按压按钮；敲击鸡蛋 | [锤子任务](docs/index.zh-CN.md#锤子) |
| 螺丝刀 | 转动槽轮并退出 | [螺丝刀](docs/screwdriver.md) |
| 镊子 | 夹取、搬运和释放小物体 | [镊子任务](docs/index.zh-CN.md#镊子) |
| 扳手 | 转动螺母；重新啮合后再次转动 | [扳手任务](docs/index.zh-CN.md#扳手) |

## 文档与许可

[文档入口](docs/index.zh-CN.md) · [提问或反馈](https://github.com/meishangming2000-a11y/robot-agent-toolkit/issues) · [参与开发](CONTRIBUTING.md)

原创代码和文档采用 [MIT](LICENSE)。下载的机器人与工具资产保留各自的[第三方许可与署名](THIRD_PARTY_NOTICES.md)。
