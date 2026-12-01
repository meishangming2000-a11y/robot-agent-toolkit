# 运行第一个工具演示

[English](getting-started.md) · [文档入口](index.zh-CN.md)

本指南先运行内置扳手控制程序，让你看到完整操作、录像和报告，再进入在线 agent 操作。

## 1. 准备环境

安装 Git 和 **Python 3.12**，在终端确认当前 Python 版本：

```sh
python --version
```

需要可用的 OpenGL 桌面图形环境；桌面运行已在 Windows 上验证。首次运行需要联网，
用于安装 Python 依赖和下载约 36 MB 的固定版本公开机器人资产。后续运行会复用环境并校验资产。

如果 Windows 上的 `python` 指向其他版本，可在下一步使用 `py -3.12`。
macOS/Linux 请使用指向 Python 3.12 的命令，例如 `python3.12`。

## 2. 下载项目并运行演示

```sh
git clone https://github.com/meishangming2000-a11y/robot-agent-toolkit.git
cd robot-agent-toolkit
python quickstart.py --task wrench_turn
```

quickstart 会建立 `.venv`，安装项目和录像依赖，检查机器人模型文件，再运行参考控制程序。
终端会显示准备和运行过程，最后打印以 `Report:` 开头的报告路径。

运行这个内置程序不需要编程助手账户。希望由 agent 决策时，再进入[Agent 操作指南](agent-guide.zh-CN.md)。

## 3. 打开报告

在浏览器中打开终端实际打印的 `Report:` 路径。每次运行都会新建一个目录：

```text
runs/quickstart-<时间>-<编号>/
├── report.html       # 录像与实测任务结果
├── episode.mp4       # 仿真录像
├── summary.json      # 实测任务结果
└── steps/            # 观测、动作与执行结果
```

报告用于查看扳手操作过程和实测结果。终端退出状态也会反映参考程序是否成功完成任务。

这些文件方便审阅一次工具操作。需要同步的图像／状态／动作数据集时，继续阅读[数据采集指南](demonstrations.zh-CN.md)。

## 尝试其他演示

仍然在仓库目录运行：

```sh
python quickstart.py --task hammer_button
python quickstart.py --task tweezers_transfer
python quickstart.py --task all
```

`all` 会运行 quickstart 的三个任务，并打印汇总报告路径。各任务报告位于对应子目录。
[其他工具任务](index.zh-CN.md#工具任务)有各自的采集命令。

quickstart 默认自动生成新输出目录。使用 `--output` 指定路径时，请选择尚不存在的目录，保留之前的记录。

## 后续命令使用项目环境

quickstart 会自动准备环境。后续采集和检查工具，请在仓库根目录使用该环境的 Python：

| 平台 | 项目 Python |
| --- | --- |
| Windows | `.venv/Scripts/python.exe` |
| macOS/Linux | `.venv/bin/python` |

数据与任务指南中的命令采用 Windows 路径；macOS/Linux 将其替换为 `.venv/bin/python`。
采集与检查使用同一个环境。

Linux 无桌面运行时，可参考 [CI 图形配置](../.github/workflows/checks.yml)中的 OSMesa 系统依赖
和 `MUJOCO_GL=osmesa` 设置；该配置用于无窗口渲染检查。

接下来可以[让 agent 操作](agent-guide.zh-CN.md)、[采集数据](demonstrations.zh-CN.md)，
或[选择工具任务](index.zh-CN.md#工具任务)。
