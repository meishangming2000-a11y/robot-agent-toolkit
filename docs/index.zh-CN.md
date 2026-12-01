# 文档入口

[English](index.md) · [项目首页](../README.zh-CN.md)

按你想完成的事情选择入口。

| 你想做什么 | 从这里开始 | 得到什么 |
| --- | --- | --- |
| 先看看机械臂怎样使用工具 | [第一次运行](getting-started.zh-CN.md) | 本地演示、录像和 HTML 报告 |
| 让编程助手选择动作 | [Agent 操作指南](agent-guide.zh-CN.md) | 每次观测、决策和任务结果的记录 |
| 采集图像／状态／动作数据 | [数据指南](demonstrations.zh-CN.md) | 一条示范、文件清单和回放检查 |
| 连续进行多次采集 | [有次数上限的批量采集](demonstrations.zh-CN.md#有次数上限的批量采集) | 含每次尝试及其结果的索引 |
| 了解检查过程 | [回放与结果检查](demonstrations.zh-CN.md#怎样看检查结果) | 检查命令和结果字段的含义 |
| 添加或修改任务 | [参与开发](../CONTRIBUTING.md) | 开发环境、测试和任务组成要求 |

## 工具任务

quickstart 提供 `hammer_button`、`wrench_turn` 和 `tweezers_transfer`
三个任务，也有对应的编程助手操作入口。其他工具任务使用[数据指南](demonstrations.zh-CN.md)
中的采集入口。不同任务有各自的 ID、场景和检查条件。

### 锤子

- **按压弹簧按钮** — `hammer_button`：持锤按压按钮，再撤离。[物理任务说明（英文）](task-contract.md)。
- **敲击鸡蛋** — `legacy_hammer_egg`：持锤敲击可破裂的鸡蛋。[任务与采集命令（英文）](legacy-hammer-egg.md)。

### 螺丝刀

- **转动槽轮** — `screwdriver`：抓取螺丝刀、啮合槽轮、转动并退出。[任务与采集命令（英文）](screwdriver.md)。

### 镊子

- **搬运小物体** — `tweezers_transfer`：quickstart 中的弹簧镊任务。[物理任务说明（英文）](tweezers-contract.md)。
- **使用长弹簧镊** — `long_tweezers_transfer`：夹取、搬运和释放物体，全程持有工具。[任务与采集命令（英文）](long-tweezers.md)。

### 扳手

- **转动螺母** — `wrench_turn`：quickstart 中的套筒扳手任务。[物理任务说明（英文）](wrench-contract.md) · [Agent 操作说明（英文）](wrench-autonomy.md)。
- **重新啮合，再次转动** — `two_pass_wrench`：用活动扳手完成两次转动。[任务与采集命令（英文）](two-pass-wrench.md)。

## 数据与开发参考

- [示范数据](demonstrations.zh-CN.md)：采集方法、文件结构、时序和 Python 读取示例。
- [Agent 技能](../.agents/skills/dexhand-tool-use/SKILL.md)：运行时流程、观测与动作交互、记录规则。
- [检查工具（英文）](validation.md)：数据检查和独立物理回放。
- [机器人资产来源（英文）](robot-provenance.md)和[第三方许可](../THIRD_PARTY_NOTICES.md)：版本、许可证与署名。
- [扫描工具流程（英文）](scanned-tool-data.md)：为网格工具任务准备单独提供的扫描资产。

需要帮助时，可以[提交 issue](https://github.com/meishangming2000-a11y/robot-agent-toolkit/issues)，
附上任务 ID、运行命令、Python 版本和相关终端输出。
