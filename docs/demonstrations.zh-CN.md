# 采集和读取示范数据

[English](demonstrations.md) · [文档入口](index.zh-CN.md)

本指南运行内置工程控制程序，记录一条示范，再通过新的物理回放检查文件和任务结果。
先从螺丝刀开始：场景随项目提供，机器人资产由 quickstart 准备。

## 采集一条螺丝刀示范

先完成[quickstart](getting-started.zh-CN.md)，然后在仓库根目录使用项目环境运行：

```sh
.venv/Scripts/python.exe -m dexhand_agent.migration_collection --task screwdriver --output runs/screwdriver_demo --video
.venv/Scripts/python.exe tools/check_migration.py runs/screwdriver_demo --output runs/screwdriver_check.json
```

macOS/Linux 将 `.venv/Scripts/python.exe` 换成 `.venv/bin/python`。
示范目录和检查报告都应使用新路径。再次尝试时换一个名称，以保留已有记录。

第一条命令记录参考示范。第二条检查文件校验值、数据对齐、任务资格和独立动态回放。
查看输出 JSON 与退出状态；最终的 `accepted` 字段综合这些检查。

## 示范目录里有什么

```text
runs/screwdriver_demo/
├── manifest.json     # 数据结构、文件校验值、来源版本与结果
├── images/           # 原始学生视角 RGB 图像
├── chunks/           # 分块保存的对齐 NPZ 数据
├── model.mjb         # 本回合使用的编译模型
├── validation.json   # 采集时的数据检查结果
├── audit/            # 物理采样、原始控制和回放证据
└── episode.mp4       # 使用 --video 时保存的预览录像
```

schema 按顺序列出关节和执行器名称。移动示范时，完整保留清单、模型、图像、数据块和审计文件。

### 查看学生可见的数据行

```python
from dexhand_agent.vla_data import iter_episode_rows

row = next(iter_episode_rows("runs/screwdriver_demo"))
print(row["image"].shape)
print(row["state"].shape, row["action"].shape)
print(row["instruction"])
```

reader 会先校验记录，再返回数据行。这个例子用于查看字段；筛选训练样本时，还要确认结果被接受，且属于所需的训练划分。

| 字段 | 含义 |
| --- | --- |
| `image` | 动作执行前的 RGB 图像，`uint8` 数组 |
| `state` | 31 个机器人关节位置，单位为弧度，顺序见 `schema.joint_names` |
| `action` | 27 个绝对执行器目标，reader 返回 `float32`，顺序见 `schema.actuator_names` |
| `time_s`、`dt` | 观测时间与控制间隔，单位为秒 |
| `task`、`instruction` | 任务 ID 与语言目标 |

这个采集器的每个动作持续 50 毫秒，每秒记录 20 行控制；每个完整数据行对应 25 个 500 Hz 物理步。
原始数据块另行保留控制精度与逐物理步记录，供审计使用。图像尺寸以每条示范的 `image_shape` 为准。

关节状态和执行器目标的排列、维数不同。手部耦合执行器也有各自的目标含义，应按清单和任务代码读取，不能把动作直接当作关节位置增量。

仿真真值、接触信息、控制器记忆和评价字段用于教师或审计。reader 会单独返回上表中的学生字段；直接把 NPZ 中的所有数组都作为输入，会混合不同用途的信息。

## 有次数上限的批量采集

例如，希望获得两条合格螺丝刀示范，最多尝试四次：

```sh
.venv/Scripts/python.exe -m dexhand_agent.migration_batch --task screwdriver --output runs/screwdriver_train --count 2 --max-attempts 4 --split train --video-first
```

达到目标数量或尝试次数上限后停止。`index.json` 保留每次尝试，包括拒收和失败。
只有达到合格数量目标，批量命令才以成功状态退出。

```text
runs/screwdriver_train/
├── index.json
└── attempts/
    ├── 000000/
    └── ...
```

索引会列出每次尝试的示范目录。对单条尝试运行同一个独立检查器：

```sh
.venv/Scripts/python.exe tools/check_migration.py runs/screwdriver_train/attempts/000000 --output runs/screwdriver_train_check_000000.json
```

验证数据使用新的批量目录和 `--split validation`。seed 用于标识一次重置；几何变化需要通过 `--cases`
显式提供任务支持的扰动。更换 seed 或划分标签本身不代表产生了新场景，也不能据此得出泛化结论。

## 怎样看检查结果

螺丝刀采集命令会保存采集时的结果。独立 `check_migration.py` 会重新核对文件、来源和物理执行，
最终 `accepted: true` 表示该检查接受了本条示范。查看各项任务条件和回放结果时，使用同一份报告。

一条记录是否适合某个训练任务，还应按该任务的观测、动作和归一化约定筛选；保留原有训练与验证划分。

## quickstart 任务还有另一种记录格式

原始三个任务可使用同步采集器，保存更细的运行时状态和动作边界：

```sh
.venv/Scripts/python.exe tools/collect_learning_data.py --task wrench_turn --seed 0 --output runs/reference_data
.venv/Scripts/python.exe tools/check_learning_data.py --episode runs/reference_data/wrench_turn --output runs/reference_data/wrench_integrity.json
```

该命令在 `runs/reference_data/wrench_turn` 下生成 `samples.npz` 和 manifest，包含 RGB、qpos/qvel、控制、
积分状态和逐物理步对齐记录。完整 qpos/qvel 与积分状态含物体真值，manifest 将它们标记为教师信息。
这种格式使用自己的检查器；其 `accepted` 表示记录完整性，任务是否完成还需读取所记录的任务结果。

## Agent 记录与资产准备

在线 agent 记录决策边界的新请求、图像、高层动作和执行结果，见[Agent 指南](agent-guide.zh-CN.md)。
这类记录与密集采集器的数据行，有各自的动作和时间语义。

[工具任务](index.zh-CN.md#工具任务)列出其他采集入口。网格螺丝刀和镊子另有[扫描资产准备流程（英文）](scanned-tool-data.md)。
