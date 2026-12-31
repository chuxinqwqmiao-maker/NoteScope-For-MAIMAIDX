# 训练与重建指南

[返回项目首页](../README.md) · [样例和数据说明](../data/README.md) · [应用训练指南](../app/Codex/TRAINING.md) · [开放内容与许可](../OPEN-NOTICE.md)

这一目录给需要查看训练细节、检查模型转换或用自有样本继续训练的人。使用 Ultralytics 的训练脚本按 AGPL-3.0-only 提供。只想在另一台电脑分析手元，可直接回到根目录执行 `python manage_models.py check`。不需要部署训练环境或下载真实数据。

## 先确定目标

| 操作 | 程序 | 需要自有训练数据吗 | 产物 |
| --- | --- | --- | --- |
| 研究标注格式与验收规则 | [make_examples.py](make_examples.py) | 否 | 36 张程序绘制的标签图和标注 |
| 检查参数能否还原网络 | [parameters.py](parameters.py) | 否 | 14 个 PyTorch 网络和 ONNX 的样例输出误差 |
| 重建整套 ONNX | [export_onnx.py](export_onnx.py) | 否 | 新目录中的 14 个 ONNX、绑定清单与 DX 文件 |
| 从五类检测器现有参数继续训练 | [adapt_detector.py](adapt_detector.py) | 真正训练需要 | 单独的检测器候选、数值权重、训练日志 |
| 从随机初始化训练单检测器 | [train_detector.py](train_detector.py)（AGPL-3.0-only） | 是 | 训练目录和独立 best.onnx |
| 研究时序分支的训练 | [architecture.py](architecture.py) 与 [recipes/](recipes) | 训练需要按分支准备的张量与已审标签 | 参考循环、局部模型和自有实验结果 |
| 重训 DX 网络 | [train_dx.py](../app/Codex/plugins/notescope/train_dx.py) | 需要颜色、快慢、数字标注 | 独立 NPZ 文件 |

**能力边界。** 这里提供最终权重、可修改结构、优化步骤和局部数据格式。训练集里的截图、逐帧真值、私有样本映射、原始运行目录以及把具体手元加工成多任务标签的逐片操作没有发布。采集库只能直接提供判定字样本。其余任务需另外制作时序监督，无法用一份 SQLite 文件直接重训所有分支。

## 1　环境和隔离

在完整开放包根目录打开 PowerShell。训练目录请放在仓库与云端同步目录以外。为避免把日志、裁片或模型写进源码，下面使用独立工作目录。示例中的新目录已经存在时请换名。

```powershell
$work = Join-Path $HOME 'NoteScopeWork'
$venv = Join-Path $work 'training-env'
python -m venv $venv
$py = Join-Path $venv 'Scripts\python.exe'
& $py -m pip install -r .\training\requirements.txt
$env:YOLO_CONFIG_DIR = Join-Path $work 'yolo-config'
$env:YOLO_OFFLINE = 'true'
$env:YOLO_AUTOINSTALL = 'false'
$env:WANDB_MODE = 'disabled'
```

[requirements.txt](requirements.txt) 记录验证用的版本组合，参考系统为 Windows x64、Python 3.13。不同平台的 PyTorch 与 torchvision 需选相互兼容的 CPU 或 CUDA 构建，不能假定任意显卡都能运行所有分支。下载依赖可能联网。CPU 可以验证现有参数与导出。训练参考代码中不少循环显式调用 CUDA、BF16 或融合优化器，移植到 CPU 需要相应改动。

## 2　生成样例和检查输入

```powershell
$demo = Join-Path $work 'labels-demo'
& $py -B -X utf8 .\training\make_examples.py $demo
& $py -B -X utf8 .\training\adapt_detector.py $demo
```

第二条默认只读标注、统计样本并对零张量做一次前向推理，不会调用优化器。参考结果为 24 张训练样例、12 张验证样例，按检测训练权重每轮 68 次采样。没有未来测试集。请勿把这组演示数据的表现当成识别效果。

脚本主要检查 `data.yaml`、`manifest.jsonl`、`images/{train,val}` 和 `labels/{train,val}`。同一原片或同局分组不能出现在不同集合。图像和标签的摘要必须一致。五类文字的编号为 0–4，背景用空文件。单个框写作 `class cx cy width height`，四个坐标分别除以图宽或图高。举例说，180×140 图片中的框 `[45,35,135,105]` 对应 GREAT 时，标签为 `2 0.5 0.5 0.5 0.5`。图像边界要保留完整文字，若归属或可读性成疑请跳过。

## 3　还原数值权重和转换

```powershell
& $py -B -X utf8 .\training\parameters.py
$out = Join-Path $work 'converted-models-01'
& $py -B -X utf8 .\training\export_onnx.py $out
& $py -B -X utf8 .\app\quickcheck.py --models $out
```

- `parameters/` 中 14 个 NPZ 只存模型参数与运行缓冲区。按 PyTorch 的 `state_dict` 名称存放数值数组，每个元素都检查形状、类型与有限值，读取禁用 pickle。它们保留训练结构所需的归一化统计等数据。`models/` 下的 ONNX 供插件推理使用。
- 主网络从 Ultralytics 的 YOLO11n 结构创建，设置 5 类。辅助模块在 [architecture.py](architecture.py) 中创建。推理准备包括切换到 eval、融合主检测器与应用部分分支的输入适配层。`impact`、`strike`、`ribbon` 的训练输入和对外推理接口需通过对应适配层衔接。
- 采用 [network-io.json](../data/network-io.json) 的输入输出次序和维度。主检测器固定尺寸、ONNX opset 18，其余分支 opset 17，批次维度可变。对照测试使用确定性数值输入，比较所有输出的数量、形状、有限性和逐元素误差。相对容差 `1e-4`，主检测器绝对容差 `0.001`，其他为 `0.00015`。测试通过不衡量判定精度。
- 转换脚本用经典 PyTorch ONNX 导出路径 `dynamo=False`。当前参考环境可能提示此路径未来会变化。重建后会生成新的 `judge.bundle.json` 和配套模型元数据，DX 文件沿用原参数。相同推理行为不要求不同工具版本导出的字节完全一致。
- 如需转换自有的一整套参数，使用 `--parameters 新的参数目录`。所有网络必须具有兼容的结构、输入约定与类别次序。改变一支权重后，即使摘要绑定和图结构通过，整套真实表现也需要重新评测。

在 `training/` 目录的 Python 进程中，可按下面方式取得可修改结构。

```python
from pathlib import Path
from parameters import create, load, save_params

prototype = create("sequence")
network = load("sequence", inference=False)
network.train()
# 此处需自行提供经核实的数据、损失函数和优化器。
# 完成实验后，向新的私有路径写入数值参数。
# save_params(network.cpu(), Path.home() / "NoteScopeWork" / "candidate" / "sequence.npz")
```

`train()` 只切换训练模式。只有损失反向传播和优化器更新之后参数才会改变。保存函数不会覆盖已存在文件。

## 4　用自有数据微调检测器

按[本地视频训练指南](../app/Codex/TRAINING.md)准备独立的训练和验证来源。优先留出有完整结算、能逐颗核实的场次作最终测试。确保五类在训练组中都有有效实例。先去重再检查类别数量。

```powershell
$set = Join-Path $work 'reviewed-01'
& $py -B -X utf8 .\training\adapt_detector.py $set
```

明确决定开始训练时才执行下一条。示例为单个 CPU，使用兼容的首张 CUDA 卡可改为 `--device 0`。

```powershell
$run = Join-Path $work 'detector-run-01'
& $py -B -X utf8 .\training\adapt_detector.py $set --train --output $run --device cpu --epochs 16 --batch 8
```

[detector.py](recipes/detector.py) 从公开数值权重创建未融合检测器。对检测训练组使用分档重复采样，保留独立验证组。加载器对小图施加亮度、反光、模糊和噪声增强，其他几何与颜色参数见[三阶段历史配置](../data/detector-stages.json)。历史终版阶段曾合并先前的训练与验证数据。当前入口固定只对训练组更新参数，并开启独立验证。运行会在新目录产生本机检查点、训练过程文件和独立 ONNX。仅加载本次生成的可信检查点，切勿导入他人来源不明的 PT 文件。

在外部保留的未调参视频上测试新候选。先检查漏字、错字、多字、残留和框位置，再确认与原版相比是否提高了完整复盘的同档召回率，同时满足精确率和待核率要求。不要把单检测器随意放入完整 ONNX 组合中。此命令不会替换桌面模型。

## 5　辅助分支的参考训练代码

下表描述参考入口和实验时需要准备的材料。导入时不启动任务。以 `training/` 为 Python 模块搜索根目录，导入 `from recipes import sequence` 后先调用 `sequence.configure(私有目录, folds=分组表, source_groups=来源序列)`。各模块有自己的工作目录变量，需要分别设置。分组表将运行名称映射到留出来源编号列表，空留出列表的全量回放不可当作独立验证。下表中的文件仅指工作目录里要准备的本地输入或追溯记录。

| 参考入口 | 主要输入与监督 |
| --- | --- |
| [sequence.fit](recipes/sequence.py) | `rows, mat, hold, epochs, name`。每条含 `i, label, tok, hit, prior, after, zone`。从带邻帧余量的矩阵取 13 帧，学习等级、字类、归属 |
| [strip.fit](recipes/strip.py) | `checked.json` 和 `checked.npy`。样本含来源 `i` 和等级 `c`，可标 `hard_negative` 加强难负例 |
| [feedback.fit_fx](recipes/feedback.py) | `events.json` 与图像矩阵。按 `grade, weak, tags, kind` 及间距训练。`hidden` 可单列隐藏字模式 |
| [timing.learn](recipes/timing.py) | `rows.json` 与 `raw.npy`。`grade` 为无方向、FAST、LATE 的编号 |
| [glyph.fit](recipes/glyph.py) | `examples.json` 和 `clips.npy`。五类字形与背景，按类别频率调整采样概率 |
| [impact.fit](recipes/impact.py) | `sample-imp.json`、原始序列与辅助张量，学习击打起点、等级、阶段及方向 |
| [arrival.fit](recipes/arrival.py) | `finish15-index.json`、39 个轨迹局部输入及命中、阶段、字形目标 |
| [motion.fit](recipes/motion.py) | `motion-index.json`、帧序列与几何、等级、起点、方向、局部目标 |
| [bloom.train](recipes/bloom.py) | `touch-index.json`、两组触摸局部图、事件与阶段目标 |
| [contact.train](recipes/contact.py) | `contacts15.json` 与图像、逐帧事件、阶段、文字、色相、快慢 |
| [rim.train](recipes/rim.py) | `rim16.json` 与狭长外圈图、触发、阶段和颜色 |
| [strike.train](recipes/strike.py) | 单独的 `records.json`、原始矩阵与等级、相位、事件、起点、权重、文字和方向 |
| [ribbon.train](recipes/ribbon.py) | 另一份 `records.json`、星星轨迹序列及等级、相位、事件、起点、权重、文字 |

同一工作目录里不要混放不同任务的 `records.json`。模块里的 `i` 是自己数据的来源分组，`hold` 是留出来源列表。行序必须和原始图像矩阵、逐帧标签一一对应。参考循环里有的目标使用 `-100` 让交叉熵忽略无法核实的局部证据，具体按各自代码。图像增强应同步作用于相关帧和对应位置标签。

原始训练脚本中与特定片号、路径和人工特例有关的操作已移除或换成显式数据标记。留下的函数从已对齐、已审核的张量开始，并不包含私人原片的切片计划。要复现取景，阅读 [sequence_review.py](../app/Codex/plugins/notescope/sequence_review.py)、[motion_review.py](../app/Codex/plugins/notescope/motion_review.py)、[strike_review.py](../app/Codex/plugins/notescope/strike_review.py) 以及适配层。推理维度描述模型对外接口，训练时常需额外的邻帧、未缩放图像、归属和掩码。

## 6　验证顺序

1. 先检查来源与划分，再核对数据类型、颜色通道、裁剪方向和类别编号。做一页有框的人工抽查，按稀少类和拍摄条件分层。
2. 训练时记录各类样本量、每轮实际采样次数、损失、验证指标和随机种子。不要用同局邻帧调参后再报告为盲测。
3. 用固定数值输入对照转换前后的各个输出。然后运行 `python tests/check_open.py --training` 检查发行权重、合成数据、训练模块导入、样例抽样、两端独立推理和混音导出。需要 FFmpeg、ffprobe 和应用依赖。该检查不执行任何优化步骤。
4. 预先约定评测口径。分别报告同档精确率、同档召回率、待核、错档、错误归属和逐片失败数，特别检查遮挡与同键近邻。只在人工确认启用时切换路径，保留旧版与核对记录。
