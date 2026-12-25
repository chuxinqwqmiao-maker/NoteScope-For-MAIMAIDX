# NoteScope v1.0.1.2 · R6.1 遮挡判定模型

手挡住了判定字，下一帧只剩半个 GREAT。这一颗究竟掉了，还是上一颗字样还没消失？R6.1 尝试让两套模型一起看一段连续画面，再用谱面时间和键位排除冲突。

**玩家可以在 Windows、macOS、Linux 的 Codex 或 DeepSeek Harness（DSH）插件里启用「R6.1 待核建议」。** 本版沿用 v1.0.1 的 15 个辅助网络。其中 `visual2` 和 `visual3` 为本地独立测试提供回看建议。v1.0.1.2 扩展了可复核的画面和时间范围，权重保持不变。其余 13 个网络提供张量接口，供研究计数变化、局内达成率、灰色 MISS 和遮挡归属。原有 14 个基础网络和 DX 参数保持原样。

## 玩家怎么用

1. 在 [GitHub 发布页](https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX/releases/tag/v1.0.1.2) 下载对应系统的 **Open 完整包**。第一次使用请先按完整包的 README 装好依赖。仅下载模型 ZIP 的用户可以直接做后面的离线实验。
2. Windows 用户先启用基础权重，再运行 `Enable-R61.cmd` 并按提示确认，安装或更新 `app` 内所用的插件。macOS 和 Linux 用户在安装菜单中依次启用基础权重和 R6.1，或用下表的命令。只需安装一个客户端时，把 `both` 换成 `codex` 或 `dsh`。
3. 重启客户端，在新会话运行 `notescope_info`，确认插件为 `1.0.1.2`，`r61.state` 为 `enabled`。这表示两份模型文件通过了校验。附上自己有权使用的整曲手元，发 `/ns test`。
4. 在生成的网页内展开 **R6.1 待核建议**，点时间和键位回到失误前。正式结果仍显示待核。没有待核音符或关闭了辅助时，该面板不出现。该功能不会修改视频里的扣分、达成率、连击、原始判定文件或训练库。

| 系统 | 在完整包的解压目录中启用 |
| --- | --- |
| Windows | `Enable-Models.cmd`，再运行 `Enable-R61.cmd`。已有同版基础模型时可以直接执行后者 |
| macOS | `sh install.command install both --models --r61` |
| Linux | `sh install.sh install both --models --r61` |

两套判定字权重单独放在 `~/.notescope/r6.1`。有其他文件时安装器会保留它们并停止。`NOTESCOPE_R61_MODELS` 可以指定只读模型目录，例如本包的 `models` 绝对路径。设为 `off` 并重启客户端可关闭建议。使用自选判定模型时会检查原判的模型标识。未启用、版本不配套、手元不可读或缺少校时数据时，仍保留原流程。

## 这次更新了什么

| 网络 | 作用 | 如何读输出 |
| --- | --- | --- |
| `visual2`、`visual3` | 18 帧时序判定字网络。第二套增加遮挡增强、低位置字样和背景样本 | 整段等级、逐帧字样、有效时刻各一组 logits |
| `letter1` | 复查单帧判定字 | 5 档判定加背景 |
| `small2` | 检查小块灰字是否像 MISS | 两类，索引 1 为 MISS 候选 |
| `style1` | 检查字形和局部对比 | 前四档加合并类。第 5 类同时包含 MISS 和背景，不能单独判 MISS |
| `num1` | 从旧计数网络继续训练，读外圈五档计数器 | 数字 0 至 9 加空白 |
| `star1` | 读屏幕中央的 DX 星数值显示 | 7 个字符位置及数字长度。它不负责 SLIDE 星星的路线判定 |
| `track1`、`track2`、`track3` | 分别利用计数时序、达成率变化、DX 星数变化辅助判断等级 | 每档独立分数，需要屏蔽无证据的档位 |
| `track4` | 两路计数读数、连续 20 个采样点与邻近音符一起判断归属 | 四个成员网络的平均 logits |
| `r5_counter`、`r5_display` | 沿用 R5 系列的外圈计数与达成率数字识别 | 数字 0 至 9 加空白 |
| `r5_link`、`r5_inner` | 沿用单颗遮挡与成组遮挡归属网络 | 五档独立 logits |

本轮新增 11 个网络，沿用 4 个。每个网络都提供 [ONNX](models/)、[可编辑的数值参数](parameters/)、[PyTorch 结构](architecture.py)和[重建脚本](export_onnx.py)。模型文件与冻结候选逐字节一致。`star1` 的卷积已合并批归一化参数，公开结构按这个形式恢复。数字识别用到的真实屏幕参考图、定位模板和逐片校准值留在本机。涉及这些数据的完整实验流程需要使用者在自己的素材上另做校准。

## 训练与盲测

R6.1 冻结时有 54 条手元。历轮 42 条进过训练，`visual3` 这次使用其中 40 条，覆盖 24 首曲目。5,906 颗标注包含 2,751 颗 CRITICAL PERFECT、2,051 颗 PERFECT、912 颗 GREAT、105 颗 GOOD 和 87 颗 MISS。`track4` 从 21 条手元的 2,590 颗音符构造了 10,916 种遮挡情形，同一颗可以重复构造。各网络的样本有重叠，不能直接相加。旧版提到的 13 条只对应基础检测器最后一个训练阶段。

3 条新手元在模型冻结后首次用于盲测。每条随机抽 144 颗，由 AI 逐帧核读，至少两个不同时间点可辨才纳入。432 颗中 76 颗看不清，余下 356 颗用于同档比较。尚未逐颗人工签核。

| 指标 | 基础原判 | R5.2 完整实验 | R6.1 完整实验 |
| --- | ---: | ---: | ---: |
| 可读抽样同档 | 340 / 356 | 340 / 356（95.51%） | 347 / 356（97.47%） |
| 掉分样本同档 | 41 / 45 | 41 / 45 | 44 / 45 |
| MISS 样本同档 | 6 / 9 | 6 / 9 | 8 / 9 |
| 全曲待核 | 210 / 2,622 | 158 / 2,622（6.03%） | 140 / 2,622（5.34%） |

**97.47% 只适用于可读抽样。** 完整实验还结合计数变化、达成率、灰字和私人校准。公开插件只给判定字建议，未自动套用这套完整推算。整曲仍有 199 颗只知未掉分，无法区分 CP 和 P，另有 140 颗待核。3 条中仅 1 条整曲待核低于 5%，没有一条同时达到抽样同档率至少 98% 和整曲待核低于 5%。掉分包括 BREAK 的 PERFECT。[训练汇总](training.json) · [盲测汇总](evaluation.json)

## 离线自检和调用

完整包用户先进入 `supplements/r6.1`，独立模型包用户直接打开解压目录。以下命令使用 64 位 Python 3.10 或更新版本，推荐 3.12。macOS 和 Linux 可将 `python` 换成 `python3`。建议在独立虚拟环境安装依赖。

```sh
python -m pip install -r requirements.txt
python r61.py check
python test_r61.py
```

第一项自检核对 15 份 ONNX 和 15 份参数摘要，用三种批量大小在 CPU 上推理。第二项测试包含合成几何画面、重复帧、同键冲突、输出保护和数字裁片。无需登录、上传手元或接入数据库。

已有兼容的 v1.0.x 独立测试工程时，可不重做视频，单独生成建议。第二个参数是同时包含 `inference.json` 与 `review.notescope.json` 的本机工程文件夹。只给观看者的 MP4 和网页缺少这两个文件。

```sh
python word_review.py "handcam.mp4" "review-project" "suggestions.json"
```

脚本先检查原视频指纹、谱面、时间、模型标识和复盘编号，再读取原片。要求公开基础权重、阈值 0.80 和未经改写的独立测试结果。支持单路手元和双画面。分析片段时，工程与推理明细都需保留相同的起止时间，且片段内的谱面编号要完整。证据不完整的边界音符会跳过。不会覆盖已有输出。建议文件也含有游玩时间和表现，分享前请检查。

两套网络各自读取相对判定时刻 −160 至 +520 毫秒的 18 个位置。整段置信度至少 0.95，逐帧同档概率至少 0.80，帧权重至少 0.035。重复时间戳只算一次。两套模型需要意见一致、支持帧有交集、峰值相差不超过 105 毫秒。过近的同键连打、重复使用过的字样、滑动终点、TOUCH 和反馈时间冲突都保留待核。两套模型使用过重叠训练数据，不能把它们的置信度相乘。

## 开发与再训练

[网络输入输出](networks.json)列出精确顺序、形状和摘要。所有输入为 float32，形状在最前面加批量轴 B。下列例子只验证接口，随机输入没有判定意义。

```python
import numpy as np
from r61 import Network, synthetic

data = synthetic("visual3", size=2)
result = Network("visual3")(**data)
print({key: value.shape for key, value in result.items()})
np.savez("example.npz", **data)
```

```sh
python r61.py infer visual3 example.npz output.npz
python -m pip install -r requirements-dev.txt
python r61.py check --torch
python test_parameters.py
python export_onnx.py rebuilt
```

`export_onnx.py` 需要一个新目录。程序按训练结构加载数值张量，导出 opset 17，再与 PyTorch 以及冻结 ONNX 对比。最大绝对差上限为 0.001。不同导出环境的文件摘要可以不同。

- 裁片按 OpenCV 的 BGR 通道顺序，像素除以 255。`frames` 为 `B × 18 × 40 × 64 × 3`。`context` 的 9 列包含相对时间、是否独立帧、与前颗的时间关系、前后同位间隔及音符类型标志。采样和变换见 [word_review.py](word_review.py)。`letter1`、`small2`、`style1` 的裁片大小分别为 40×64、20×36、28×60。`star1` 使用 48×128，字符 10 为星标，11 为空白。
- [features.py](features.py) 提供计数器切位、达成率数字归一化、按名排列特征、两路时序拼接和无效档位屏蔽。`counter_digits` 接收 `B × 5 × 15 × 40 × 3` 的已对齐计数格与每帧配准质量。`display_digits` 接收末两维为 32×24 的灰度数字。两个函数均接收 0 至 255 的像素。
- [列顺序](columns.json)给出全部信号名称。行依次为 CP、PERFECT、GREAT、GOOD、MISS。每档首列为可用标志。`track1` 从 49 列扩展至 98 列，`track2` 增加 23 列，`track3` 再增加 22 列。`track4` 拼接可用标志、两组 121 列和 18 列对照信息，另有两路各 10 通道的时间序列。从 −300 毫秒开始，每 50 毫秒采一次，共 20 个时间点。遮挡网络以有效行的二元交叉熵训练。无证据的行应当屏蔽，不能把待核目标自己的判定字结果填回特征。

### 用自己确认的标签继续训练

[adapt.py](adapt.py) 是供自有数据微调的 CPU 参考程序。训练和验证各一个 NPZ。按同源视频和同曲分组，先划分再裁片。两个集合的 `group` 编号必须全局一致且互不相交。每组文件都包含模型需要的输入，另有 int64 一维数组 `group` 和 `label`。不接受 Python 对象或原始检查点。

- 判定字用索引 0 至 4 表示五档，5 表示无判定字。`visual2` 和 `visual3` 还需形状为 `[N,18]` 的布尔数组 `visible` 和 `blank`，标明可读帧和确认空白帧。未知帧两者均为假。训练同时约束整段分级、局部字样、峰值位置和背景。正样本至少两帧可读。
- 数字分类的 `label` 为 0 至 10。小灰字、字形和等级归属按网络输出索引标注。`star1` 的 `label` 为 0 至 3 位，`characters` 为 int64 的 `[N,7]`，用 −100 标记无需训练的位置。样本格式参见 [test_parameters.py](test_parameters.py)。
- 只使用核实过的标签。单凭达成率变化、多解计数或模型的猜测不能当作逐颗真值。

```sh
python adapt.py visual3 train.npz dev.npz --dry-run
python adapt.py visual3 train.npz dev.npz --epochs 5 --output personal
python export_onnx.py personal-onnx --name visual3 --parameters personal
```

第一条只做数据和前向损失检查。第二条明确启动训练，用验证损失选出参数，若没有改善则保留起始参数。新导出的个人模型不会替换插件内校验过的公开权重。原训练的真实样本、数据增强过程和逐片校准条件未全部公开，无法据此精确重放训练历史。

## 许可与隐私

模型、数值参数、训练与导出工具采用 [AGPL-3.0-only](LICENSE)。随附的 `word_review.py` 和应用内的同一适配程序使用 [MIT](APP-LICENSE)。`features.py` 中沿用应用的计数切位逻辑并保留 MIT 归属。没有附带玩家影像、真实裁片、参考图、私人校准模板、歌曲、原始谱面、训练库、逐片清单或密钥。公开权重不能替代对输入素材和分享权限的检查。
