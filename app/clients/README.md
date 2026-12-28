# NoteScope 客户端预览与查谱排查

**附上视频说「分析手元」即可。** 本机先判，再由 R8、R16 复查。待核超过 8% 时跳过 AI 复核，保留待核并导出。其余情况默认只发送待核音符的局部关键帧供复核。每颗至少要有两个不同帧的清晰证据才合并，误判风险高的保留待核。可说「只用本地判定，不发待核图」。认歌和校时仍会发必要样帧。没有可用基础权重时请先启用完整版模型。

**外圈没拍全时**，直接附上原片说「分析手元」。本机会用多帧圆弧检查取景。拿不准时，当前对话可根据三张完整画面指出圆屏位置，本机再验证机台边缘和手部动作。画外看不到的判定仍会待核。提交前请注意遮挡背景中的人脸与昵称。

**竖拍认歌**　更新后重启客户端并新建会话，确认 `notescope_info` 的 `song_lookup.revision` 为 `1`，`card_reader_revision` 为 `2`。开场保留顶屏和完整圆屏。看不清时可沿用本轮编号补图，也能输入部分曲名查候选。确定曲目后，首份谱面缺失或物量不符时会尝试核验同一 ID 的 WMC 文本。两份都不合格就停在查谱阶段。`notescope_ready` 的 `model_profile.matches_public=true` 表示实际加载了本版公开的 14 个基础网络。日文歌名可另取 [中日英曲名卡组件](https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX/releases/download/v1.0.3.6/NoteScope-v1.0.3.6-Cards.zip)，使用插件实际运行的 Python 启用。

首次使用通用桌面预览包时，可选择 `python setup.py install --with-cards` 安装 RapidOCR 和桌面版 OpenCV。已有无界面版 OpenCV 的环境会保留原状。安卓或无界面系统可直接用补图与文字检索。查看 `notescope_info` 的 `song_lookup.card_reader_installed` 能了解当前 Python 能否找到该可选组件。

本目录提供 v1.0.3.6 的客户端预览包和独立查谱工具。预览包仅含应用、字体、操作指引、设置工具和公开权重校验值。需要本地推理时使用[正式版公开模型](https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX/releases/tag/v1.0.3.6)。没有复制训练库、玩家画面、登录信息或用户任务。

## 选哪个文件

| 使用场景 | 构建产物 | 第一步 |
| --- | --- | --- |
| Codex 查谱卡住 | [NoteScope-v1.0.3.4-Codex-Chart-Check.zip](https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX/releases/download/v1.0.3.4/NoteScope-v1.0.3.4-Codex-Chart-Check.zip) | 解压后双击 Check-Codex.cmd，其他系统见[说明](check/README.md) |
| DSHA 安卓版 | [NoteScope-v1.0.3.4-DSHA-preview.zip](https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX/releases/download/v1.0.3.4/NoteScope-v1.0.3.4-DSHA-preview.zip) | 在 DSHA 插件管理里导入 ZIP，重启 Web，发送 `/ns doctor`。详见[手机端说明](../../plugins/DSHA/README.md) |
| Google Antigravity | [NoteScope-v1.0.3.4-Antigravity-preview.zip](https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX/releases/download/v1.0.3.4/NoteScope-v1.0.3.4-Antigravity-preview.zip) | 解压后先按[桌面端说明](../../plugins/Antigravity/README.md)准备依赖，再运行 `agy plugin install .` |
| Claude Code、Cursor、GitHub Copilot、TRAE | 复用上述 Antigravity 包 | 解压到固定目录。用 `python setup.py config` 加客户端名生成 JSON，按[配置表](../../plugins/Antigravity/README.md)添加到原有配置 |

这些客户端都调用本地工具。云端对话需要能看图片和调用工具，模型可能接收采样帧。本地判定后，待核率超过 8% 时直接导出。待核率不超过 8% 才可交给当前对话复核。手机端和通用 MCP 预览版默认保留原声，使用其他音频需由用户提供本地文件。详见包内 NOTICE.md。

## 玩家反馈查谱慢时

先在出问题的会话中发送下面一句。

> 请只调用 notescope_info，告诉我 version、song_lookup、chart_regions、chart_sources、chart_download、chart_cache 和 binaries.node。缺失字段写未提供。不要显示本机路径。

再请玩家提供最后一个工具名和大概等了多久。无需发手元、训练库、完整配置或会话日志。

| 最后一步 | 优先检查 |
| --- | --- |
| 只看到网页搜索 | 是否实际激活新插件和工具。旧 beta1.9 不带自动查谱模块。新版确认曲名后直接用 notescope_chart |
| 停在 ready、样帧看不到 | 模型是否支持图片输入和调用工具，客户端是否传递了内嵌图片。模型选择在这里可能有影响 |
| 反复更改查谱参数 | 核对完整曲名、副标题和标点，谱种传 dx 或 standard，难度传 MASTER 等单独名称。World's end BLACKBOX 不能直接缩成 BLACK BOX |
| 同一个 notescope_chart 一直没返回 | 先检查视频是否可读、Node.js 是否可用、落雪曲库和 Simai 能否访问。国服缺谱时还会核对日服官方曲目表和 arcade-songs 的日服资料。带 test_id 时查谱后还会自动校时并生成首中尾图片 |
| 谱面已拿到，停在 music_search | 记录为音源环节。查谱自检不测试音源、时间轴或模型识别准确率 |

独立自检工具默认核对《Trrricksters!!》《Latent Kingdom》《7 Wonders》的指定难度，包含国服、日服和临时缓存检查，逐步显示耗时，不需要手元。加 `--quick` 只查第一张谱。终端和图形客户端可能使用不同的 Node.js 路径。v1.0.3.6 的 Codex 与 DSH 还可以直接调用 `notescope_info(check_chart=true)`，在临时目录检查第一张谱，返回可分享的结果。旧插件没有这个参数时，请用上面的独立工具。

## 开发改动

- 两端在自动查谱前检查 Node.js 和读取器。缺失时直接提示，不再把缓存当作坏文件重新下载。国服曲库、按需补查的日服曲库、Simai 目录和具体页面共用 24 秒联网等待时间。该时间不包括本机解码、解析、校时，也不限制对话或 token 数。
- 支持进度通知的客户端会依次收到当前阶段。客户端未请求进度时，标准工具返回格式不变。联网失败仅允许复用经过重新核验且内容相符的缓存。候选曲名仅用于提示，不能替代谱种、难度和五类物量核验。
- DSHA 延用 DSH 命令与工具，动态定位安装目录，使用内置的 MCP 组件。手机端默认单会话，`/ns doctor` 不发起模型请求。明确写在末尾的 `budget:N` 才启用计量限制。
- Antigravity 与通用客户端使用自有任务目录，不读 Codex 会话日志。没有可靠的 token 数据时只记录实测耗时，不接受无法执行的 token 预算。模型导入只允许清单内的公开文件，目标已有不同权重时保留原件。

## 构建和复测

在包含 Codex 和 DSH 的应用目录执行 `python clients/build.py`。若要直接导入新版整包 ZIP，构建时加 `--open-zip` 和受信任的 Windows 完整包路径，或使用正式发布的预览包。也可从已解压的完整包按文件校验导入。三个 ZIP 和 SHA256SUMS.txt 输出到 `dist/client-preview`。不修改已安装插件、模型或系统配置。构建读取源代码，不读取本机模型目录。

基础检查运行 `python clients/tests/verify.py`。完整检查可追加以下参数。

| 参数 | 用途 |
| --- | --- |
| `--agy 路径` | 指向 Google agy 程序，严格校验并在临时用户目录演练安装 |
| `--models 路径` | 官方 Windows Open ZIP 或完整解压目录，按清单核验并导入临时环境。只取 14 个基础网络、DX 参数及两套 R6.1 判定字网络 |
| `--dsh-host 路径` | 仅用于测试。指定装有 @deepseek-ai/dsh 0.2.2-rc.1 的隔离目录，结合 --models 检查命令、计量参数、能力声明及本地工具 |
| `--network` | 测试 Trrricksters!! 的 DX MASTER 公开谱面与独立自检 |
| `--media` | 结合 --models 用六秒无声测试图案和四颗合成音符测试两端导出，不使用玩家视频。测试夹具只预设画面布局和类型 |

## 已验证的范围

以下客户端安装记录来自适配开发阶段。每个版本的复测范围请以 [GitHub 发布说明](https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX/releases/tag/v1.0.3.6) 为准。

- Windows 上用 Google agy 1.6.4 严格校验 ZIP，在隔离配置里实际安装，识别一个服务和一份指引。用安装后的路径启动服务。
- 用 DSHA 对应版本的 DSH 命令、工具注册、Cordis 和 MCP 组件测试公开工具清单。图片支持与纯文字两种能力声明由测试夹具提供。ARM64 的 Python 3.12 依赖已经解析到预编译包。未在安卓真机上安装和测性能。
- 两个入口均通过独立模型推理、校时绑定、预览、MP4、HTML、ZIP 和 R6.1 辅助结果核验。安装 Playwright 和可运行浏览器后可自动保存 PNG。基本依赖环境仍可从 HTML 手动保存总结图。合成数据仅验证程序流程，不是玩家手元的识别精度评测。
- Claude Code、Cursor、GitHub Copilot 与 TRAE 均验证了由脚本输出的启动命令、工具列表、图片返回及 ONNX 自检，未分别实测编辑器界面。验证过程未调用云端判定模型。

客户端规范见 [DSHA 插件机制](https://github.com/DSH-APP/DSHA/blob/main/docs/plugins.md)、[DSHA 运行环境](https://github.com/DSH-APP/DSHA)、[Google 插件格式](https://antigravity.google/docs/build-plugins/) 和[其他桌面客户端的配置参考](../../plugins/Antigravity/README.md)。
