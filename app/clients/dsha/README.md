# NoteScope · DSHA 安卓预览

**附上视频说「分析手元」即可。** 也可以说「用 NoteScope 复盘这段视频」「帮我看看这把掉在哪」。新分析只走 `/ns test`。AI 用几张画面确认曲目和时间，本地 ONNX 逐颗判定。证据不足就留待核，不自动补判、标框或写入训练库。没有可用权重时请先启用完整包里的模型。 接入通用 MCP 的客户端不一定有斜杠菜单，建议直接说「用 NoteScope 分析这段手元」。自然语言由客户端所选模型解释。

**v1.0.1.5 竖拍认歌**　更新后重启客户端并新建会话，确认 `notescope_info` 的 `song_lookup.revision` 为 `1`，`card_reader_revision` 为 `2`。开场保留顶屏和完整圆屏。看不清时可沿用本轮编号补图，也能输入部分曲名查候选。确定曲目后，首份谱面缺失或物量不符时会尝试核验同一 ID 的 WMC 文本。两份都不合格就停在查谱阶段。`notescope_ready` 的 `model_profile.matches_public=true` 表示实际加载了本版公开的 14 个基础网络。

**如何继续认曲**　沿用原视频和 `test_id` 调用 `notescope_chart`。传 `replay=title` 补看曲名卡。另一次传 `identify=true` 查候选，可附部分 `title`。省略曲名时仅在本机试读曲名卡，缺少 RapidOCR 仍能补图和按文字查曲。回传的 `card_hints` 仅是画面提示，曲名、谱种和难度都需确认。选好后省略 `identify` 和 `replay`，传完整曲名、谱种、难度和机位查谱校时。更换谱面后使用最新的 `test_args`。

**星星尾复查**　更新后用原视频重新运行 `/ns test`。灰色 `TOO LATE` 经多帧确认后记为 MISS，不标快慢。红蓝条需要看清等级小字，粉绿条需要快慢字和两种取景的模型结果互相印证。普通星星和 WiFi 星星都能复查。叠星归属不清、只读到快慢或证据冲突时保留待核。已有的完整公开模型可继续使用，旧复盘不会自动改分。

给 [DSHA](https://github.com/DSH-APP/DSHA) 标准版的本地插件。目标环境为内置 Ubuntu ARM64、Node.js 24 和 DSH 0.2.2-rc.1。插件不包含 APK、模型、Python 依赖、玩家画面或训练库。尚未完成安卓真机验证。

## 从手机导入

1. 在 DSHA 插件管理中选择本地导入，选本包 ZIP，启用后按提示重启 Web。若已有同名 NoteScope 版本，先备份，避免多份插件同时注册 /ns。
2. 发送 `/ns doctor` 检查安装状态。下方命令在 DSHA 的 Ubuntu 终端里执行。路径请使用 doctor 给出的实际路径，或者另行解压本包并进入含 setup.py 的目录。无需给手机开 Root。
3. 缺少 Python、FFmpeg 和中文字体时，在 Ubuntu 内运行 `apt update` 和 `apt install python3 python3-venv ffmpeg fonts-noto-cjk`。运行 `python3 setup.py install` 将 Python 依赖安装到个人目录中的独立环境。网络或 ARM64 软件包不可用时会报告失败，插件不会自行运行安装脚本。
4. 将 [v1.0.1.5 完整公开版](https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX/releases/tag/v1.0.1.5) 的 `NoteScope-v1.0.1.5-Open-Windows.zip` 导入 DSHA 可读的目录。这里只取跨平台数值模型，忽略其中的 Windows 程序。执行 `python3 setup.py models "/实际路径/NoteScope-v1.0.1.5-Open-Windows.zip"`。也可指定完整解压目录。追加 `--r61` 可启用两套判定字辅助网络。已有不同权重会保留。
5. 重启 Web，重新进入会话并发送 `/ns doctor`。看到 MCP 已连接和找到权重后，附上视频并发 `/ns test`，或发 `/ns test "/Ubuntu 内能打开的路径/手元.mp4"`。不要直接传 Windows 盘符或 Android 的 content:// 地址。

## 手机上的使用方式

手机端的会话模型需要声明图片输入能力。若工具结果出现 image unavailable，请检查当前模型和图片附件支持。看不到画面时请勿猜曲名。自动导出 PNG 依赖可运行的浏览器，手机上可直接在复盘网页里点「保存总结图」。

- `/ns test` 先核对取景和谱面，再用本地 ONNX 测试。需要能看图和调用工具的会话模型。默认保留原声，预览版不自动叠加外部音乐。可先用短片试机。长片推理、导出耗电且占存储，请留足空间。
- DSHA 支持只发 `/ns` 或说「分析手元」。手机端不启动额外协作智能体，默认只计量，指定额度时才加 `budget:数字`。
- `/ns doctor` 不需要手元或会话模型推理。查谱卡住时，单独请助手调用 `notescope_info` 并传 `check_chart=true`。只分享这个自检结果，不要分享原片和任务目录。
- 缺少工具时先重启 Web，确认没有其他同名插件。模型和虚拟环境保存在个人目录的 `.notescope` 下。禁用本插件不会删除它们。详见 [DSHA 插件说明](https://github.com/DSH-APP/DSHA/blob/main/docs/plugins.md) 和 [隐私与许可说明](../NOTICE.md)。
