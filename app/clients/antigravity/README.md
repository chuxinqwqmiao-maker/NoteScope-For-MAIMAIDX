# NoteScope · Antigravity 与通用 MCP 预览

**附上视频说「分析手元」即可。** 也可以说「用 NoteScope 复盘这段视频」「帮我看看这把掉在哪」。新分析只走 `/ns test`。AI 用几张画面确认曲目和时间，本地 ONNX 逐颗判定。证据不足就留待核，不自动补判、标框或写入训练库。没有可用权重时请先启用完整包里的模型。 接入通用 MCP 的客户端不一定有斜杠菜单，建议直接说「用 NoteScope 分析这段手元」。自然语言由客户端所选模型解释。

**v1.0.1.5 竖拍认歌**　更新后重启客户端并新建会话，确认 `notescope_info` 的 `song_lookup.revision` 为 `1`，`card_reader_revision` 为 `2`。开场保留顶屏和完整圆屏。看不清时可沿用本轮编号补图，也能输入部分曲名查候选。确定曲目后，首份谱面缺失或物量不符时会尝试核验同一 ID 的 WMC 文本。两份都不合格就停在查谱阶段。`notescope_ready` 的 `model_profile.matches_public=true` 表示实际加载了本版公开的 14 个基础网络。日文歌名可另取 [中日英曲名卡组件](https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX/releases/download/v1.0.1.5/NoteScope-v1.0.1.5-Cards.zip)，使用插件实际运行的 Python 启用。

首次使用通用桌面预览包时，可选择 `python setup.py install --with-cards` 安装 RapidOCR 和桌面版 OpenCV。已有无界面版 OpenCV 的环境会保留原状。安卓或无界面系统可直接用补图与文字检索。查看 `notescope_info` 的 `song_lookup.card_reader_installed` 能了解当前 Python 能否找到该可选组件。

**星星尾复查**　更新后用原视频重新运行 `/ns test`。灰色 `TOO LATE` 经多帧确认后记为 MISS，不标快慢。红蓝条需要看清等级小字，粉绿条需要快慢字和两种取景的模型结果互相印证。普通星星和 WiFi 星星都能复查。叠星归属不清、只读到快慢或证据冲突时保留待核。已有的完整公开模型可继续使用，旧复盘不会自动改分。

适用于能运行本机程序、能读取工具返回图片的桌面客户端。需要 Node.js、64 位 Python 3.10+、FFmpeg 和 ffprobe，建议 Python 3.12。Linux 请准备中文字体。完整解压本包到固定目录后，在该目录打开终端。macOS 与 Linux 请把下文的 python 换为 python3。

## 本机准备

1. `python setup.py install` 将 Python 依赖装入个人目录下的 `.notescope/clients-venv`。已有可用 Python 环境可以跳过。若使用自定义解释器，将 `NOTESCOPE_PYTHON` 指向它。
2. `python setup.py check` 检查工具和模型文件。已启用官方基础模型时直接复用。缺权重时从 [v1.0.1.5 发布页](https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX/releases/tag/v1.0.1.5) 取得 `NoteScope-v1.0.1.5-Open-Windows.zip` 并执行 `python setup.py models "公开包的完整路径"`，或指定完整公开版解压目录。仅提取已核验的通用权重，不执行包内程序。可加 `--r61` 启用两套判定字辅助网络。遇到不同模型将保留原文件。
3. 客户端若看不到 Node.js，请先检查图形界面的 PATH，并完全退出后重开客户端。自检里的 weights_found 仅表示找到基础文件，实际推理由 ready 验证。

## Google Antigravity

自动另存 PNG 需要同一 Python 环境的 Playwright 和可用的 Chromium、Edge 或 Chrome。未安装时可在复盘网页里点击「保存总结图」，视频、网页和 ZIP 仍可导出。独立模型测试不需要 OCR。

在本包解压目录运行 `agy plugin validate --strict .`，检查通过后运行 `agy plugin install .`。重新加载并打开新会话，先试「用 NoteScope 检查查谱连接」，再附上手元，发送「用 NoteScope 独立测试这段手元，保留原声，导出复盘视频和交互网页」。插件含 [ns 操作指引](skills/ns/SKILL.md)，命令展示名以客户端为准。[Google 插件说明](https://antigravity.google/docs/build-plugins/)

## 其他常用桌面工具

运行下表命令得到本机的 JSON，合并其中的 notescope 条目到已有配置即可。脚本只输出内容，不修改编辑器设置。选择一种接入方式，避免重复注册。通用 MCP 只注册工具，不保证显示斜杠命令。

| 客户端 | 生成配置 | 接入位置 |
| --- | --- | --- |
| Claude Code | `python setup.py config claude` | [项目 .mcp.json](https://code.claude.com/docs/en/mcp) |
| Cursor | `python setup.py config cursor` | [项目 .cursor/mcp.json](https://cursor.com/docs/context/mcp) |
| GitHub Copilot | `python setup.py config copilot` | [使用 Copilot 配置的 VS Code 和 CLI](https://code.visualstudio.com/docs/agents/reference/mcp-configuration)，个人目录下的 .copilot/mcp-config.json |
| TRAE | `python setup.py config trae` | [手动添加 MCP 服务器](https://docs.trae.cn/ide_add-mcp-servers) |
| Antigravity 手动接入 | `python setup.py config antigravity` | [仅手动配置 MCP](https://antigravity.google/docs/mcp/)，已安装插件时跳过 |

工具未提供逐轮 token 回报时，仅列实际耗时。指定 token 上限的任务需要使用可计量客户端。客户端可能向会话模型发送手元样帧，详情见 [隐私与许可说明](../NOTICE.md)。
