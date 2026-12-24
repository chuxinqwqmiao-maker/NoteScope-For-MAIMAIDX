# Codex 查谱自检

请先完整解压。Windows 双击 `Check-Codex.cmd`。macOS 和 Linux 在解压目录运行 `python3 -B -X utf8 chart_check.py`。需要已有 Python 3.10+、NumPy、Pillow 和 Node.js。命令行加 `--local-only` 可跳过公开曲库与 Simai 请求。

只检查 Codex 注册情况、当前终端工具及一张固定公开谱面。不会上传手元、搜索音频、启动推理或改动客户端设置。工具使用随包附带的 NoteScope 查谱模块，成功表示这台机器能完成这个示例，不代表具体玩家手元、实际会话和所有曲目均能识别。

## 卡住时怎样判断

1. 请在遇到问题的 Codex 会话中发「请只调用 notescope_info，只告诉我 version、chart_download、chart_cache 和 binaries.node，不输出任何路径」。在旧版里，查谱字段可能不存在。旧对话是否加载了新版工具，以这次结果为准。
2. 如果停在网页搜索、没有调用 notescope_chart，先核对插件版本、模型能否看图和调用工具。如果反复改曲名，检查副标题、标点、DX 或标准谱。难度只填 MASTER 或 Re:MASTER 这样的名称。
3. 如果停在同一次 notescope_chart 调用，检查网络、Node.js 和缓存。独立测试传入 test_id 时，此工具还会自动校时并生成校时图。查谱通过不代表校时一定成功。
4. 反馈时给出系统、插件版本、模型名、最后一个工具名、等待时间和上述结果即可。请遮住路径、账号、玩家名和密钥。

随包的应用查谱代码采用 [MIT 许可](../../LICENSE)。
