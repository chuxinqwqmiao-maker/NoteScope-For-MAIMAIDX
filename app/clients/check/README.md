# Codex 查谱自检

请先完整解压。Windows 双击 `Check-Codex.cmd`。macOS 和 Linux 在解压目录运行 `python3 -B -X utf8 chart_check.py`。需要已有 Python 3.10+、NumPy、Pillow 和 Node.js。命令行加 `--local-only` 可跳过公开曲库与 Simai 请求。

默认检查 Codex 注册情况、终端工具和三张固定公开谱面。第一次核对《Trrricksters!!》DX 紫谱 1,153 颗，接着检查国服《Latent Kingdom》DX 红谱 782 颗和日服《7 Wonders》DX 绿谱 262 颗。后两项还会验证临时缓存。附加 `--quick` 时只查第一张。每张谱的联网读取限时 24 秒，解析与本机检查另计。某项失败时可以单独看最后一个步骤和错误码。

联网只读取公开曲目列表、Simai 页面以及按需要访问的 WMC 版本目录和单曲谱面文本。无需登录或提交手元。不会搜索音频、启动判定、写入训练库或改动客户端设置。退出时清理临时谱面。自检使用随包程序，成功只说明此终端能处理这些示例。

## 卡住时怎样判断

1. 请在遇到问题的 Codex 会话中发「请只调用 notescope_info，只告诉我 version、song_lookup.revision、chart_download、chart_cache 和 binaries.node，不输出任何路径」。本版应显示 `version=1.0.1.4` 和 `song_lookup.revision=1`。缺少字段请确认重新安装、重启并打开了新会话。
2. 如果停在网页搜索、没有调用 notescope_chart，先核对插件版本、模型能否看图和调用工具。如果反复改曲名，检查副标题、标点、DX 或标准谱。难度只填 MASTER 或 Re:MASTER 这样的名称。
3. 如果停在同一次 notescope_chart 调用，检查网络、Node.js 和缓存。独立测试传入 test_id 时，此工具还会自动校时并生成校时图。查谱通过不代表校时一定成功。
4. 反馈时给出系统、插件版本、模型名、最后一个工具名、等待时间和上述结果即可。请遮住路径、账号、玩家名和密钥。

随包的应用查谱代码采用 [MIT 许可](../../LICENSE)。
