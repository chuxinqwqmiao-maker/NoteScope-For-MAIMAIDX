# NoteScope · 多语言曲名卡

此组件只读曲名卡，帮助识别中文、日文、英文和短曲名。它和 14 个基础判定网络分开，不能替代判定模型。即便没有这个组件，仍可补看原图或输入部分曲名查候选。

[下载独立组件](https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX/releases/download/v1.0.3.6/NoteScope-v1.0.3.6-Cards.zip)。配套插件应能从 `notescope_info` 看到 `song_lookup.card_reader_revision=2`。请确认插件版本为 1.0.3.6。

1. 请完整解压。Windows 运行 `Enable-Cards.cmd`。macOS 或 Linux 在这个文件夹使用插件所属的 Python。通过本版自带安装器配置的玩家运行 `$NOTESCOPE_HOME/engine/runtime/v1.0.3.6/bin/python -B enable_cards.py --enable --prompt-deps`。仅检查时执行 `python3 -B enable_cards.py`，Windows 可将 python3 换成 python。
2. 读字依赖 RapidOCR。如未安装，工具会询问是否用 pip 下载 `rapidocr-onnxruntime==1.2.3` 和依赖。只有输入 Y 才会安装到当前 Python。已有其他 OpenCV 或 ONNX Runtime 发行包时，请保留原环境，在独立环境配置。通用客户端可用 `setup.py install --with-cards`，随后使用客户端的 Python 运行上面的启用命令。
3. 启用程序会检查同目录的模型摘要，仅将通过校验的权重写入 NoteScope 数据目录的 `card-reader/`。如已设置 `NOTESCOPE_TASK_HOME`，则使用该目录下的 `card-reader/`。不会覆盖不同内容的已有文件。重启客户端并新建对话，确认 `song_lookup` 中的 `card_reader_installed=true`、`multilingual_weights=verified` 和 `card_reader_revision=2`。这表明依赖可发现且曲名权重匹配。是否真正读到文字请查看 `identify=true` 返回的 `card_reader`。
4. 权重缺失或不匹配时，程序仍可使用 RapidOCR 自带的读字模型。若要停用扩展，可以把上述目录中的 `ch_PP-OCRv5_rec_mobile.onnx` 改名并重启客户端。不要改动判定模型。
5. 本地读字只处理该轮开场和补图，不向曲库提交识别原文。正常聊天中展示给助手的画面仍受所选客户端的隐私设置影响。已安装时本组件无需联网。启用脚本不读取手元、账户或训练库。

## 来源

采用 PaddleOCR 的 [PP-OCRv5_mobile_rec](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_rec) 和 [RapidAI 的 ONNX 转换](https://github.com/RapidAI/RapidOCR/blob/main/python/rapidocr/default_models.yaml)，原文件未改动。[多语言组件 ZIP](https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX/releases/download/v1.0.3.6/NoteScope-v1.0.3.6-Cards.zip) 附带两项目的 Apache License 2.0 和 NoteScope 许可。来源与校验值见 `NOTICE.txt`。
