# NoteScope v1.0.3.6 完整开放版声明

本项目为独立开发的非官方复盘工具。此目录按 [GNU Affero General Public License 第 3 版](LICENSE) 提供。根目录的模型管理与校验程序、训练与转换程序、对应模型参数和公共数据说明采用 AGPL-3.0-only。应用和字体保留其各自的声明。

| 内容 | 来源与适用说明 |
| --- | --- |
| [app/](app/) | NoteScope 双端应用源码保留 [MIT](app/LICENSE)。应用只做 ONNX Runtime 推理和数据处理。应用原有声明见 [app/NOTICE.md](app/NOTICE.md) |
| [training/](training/) | 使用 Ultralytics 的训练、导出和重建工具按 AGPL-3.0-only 提供；由其训练的模型同样按 AGPL-3.0-only 提供 |
| `models/judge.onnx` 及对应数值参数 | 使用 Ultralytics YOLO11n 结构训练的五类模型。保留上游作者和许可信息，发布时重写部署元数据。[Ultralytics 许可说明](https://www.ultralytics.com/license)与[上游训练框架源码](https://github.com/ultralytics/ultralytics) |
| [R16 画面复查](supplements/r16/) | 10 个运行网络和 4 个读数研究网络，以包含数值权重和结构的 ONNX 文件、输入说明、校验清单与验证程序提供，采用 AGPL-3.0-only。应用内推理代码采用 MIT。未附私有样本或该轮训练工程 |
| [R8 G11](supplements/r8/) | 10 个多帧判定字网络，包含 ONNX、数值参数、对应的 PyTorch 结构及验证工具，采用 AGPL-3.0-only。应用内推理代码采用 MIT。没有附带原始手元、判定字截图或逐颗私有记录 |
| [R6.1 模型和工具](supplements/r6.1/) | 15 份 ONNX、对应数值参数、结构、训练和重建程序按 AGPL-3.0-only 提供。`word_review.py` 和两端应用中的同一适配程序保留 [MIT](supplements/r6.1/APP-LICENSE)，`features.py` 中的原应用计数切片逻辑也保留该声明 |
| 其他 ONNX、数值参数与训练工具 | NoteScope 的专用视觉网络、DX 简约反馈模型、重建及训练代码，随完整开放版提供 |
| Nunito 与 NS Orbit Display | 应用目录内附 SIL Open Font License 1.1 许可文本与归属说明。NS Orbit Display 是改名后的 Dela Gothic 拉丁字符子集。合成标注图由代码使用 Nunito 绘制 |
| 可选的 Cards 曲名卡组件 | 独立提供的 [PP-OCRv5 移动版](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_rec) 和 [RapidAI 的 ONNX 转换](https://github.com/RapidAI/RapidOCR/blob/main/python/rapidocr/default_models.yaml) 保留 Apache-2.0 许可。Cards 和 Windows-Cards 包内附两份许可及来源。启用程序位于 [app/clients/cards/](app/clients/cards/)，保留 MIT 许可。此附加权重未混入判定与研究模型 |
| 独立安装的工具 | Codex、DeepSeek Harness、Python、Node.js、FFmpeg、NumPy、Pillow、PyTorch、Ultralytics、ONNX Runtime 等由使用者另行安装，各组件按其自身条款提供 |

本次提供的可修改形式包括 [训练结构与程序](training/README.md)、[参数目录](training/parameters)、[模型导出程序](training/export_onnx.py)、[应用推理和打包代码](app/)、[数据来源说明](data/README.md) 与[验证程序](tests/check_open.py)。发行包去除了私有检查点、原片相关标识、设备路径及训练历史记录，并保留执行所需的权重与绑定信息。纯源码发行件可从 `app/` 单独构建。

私人手元、真实裁片、用户音乐、官方 UI 资源包、曲绘、谱面、账号和密钥均未随附。请自行确认输入材料和导出内容的分享权限。开源代码、公开模型与公开真实训练数据是不同层次。这里公开前两者和去标识的整体统计、合成示例，无法从头逐次重放私有历史训练，也没有对模型作形式化隐私保证。

如分发或提供修改版服务，请阅读[完整许可条款](LICENSE)，尤其留意对应源码与远程网络交互相关条款。发行校验值用于检查文件一致性，不能代替对来源和许可的确认。

## 双画面检查工具

[本地检查工具](tools/dual_check/)及双端判定程序使用 [MIT 许可](app/LICENSE)。工具不附玩家文件、示范录像或权重，默认只输出本机统计摘要。辅助模型包更新了用于复核的程序和校验清单，数值权重没有变化。

## 客户端与查谱数据

本版保留原有公开权重和 10 个 R8 G11 网络，增加 14 个 R16 网络。DSHA、Antigravity 和通用 MCP 适配代码及查谱自检工具位于 [app/clients](app/clients/README.md)，采用 [MIT 许可](app/LICENSE)。预览包本身不含权重。模型与训练部分仍遵循原有许可。自动查谱涉及的 SEGA 日本曲目表、落雪曲库、arcade-songs、Simai 和 WMC 谱面及其本地缓存不随发行包提供，详见[第三方声明](app/NOTICE.md)和[隐私说明](app/PRIVACY.md)。
