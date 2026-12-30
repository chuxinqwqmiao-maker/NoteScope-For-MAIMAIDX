# 第三方声明

## 随程序提供

- NoteScope 应用代码和文档见 [MIT 许可](LICENSE)。使用 Ultralytics 的训练工具位于完整开放包的 `training/`，不属于本 MIT 应用，按 AGPL-3.0-only 提供；由 Ultralytics 训练的模型同样按 AGPL-3.0-only 提供。
- Nunito 字体来自 [Nunito Project](https://github.com/googlefonts/nunito)，版权归原作者，采用 SIL Open Font License 1.1。详见 [Codex 许可文本](Codex/plugins/notescope/Nunito-OFL.txt) 与 [DSH 许可文本](DSH/plugins/notescope/Nunito-OFL.txt)。
- NS Orbit Display 为 [Dela Gothic](https://github.com/syakuzen/DelaGothic) 的拉丁字符子集，已改名，采用 SIL Open Font License 1.1。详见 [Codex 许可文本](Codex/plugins/notescope/Orbit-OFL.txt) 与 [DSH 许可文本](DSH/plugins/notescope/Orbit-OFL.txt)。

## 另行安装或提供

查谱会按需读取[落雪曲库](https://maimai.lxns.net/)、[SEGA 日服乐曲列表](https://maimai.sega.jp/song/)、[arcade-songs](https://arcade-songs.zetaraku.dev/maimai/)（[数据来源与维护项目](https://github.com/zetaraku/arcade-songs-fetch)）和 [Simai 公开谱面](https://w.atwiki.jp/simai/)。首份谱面不可用或核对不通过时，还会按同一谱面编号查找 [WMC 备用文本](https://wiki.awmc.cc/dev/assets-api)，只读取公开版本目录和单曲的 maidata.txt。曲库、谱面正文及缓存均不随程序分发。

Python、FFmpeg、Node.js、Codex 或 DeepSeek Harness、Pillow、NumPy、OpenCV、ONNX Runtime、RapidOCR、yt-dlp 等依赖由用户另行安装，各自许可适用。安装器可以调用本机软件包管理工具。

本地训练工具可调用 Ultralytics。训练框架、模型和衍生权重的使用与分发需单独核对[上游许可](https://www.ultralytics.com/license)及模型自身说明。本项目代码的 MIT 许可不授予任何第三方权重、曲谱、游戏素材、音视频或训练样本的再分发权。

本项目为非官方工具。舞萌 DX、maimai、Codex、DeepSeek Harness 等名称仅用于说明适用对象和兼容性。请仅处理有权使用的素材，遵守来源平台的使用条款。
