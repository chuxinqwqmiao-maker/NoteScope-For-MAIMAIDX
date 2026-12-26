# NoteScope 双画面本机复查工具 · v1.0.1.4

适用于 NoteScope v1.0.1.1、v1.0.1.2、v1.0.1.3 和 v1.0.1.4 的独立测试工程。复盘左边有内录、右边有手元，或两路位置相反，有大量按键待核或星星尾待核时，可以用它检查两路画面能否互相补充证据。

## 只想查原来的统计

直接打开 NoteScope-Check-Review.html，选择曲名-review.html、inference.json 或 review.notescope.json 之一。文件只在浏览器本机读取，逐颗缺字统计需要 inference.json。这个检查页不需要原视频。

## 想试试原视频能否补判

1. 完整解压这个文件夹。不要放进原工程目录。保留原视频和原独立测试的整个工程。inference.json 和 review.notescope.json 需保留各自原文件名，放在同一目录，且来自同一次测试。不要选 mini-review 之类的观看包。
2. 在能运行 NoteScope 的电脑上双击 Check.cmd，先选原工程里的 inference.json，再选最初用来分析的原视频。不要选导出的复盘 MP4。
3. 等检查结束，把本工具目录中新生成的 NoteScope-Check-*.txt 在需要反馈时发给开发者即可。不需要发视频、工程、截图、模型或安装路径。工具不读取对话记录，不调用 AI 服务，不导出视频，不训练模型，也不改动插件和原工程。
4. 如果检查不到模型，工具会先检查画面是否同步。可把 v1.0.1.1、v1.0.1.2、v1.0.1.3 或 v1.0.1.4 完整公开包原有的 models 文件夹复制到本目录，与 check.py 同级，再运行一次。

## 运行要求

使用 Python 3.10 或更新版本，需有 Pillow、NumPy、OpenCV、ONNX Runtime，以及可用的 FFmpeg 和 ffprobe。检查包不含模型和 Python 环境。仅载入校验通过的公开版 14 个 ONNX 模型。本机已启用 R6.1 时，会单列对原待核的建议数量，不改分。程序在 CPU 上顺序处理，需要一点时间。
Windows 以外的系统可在本目录用命令行运行。无图形界面时同时提供两个路径。

    python3 -B -I -X utf8 check.py --folder "/原工程目录" --video "/原视频.mp4"

可用 --models "/已有的公开版/models" 指定原有模型目录。--quick 只查取景和同步，--no-save 只在终端显示摘要。若依赖仅安装在个人 Python 用户目录，可切换到安装完整依赖的虚拟环境。

## 怎么看结果

先用原工程里的谱面、取景和时间轴重查主画面。三段同步检查都通过，才会用实体手元检查主画面没读到判定字的数字键和符合条件的星星尾。少量星星尾待核也可以重查。星星尾复查可能在主画面就读到判定，摘要会另列原先待核、现在已判的星星尾数量。时差是两路画面相关性最高处的相对时间，不能直接当作谱面的校时值。手元拍摄位置不清楚、两路不同步或模型不匹配时会放弃合并。两路画面都没有有效反馈时，补充判定可能为 0。覆盖率只表示有多少音符获得判定，不能当作准确率。这个工具只给出核查摘要，不会改写旧的复盘成片。


## 从源码构建

从完整仓库根目录运行以下命令，完整解压输出的 ZIP 后再打开检查工具。工具包复用 Codex 端同一套本地取证代码，可检查两个客户端生成的兼容工程。

    python -B -X utf8 tools/dual_check/build_check.py build-check

如需复现实验，先安装项目的运行依赖，在完整仓库根目录用以下命令运行无声合成用例。脚本只接收公开模型目录，生成的片段在临时目录内自动清理。

    python -B -I -X utf8 tests/verify_dual_synthetic.py --client Codex --models models
    python -B -I -X utf8 tests/verify_dual_synthetic.py --client DSH --models models

用例有 24 颗音符。内录没有判定字，实体手元侧有 21 处字样和 3 处空白。测试检查补查来源、等级与空白保留情况，不能据此估算真实准确率。

星星尾合成用例包含一条灰色 TOO LATE、一条受干扰的粉色 FAST 和一条带等级小字的蓝色 FAST。三颗没有判定字的星头应继续待核。

    python -B -I -X utf8 tests/verify_tail_synthetic.py --client Codex --models models
    python -B -I -X utf8 tests/verify_tail_synthetic.py --client DSH --models models
