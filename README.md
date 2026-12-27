# NoteScope v1.0.2.2

**这把掉在哪几颗？下一把该练哪段？** NoteScope 可以把一段舞萌 DX 手元做成带判定记录的视频和能点选的时间轴。点掉分最高的那根柱子，就能跳回失误前，看当时打的是子弹、扫键、轴交互，还是哪一条星星。支持 Windows、macOS 和 Linux。这是舞萌玩家制作的非官方工具。

[第一次使用](#快速开始) · [macOS 和 Linux 安装](#macos-和-linux-安装) · [Windows 安装](#windows-安装) · [怎样开始复盘](#怎样开始复盘) · [处理流程图](#从视频到复盘) · [核分示例](#如何计算达成率) · [看懂成片](#如何阅读复盘) · [训练原理](#模型是怎么训练的) · [历史评测](#如何看待模型成绩) · [本地训练](#用自己的视频训练) · [排查问题](#常见问题) · [隐私与许可](#隐私与许可)

> **先看版本和范围。** 这里是 v1.0.2.2 完整开放版。双端插件、运行模型、可继续训练的数值参数、训练代码、汇总统计与合成标注一起提供。无需原始数据库。[用浏览器离线阅读本页](README.html)。
>
> **手元中有他人或个人信息时，先做遮挡并检查声音。** 本地模型可以独立给出判定。用 Codex 或 DeepSeek 认歌、看谱或复核时，选出的画面会交给你选的 AI，搜谱和找音源时还会用到曲名、谱种和难度。看详情请读[数据与隐私](app/PRIVACY.md)。

**[Windows 完整版](https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX/releases/download/v1.0.2.2/NoteScope-v1.0.2.2-Open-Windows.zip) · [macOS 完整版](https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX/releases/download/v1.0.2.2/NoteScope-v1.0.2.2-Open-macOS.zip) · [Linux 完整版](https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX/releases/download/v1.0.2.2/NoteScope-v1.0.2.2-Open-Linux.tar.gz)**

[另取 R6.1 辅助模型与源码](https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX/releases/download/v1.0.2.2/NoteScope-v1.0.2.2-Models-R6.1.zip) · [Windows 程序更新包](https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX/releases/download/v1.0.2.2/NoteScope-v1.0.2.2-Windows.zip) · [所有附件的 SHA-256](https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX/releases/download/v1.0.2.2/SHA256SUMS.txt) · [版本记录](app/CHANGELOG.md)

## v1.0.2.2 · 竖着拍、斜着拍，外键没拍全怎么办？

附上原视频说「分析手元」。看得清圆屏和手在操作，就可以先让 NoteScope 试试。无需自己量坐标，也不用特意开启白色判定线。

- **外键被画面裁掉一部分。** 程序会在七个时间点对照机台外键的内沿和外沿，用留下的圆弧定位。机位太斜时，屏幕和凸起的按键有视差，左侧特写与判定文字会分别校正。
- **程序拿不准圆屏位置。** 当前对话会收到三张保留原始比例的完整画面，先辨认机台和操作中的手，再把可见圆屏的大致范围交给本机。程序会回到原视频核对两圈边缘、运动和透视，必要时利用固定亮点辅助定位。通过后沿用同一轮进度查谱、校时和判定。
- **仍有地方拍不到。** 判定位置在镜头外的音符保留待核，不按总分猜等级。如果外沿几乎全部出画、镜头晃动或无法分清机台，请把手机后移一点，尽量拍到整圈按键和手，再保持机位固定。

三张画面可能包含周围的人、昵称和反光。提交前请先检查隐私。选用云端 AI 时，这些画面会进入当前对话。关闭待核复查只影响判定复查步骤。

本次更新保留原有模型。更新插件后重启客户端并新建会话，可让它调用 `notescope_info`，确认 `version=1.0.2.2`、`partial_ring_fit=true`、`assisted_ring_check=true`。旧成片不会自动改动，想重新分析请提供原视频。

## 手元分析与正式导出

附上视频，说「分析手元」「用 NoteScope 复盘」或「看看这把掉在哪」。公开版的 `/ns` 和这些说法都走 `/ns test`。第一步由 NoteScope 接收原片，自动查谱、校时，本机判定后再复核待核音符。询问用法、排查报错、暂停和恢复不会另开一局。

- **为什么之前会拿到一份片段网页？** 旧版有些入口会把普通请求引向另一套逐页复核。复核中断后，聊天助手可能自行剪几段并写一个网页。这个网页不代表整局已经导出。现在先用插件预览，再生成完整成片和交互网页。若失败，请查看原始错误、任务号和已存进度，按断点处理。缺少文件时不能当作导出完成。
- **不开判定线也能取景。** 单手元的左侧近景从多帧中寻找实体外键的内沿和外沿，按机台平面上的两个同心圆校正斜拍。手挡住一部分时，沿用最近可靠位置。外键缺一部分时先检查剩余圆弧，已锁定的机位只在证据充足时跟随。手动框选和双画面内录按原设定处理。尽量让外键两圈都入镜。
- **星头绿了，紧接着星尾粉了？** 两颗分开核对。星尾的判定条可能提前亮起，旧版复核取图过晚会错过它。现在会向前取两帧，区分同键的星头和星尾。TOUCH 则多看手指移开后的画面。只有快慢提示、同一帧重复出现或几颗音符分不清时仍留待核。
- **怎样读复盘数字？** 普通复盘显示本机判定和待核复查结果。重点复核的旧流程会分列已确认、待核、未逐颗复核。未逐颗复核的部分不能算作全对。即使结算里少记了一个粉，也要找到能对应具体音符的画面才能写入。
- **导出和复查提速。** 同一段手元在复核不同页时复用已经核过的镜头运动轨迹。左侧近景与右侧判定表按需刷新，沿用原分辨率、帧率和编码参数。
- **不用重装已有模型。** 沿用 v1.0.2 的基础网络、DX 参数和 R8。旧成片不会自动重算。更新后重启客户端并新建对话，查看 `notescope_info` 的 `version=1.0.2.2`、`natural_workflow=test` 和 `delivery_policy=notescope_only`。

## 沿用 v1.0.2 的待核复核

**附上手元说「分析手元」即可。** 首轮由本机完成。看不清的按键先交给 R8，剩余待核才会发局部关键帧给当前对话里的 AI。复盘网页列出每轮补判数，点掉分记录能看到来源。视频右下角的小字会标明生成它的版本和 Designed By chuxin。

| 你关心的变化 | v1.0.1.5 | v1.0.2 起 |
| --- | --- | --- |
| 按键被手挡住 | 本地判定后，可以另外启用 R6.1 看待核建议 | 新增 10 个 R8 网络，分 5 组复查 18 个时间点，有一致证据时自动合并 |
| 仍然待核 | 普通复盘保留待核 | 每页最多 4 颗，每颗 8 帧。AI 看清等级和归属才补判，其他仍待核 |
| 确认后的结果 | 建议不改分 | 重算掉分、连击和徽章。成片、网页、逐颗记录使用同一份判定 |
| 想减少用量 | 可用本地模型判定 | 说「只用本地判定，不发待核图」。认歌和校时仍会给对话发必要样帧 |

**隐私和用量。** 默认复核会把待核音符附近的小图交给当前聊天服务，可能消耗更多输入和输出 token。插件不另接第三方 API。仅看见 FAST 或 LATE、画面重复、两颗共用同一处反馈或看不清等级时，保留待核。复核不改变已判音符，不按结算总分猜判，不进入训练库。旧成片不会自动重算。

**如何升级。** 首次使用请下载对应系统完整版并启用模型。装过基础模型的 Windows 玩家可直接用本版 Windows 程序更新包。保留解压后的目录结构，运行 Codex 或 DSH 安装入口，R8 会装到用户目录的 `.notescope/r8-g11`。原有 `.notescope/models` 中的 14 个基础网络和 DX 参数保留。使用 DSHA 或其他客户端时，请用新版 `setup.py models` 重新导入 v1.0.2.2 完整包。

**如何确认生效。** 重启客户端并新建会话，检查 `notescope_info` 的 `version=1.0.2.2`、`ai_review=true` 和 `r8.state=ready`。`notescope_ready` 的 `model_profile.matches_public=true` 和 `r8.tested=10` 表示基础网络匹配且 10 个新网络通过运行自检。自定义基础网络会跳过 R8，避免不同批次混用。

### 训练和复测分别说明了什么

- **训练选型。** 54 条手元、8,180 颗不同训练音符。R8 按曲目分组复测，从初始阶段 6,852 / 7,179 同级提高到第 11 阶段组合 7,078 / 7,179（98.59%），其中已知 MISS 从 83 / 111 提高到 100 / 111。末阶段多出一处密集段错级，所以选择第 7–11 阶段组合。
- **正式模块离线重放。** 53 首整曲共 53,566 颗，历史首轮待核从 2,098 颗降到 2,053 颗（3.92% → 3.83%）。R8 新增 45 颗，其中 28 颗为掉分。7 颗有固定标签并且同级，余下 38 颗缺少这份对照。另有一段片段单列。
- **仍需验证。** 上述视频都参与过开发。98.59% 是训练分组结果，两版没有各自在同一批新原片上跑盲测。离线重放没有加入对话 AI 的补判，实际结果还受取景、帧率、遮挡和所用模型影响。见 [R8 模型与测量方法](supplements/r8/README.md)。

## 取景、认歌与查谱

**已装过判定模型的 Windows 玩家**　推荐下载 [带多语言读字的程序更新包](https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX/releases/download/v1.0.2.2/NoteScope-v1.0.2.2-Windows-Cards.zip)。解压后先看 `START-HERE.txt`。更新插件、重启客户端并新建会话，请它查看 `notescope_info`。版本应为 `1.0.2.2`，`song_lookup.revision` 为 `1`，`card_reader_revision` 为 `2`。旧复盘不会自动重算。

1. **开场保留曲名卡所在的圆屏。** 竖拍时同一张图保留顶屏、圆屏和下方留边。定位不可靠会保留整帧。开场摆过手机时，同一轮可以补看开场和结算附近的六张全幅图。双画面若无法分清，先对照样帧确认手元和内录的位置。可以只告诉助手一部分曲名，再核对候选。单字或纯数字需在不同画面重复读到才会作为本机读字候选，玩家也可直接提供曲名。
2. **认到曲名后继续核对谱面。** 默认先查国服，缺少对应曲目、谱种或难度再查日服。Simai 缺正文、读取失败或物量不符时，会按已验证的谱面 ID 核对 WMC 的同谱文本。没有国服编号的日服曲可再查所属版本的公开目录。曲师栏为空的国服曲还要交叉核对同曲其他难度。总物量和 TAP、HOLD、SLIDE、TOUCH、BREAK 五类数量必须全部一致。仍有冲突就停止，不补造音符，也不替换玩家指定的本地谱面。
3. **确认模型装全了。** 请助手查看 `notescope_ready` 里的 `model_profile`，可不带视频单独检查。`loaded=14` 且 `matches_public=true` 代表已加载的基础判定网络与本版公开包逐一相符。发现文件却只加载 1 个时，请恢复完整的 `models` 目录及 `judge.bundle.json`，再检查是否另指定了旧模型路径。自定义模型可能显示不同。
4. **理解完整包里的 39 个网络。** 14 个用于基础判定，10 个用于 R8 待核复查，R6.1 中有 2 个可选网络给待核建议，另有 13 个研究网络。DX 数字参数另计。开场认曲、拿到谱面和首中尾校时均在逐颗判定之前。卡在其中一步时还没有本局判定结果，模型自检和物量核对也不能代表判定正确率。

**查谱例子**　《Latent Kingdom》DX EXPERT 的首份文本解析到 529 颗 TAP，总计 781 颗，和曲库不一致。新版对相同 ID 11612 另取公开谱面文本，读出 TAP 530、HOLD 99、SLIDE 39、TOUCH 46、BREAK 68，共 782 颗。通过分项检查后仍要确认校时。查谱未通过时，逐颗判定还没有开始。

**遇到同名或地区差异**　例如《Link》有两张标准紫谱。请对照曲师、BPM 和物量确认编号，查谱时再传 `chart_id`。无标题曲可用已核实的国服谱面 ID 配合谱种和难度。确认玩的是日服可以指定 `chart_region=jp`，国服指定 `chart_region=cn`。不同编号或指定地区的谱面分别缓存。出现冲突时不会自动切换地区来凑数。

**遇到认歌问题**　可以把原图里的完整曲名、谱种和难度告诉助手，继续当前这轮。准备编号闲置 30 分钟会过期。仅分享版本、模型自检摘要、错误码和谱面分项即可，不必公开原片、游戏账号或本机路径。独立查谱自检工具能在没有手元的情况下验证三张指定谱面并检查缓存。

**日文、单字和混合曲名**　请确认 `song_lookup.card_reader_revision=2`。[多语言读字包 Cards](https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX/releases/download/v1.0.2.2/NoteScope-v1.0.2.2-Cards.zip) 需要单独下载，Windows-Cards 组合包已附带。完整解压后，Windows 打开 `Cards/Enable-Cards.cmd`。macOS 和 Linux 使用插件实际运行的 Python。使用本版自带安装器的玩家可在解压目录运行 `~/.notescope/runtime/v1.0.2.2/bin/python -B Cards/enable_cards.py --enable --prompt-deps`。已安装 RapidOCR 时可离线启用。没有安装时会先询问，确认后才会用 pip 安装到当前环境。不要在一个 Python 环境混装不同的 OpenCV 或 ONNX Runtime 发行包。

查看 `song_lookup.card_reader_installed=true` 和 `multilingual_weights=verified`。前者说明可找到读字依赖，后者说明本机的多语言权重与指定文件一致。缺少附加权重时仍可使用 RapidOCR 自带识别器。缺少依赖、30 秒超时或手元没有完整曲名卡时，请补看原画或提供部分曲名。两个汉字或假名也可以查候选。相似假名或缺字只用于提示，确认前不能用来选谱或判分。此读字组件单独提供，不计入 39 个判定与研究网络。

**如何继续认曲**　沿用原视频和 `test_id` 调用 `notescope_chart`。传 `replay=title` 补看曲名卡。另一次传 `identify=true` 查候选，可附部分 `title`。省略曲名时仅在本机试读曲名卡，缺少 RapidOCR 仍能补图和按文字查曲。回传的 `card_hints` 仅是画面提示，曲名、谱种和难度都需确认。选好后省略 `identify` 和 `replay`，传完整曲名、谱种、难度和机位查谱校时。更换谱面后使用最新的 `test_args`。

## 星星尾出现 TOO LATE，为什么还在待核？

**旧版独立测试没有把灰色判定条的读字结果计入扣分。** 星星尾的判定条模型也没有单独的 MISS 类别。现在，`/ns test` 会沿谱面终点核对连续画面，再把确认的掉分写进复盘视频和网页。

| 画面上看到了什么 | 怎么判 |
| --- | --- |
| 灰色 TOO LATE | 看清完整字样、核对出现时间和终点后记一次 MISS，不额外标 LATE |
| 红蓝条上的 FAST 或 LATE | 结合下方的 GREAT 或 GOOD 小字判级。只看见快慢时保留待核 |
| 粉色或绿色判定条 | 对照快慢字，遮掉周围滑轨和其他判定的干扰，用同一模型在两种取景下确认等级 |

普通星星和 WiFi 星星都能复查。即使只有一条星星尾待核，程序也可以在三段同步检查都通过后，去另一侧的手元找证据。星头与尾巴各自计分，同拍按键不会代替星星尾。时间戳重复、只有一帧、两路证据冲突或叠星归属不清时，不会凭颜色或顶屏分差补判。

**已有模型的玩家只需更新程序。** 重启客户端，新建对话，确认 `notescope_info` 显示 `1.0.2.2`，`tail_feedback.revision` 为 `1` 且 `tail_feedback.opencv` 为 `true`。保留旧工程，附上**原视频**重新运行 `/ns test`。要查某一颗为什么待核，按 Note 编号查看 `inference.csv` 的「模型证据」和「待核原因」。实际扣分写在 `events.csv`。

[多语言组件与启用说明](app/clients/cards/README.md) · [复现星星尾合成测试](tests/verify_tail_synthetic.py) · [本版更新记录](app/CHANGELOG.md)

## 找到了谱，为什么大部分音符还待核？

**对上谱面只说明知道哪一拍该打哪颗。** 要知道这颗打成了什么，还得看画面里的判定字、按键灯或命中特效。旧版遇到内录和手元同屏时，可能只读到了缺字的内录。没有确认掉分时，旧画面会停在 101%，容易让人误以为打出了满分。

现在，内录里大量按键读不到字时，程序会分别检查开头、中间和结尾的两路画面。位置和时间都对得上，才用实体手元补查。原来已判的音符保持不变，两边都看不清或证据冲突的音符继续待核。**至少一半音符待核时，视频显示判定覆盖率和待核数，网页与总结图标明达成率未知。** 覆盖率只说明有多少音符得到了判定，不能用来推算准确率。

**检查旧复盘**　旧成片不会自动重算。要查看原有结果，下载[双画面检查工具](https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX/releases/download/v1.0.2.2/NoteScope-v1.0.2.2-Dual-Check.zip)。解压后用 `NoteScope-Check-Review.html` 打开旧复盘网页或推理明细。有原工程和原视频时还可用 `Check.cmd` 做本地对照。无需上传手元。

[双画面检查工具说明](tools/dual_check/README.md) · [可复现的合成测试](tests/verify_dual_synthetic.py)

## 自动查谱与更多客户端

**国服没有这张谱时，NoteScope 会接着查日服。** 例如《LAMIA》的 DX MASTER 直接在国服找到，999 颗。《ヤミナベ!!!!》的 DX MASTER 转到日服，1,006 颗。输入方式和以前一样，曲名里的感叹号和副标题要保留。已有 v1.0.1 模型可以继续用。

| 使用场景 | 下载与安装 |
| --- | --- |
| Codex、DeepSeek Harness（DSH） | 用对应系统的完整包。Windows 已有模型时可只下载程序更新包 |
| 安卓 DSHA | [DSHA 预览包](https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX/releases/download/v1.0.2.2/NoteScope-v1.0.2.2-DSHA-preview.zip) · 导入插件 ZIP 后用 `/ns doctor` 检查环境 |
| Google Antigravity | [Antigravity 与通用 MCP 预览包](https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX/releases/download/v1.0.2.2/NoteScope-v1.0.2.2-Antigravity-preview.zip) · 按包内说明检查依赖和安装插件 |
| Claude Code、Cursor、GitHub Copilot、TRAE | 下载上面的通用 MCP 包。解压后用 `python setup.py config` 加上 `claude`、`cursor`、`copilot` 或 `trae`，把输出合并到原配置 |
| 卡在找谱面 | [查谱自检工具](https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX/releases/download/v1.0.2.2/NoteScope-v1.0.2.2-Codex-Chart-Check.zip) · 不需要手元。要检查当前对话加载的插件，可请它只调用 `notescope_info`，确认 `version` 为 `1.0.2.2`、`chart_regions` 为 `["cn","jp"]` |

[其他客户端说明](app/clients/README.md)包含模型导入、安装步骤与验证范围。预览包不带模型。DSHA 尚未验证安卓真机。通用 MCP 客户端已测试配置命令和工具接口，菜单与斜杠命令取决于客户端。DSH、DSHA 和 Antigravity 的插件清单用兼容 SemVer 的 `1.0.2.2`，程序自检显示 `1.0.2.2`。

**查谱实测**　按 2026 年 12 月 25 日的[日服曲目表](https://maimai.sega.jp/song/)筛选版本号 27000 至 27008 的曲目，去掉宴会场，得到 47 首歌、48 张常规 MASTER 谱。Codex 与 DSH 分别用相同的页面快照核验，42 张通过，4 张正文为空，2 张分项数量冲突。测试用曲《Elusive Enforcer》DX MASTER 定数 13.9，五项共 999 颗，已通过。这个结果衡量当时能否取得并核实谱面，不能用来估算手元判定准确率。

## 沿用 v1.0.1 的 R6.1 模型

**手挡住判定字时，可以请两套本地网络再看一遍。** 在符合条件的整曲、双画面或片段独立测试的交互网页里展开「R6.1 待核建议」，点击时间回看。新版会在判定前后找 18 个时间点，检查两套模型是否读到同一档、是否有两帧支持，以及同键连打会不会把上一颗的字样算到下一颗。建议仍标待核，不改视频、分数、连击或训练库。

三个系统的完整包都带 **39 个 ONNX**。14 个基础网络和 DX 参数保留，新增 10 个 R8 网络。R6.1 增加 15 个辅助网络，其中 11 个是新训练的，4 个沿用 R5 系列。两套判定字网络接进 Codex 和 DSH。其他 13 个用于计数、局内达成率、灰字、DX 星数和遮挡归属的研究，配有输入说明与推理代码。完整包已包含这些文件，无需另下模型 ZIP。

| 平台 | 升级插件并启用 R6.1 |
| --- | --- |
| Windows | 新目录解压，先启用基础模型，再运行 `Enable-R61.cmd`，并安装 `app` 中使用的客户端。已启用同版基础模型可省去第一步 |
| macOS | `sh install.command install both --models --r61` |
| Linux | `sh install.sh install both --models --r61` |

只用一端时将 `both` 改为 `codex` 或 `dsh`。新手可直接用安装菜单。重启客户端，新建会话，检查 `notescope_info` 显示 `1.0.2.2` 且 `r61.state` 为 `enabled`。`NOTESCOPE_R61_MODELS=off` 可关闭，原模型目录不变。R6.1 建议仍需单独启用。旧版同名预览如果仍留在客户端，请重新安装并检查 `r61` 字段。

**模型训练记录**　截至本轮冻结，54 条手元中历轮共有 42 条入训。最新的判定字网络用了 40 条、24 首曲目、5,906 颗核读标注。遮挡轨迹网络从 2,590 颗真实音符构造 10,916 种遮挡情形。

**完整实验的盲测**　3 条新手元抽样 432 颗，排除 76 颗看不清的音符。可读样本同档从 340/356 增至 347/356（97.47%），掉分同档从 41/45 增至 44/45，全曲待核从 158/2,622 降至 140/2,622（5.34%）。标签由 AI 逐帧核读，尚未人工逐颗签核。完整实验使用另行校准的局内读数，公开插件只给判定字建议。这组成绩不能当作插件的整曲准确率。

[模型、训练原理和局限](supplements/r6.1/README.md) · [网络接口与摘要](supplements/r6.1/networks.json) · [汇总评测](supplements/r6.1/evaluation.json) · [可编辑参数](supplements/r6.1/parameters/) · [升级前的 v1.0.0](https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX/releases/tag/v1.0.0)

**Windows 上装过旧版的玩家**　已有模型可以继续用。解压程序更新包，运行 `Codex/Install.cmd` 或 `DSH/Install-DSH.cmd`，重启客户端并新建对话。请 AI 调用 `notescope_info`，确认版本为 `1.0.2.2` 且 `chart_regions` 包含 `cn` 和 `jp`。若仍显示旧版，先核对本次安装的客户端和插件目录。

**找谱和对音**　确认曲名、谱种和难度后，程序会自动找公开谱面，核对各类音符数量，再存到电脑里。下次可以直接用。看图、查谱、校时没有固定次数上限。默认只统计 AI 用量，想限制这一次的消耗才在命令末尾加 `budget:N`。

## 快速开始

### 装好后，第一把怎么复盘

1. **把手元发进新对话，说「分析手元」。** 没有必要重复指定插件或选择模式。也可以直接发送 `/ns test`。缺少判定权重时请先在完整包内启用。
2. **先看哪里掉得多。** 打开 `曲名-review.html`，让同名 MP4 留在旁边。柱子越高，代表这段掉的达成率越多。点柱子跳回失误前，再点“绝赞落”、GREAT、GOOD 或 MISS，只看你想练的判定。
3. **再看是哪种配置。** 例如“轴交互 6 / 19，31.6%”表示看清的 19 颗里有 6 颗掉分。实际扣了多少达成率要看旁边的损失值。想发给朋友就用 `曲名-review.zip`，解压后打开网页即可。

**待核** 表示这颗被手挡住、反光太强，或附近几颗的反馈分不清。待核暂时不扣分，也不能算作全黄。**覆盖率** 表示有多少颗已得到判定。例如 100 颗里有 4 颗待核，覆盖率就是 96%。要知道判对了多少，还得把每一颗和可靠标注对照。

**几个常见说法**

| 复盘里看到的词 | 对应这一把手元的哪件事 |
| --- | --- |
| 谱种、定数、物量 | 选 DX 谱还是标准谱，具体难度是多少，整张谱有多少颗。认错谱会让后面的判定跟着错位 |
| 取景、校时 | 找准圆屏和按键，再把谱面上的每颗音符对到手元里该打的那一刻 |
| 绝赞落 | BREAK 打出了普通 PERFECT。虽然也是黄字，仍可能少拿达成率 |
| 补音 | 保留拍键声和现场原声，再把同一版本的音乐对齐后混进去 |
| 本地模型、权重 | 电脑用来认判定的神经网络，以及它训练后保存的文件。装好后直接用，复盘一把无需重新训练 |

### 选择下载内容

| 你想做什么 | 选择哪一份 | 解压后能做什么 |
| --- | --- | --- |
| macOS 复盘 | `NoteScope-v1.0.2.2-Open-macOS.zip` | 用 `sh install.command` 选择安装 Codex 或 DSH，附公开模型与训练工具 |
| Linux 复盘 | `NoteScope-v1.0.2.2-Open-Linux.tar.gz` | 用 `sh install.sh` 选择安装 Codex 或 DSH，附公开模型与训练工具 |
| 第一次在 Windows 上用本地模型判掉分 | `NoteScope-v1.0.2.2-Open-Windows.zip` | `app/` 有双端程序，`models/` 有判定模型，`training/` 有训练代码和数值参数，`data/` 有统计与合成样例 |
| Windows 上查看代码或更新已有模型的插件 | `NoteScope-v1.0.2.2-Windows.zip` | 双端程序、R8 权重和对应代码。基础网络与 DX 参数沿用原安装 |
| Windows 已有判定模型，想加强认歌 | [Windows-Cards.zip](https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX/releases/download/v1.0.2.2/NoteScope-v1.0.2.2-Windows-Cards.zip) | 两端程序、查谱自检和可选中日英读字组件，原有判定模型继续用 |
| 给现有 v1.0.2.2 单独增加多语言曲名卡 | [Cards.zip](https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX/releases/download/v1.0.2.2/NoteScope-v1.0.2.2-Cards.zip) | 只用于读曲名。先安装插件和依赖，再启用 |
| 只研究 R6.1 模型 | `NoteScope-v1.0.2.2-Models-R6.1.zip` | 15 个辅助网络、数值参数、结构、验证、微调与导出代码。无需登录 |
| 双画面大量待核或星星尾缺字 | `NoteScope-v1.0.2.2-Dual-Check.zip` | 可离线读旧复盘网页或明细。有原工程和原视频时，还能比较两路画面 |
| Windows 上只装一个客户端 | 解压上面任一包并进入对应客户端目录 | 完整版先进入 `app/`，程序更新包从根目录进入 `Codex/` 或 `DSH/` |

整个流程不需要原作者的训练库。自检使用合成音画，不用登录 Codex 或 DeepSeek，也不会启动真实视频任务。Windows 下载后先用 `Get-FileHash -Algorithm SHA256 文件名` 对照可信渠道给出的校验值，完整解压到长期保留的目录。对来源不明的模型和安装器不要直接运行。

## macOS 和 Linux 安装

先下载对应系统的完整包，解压到普通用户可写的目录，打开终端并进入解压后的文件夹。两个包都能安装 Codex、DeepSeek Harness（DSH）或两者。程序会把运行用的插件和 Python 依赖保存在当前用户目录。安装后可以移走下载目录，保留压缩包方便以后检查和卸载。

**平台测试**　此前在苹果芯片的 Mac 和 Ubuntu 24.04 的 x86-64 环境中，使用 Python 3.12、Codex CLI 0.171.0 和 DSH 0.3.0-rc.4 的 Web 配置。验证包括安装、重复安装、移动解压目录、当时版本的两端工具、中文画面、Simai 读谱、公开权重推理、合成视频混音导出和卸载。测试没用私人手元或付费模型。其他环境的验证情况及运行日志见[本次发布记录](https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX/releases/tag/v1.0.2.2)。

### 准备命令行工具

- 准备 64 位 Python 3.12（含 `venv` 和 `pip`）、Node.js 24.22.3 或更新的 24.x 版本、含 libx264 和 AAC 的 FFmpeg 以及 ffprobe。确认 `node --version`、`ffmpeg -version`、`ffprobe -version` 在当前终端有输出。
- macOS 已安装 Homebrew 时可用 `brew install python@3.12 node@24 ffmpeg`。若终端找不到 Node.js，在同一终端运行 `export PATH="$(brew --prefix node@24)/bin:$PATH"`。
- Ubuntu 24.04 可用 `sudo apt install python3 python3-venv ffmpeg fonts-noto-cjk libgl1 libglib2.0-0t64` 安装基础工具和中文字体。另按 [Node.js 安装说明](https://nodejs.org/en/download) 准备上面指定的版本。
- 只安装你使用的客户端。已有对应命令可以跳过。使用 [Codex 插件](https://developers.openai.com/plugins/build/plugins) 前检查 `codex --version` 和 `codex plugin --help`。使用 [DSH Web](https://github.com/deepseek-ai/deepseek-harness/blob/master/apps/cli/README.md) 前检查 `dsh --version` 和 `pnpm --version`。下面是本次测试用的版本，在用户可写的 npm 环境中运行需要的那一行。

```sh
npm install -g @openai/codex@0.171.0
npm install -g @deepseek-ai/dsh@0.3.0-rc.4 pnpm@11.28.5
```

### 选择一个插件或两端都装

在下载目录用 `shasum -a 256 NoteScope-v1.0.2.2-Open-macOS.zip` 或 `sha256sum NoteScope-v1.0.2.2-Open-Linux.tar.gz` 对照发布页的 `SHA256SUMS.txt`。下面的命令从解压后的目录运行。直接执行第一列的命令会显示中文菜单。

| 系统 | 安装 Codex 并启用模型 | 安装 DSH Web 并启用模型 |
| --- | --- | --- |
| macOS · `sh install.command` | `sh install.command install codex --models` | `sh install.command install dsh --models` |
| Linux · `sh install.sh` | `sh install.sh install codex --models` | `sh install.sh install dsh --models` |

- 想两端都装，把 `codex` 或 `dsh` 换成 `both`。只装插件、继续用自己的模型时去掉 `--models`。不要用 `sudo` 启动 NoteScope。安装器首次联网下载 Python 依赖，随后用合成样例自检，再注册插件。指定解释器时可设置 `NOTESCOPE_PYTHON` 为 Python 的绝对路径。
- DSH 默认安装到 `web`。这套命令适合在当前电脑运行的 DSH Web，远程服务器的 DSH 无法直接读取你电脑里的视频。已安装且初始化 DSH 桌面版时，先退出桌面版，使用它提供的命令行，加 `--profile desktop`。已有的 `tui` 配置可选 `--profile tui`。检查和卸载时要选择同一个配置。
- 重启客户端并新建对话，选能看图的模型。附上视频说「分析手元」，或在 DSH 发送 `/ns test`。
- 安装器只启用经过清单验证的公开模型。在 `~/.notescope/models` 找到另一套文件时会保留并停止。已有 `NOTESCOPE_JUDGE_MODEL` 或 `NOTESCOPE_DX_MODEL` 时这些变量优先。各插件安装到 `~/.notescope/plugins`，独立 Python 环境在 `~/.notescope/runtime/v1.0.2.2`。安装器不更改系统 Python。

### 检查和卸载

| 目的 | macOS | Linux |
| --- | --- | --- |
| 只检查发行文件，不安装 | `sh install.command verify` | `sh install.sh verify` |
| 检查已安装的 Codex | `sh install.command check codex` | `sh install.sh check codex` |
| 检查已安装的 DSH Web | `sh install.command check dsh` | `sh install.sh check dsh` |
| 移除已注册的两端插件 | `sh install.command remove both` | `sh install.sh remove both` |

只移除一端时把 `both` 改为 `codex` 或 `dsh`。卸载不会清理模型、训练库、工程、下载、运行环境或本地版本副本。安装器已包含本地判定和辅助读字所需的 ONNX Runtime、OpenCV 与 RapidOCR。需要其他可选组件时，使用 `~/.notescope/runtime/v1.0.2.2/bin/python -m pip` 管理同一个环境。

**从源码使用**　可用 `sh ports/install.sh` 打开同一菜单。macOS 和 Linux 完整包还在顶层提供各自的安装入口。旧版仍可到 [v1.0.0 发布页](https://github.com/chuxinqwqmiao-maker/NoteScope-For-MAIMAIDX/releases/tag/v1.0.0) 获取。

## Windows 安装

### 准备环境

- Windows x64 和 64 位 Python 3.10 或更高版本。推荐 3.13。确认 `python -c "import sys; print(sys.executable)"` 显示的解释器与插件使用的一致。
- `ffmpeg` 与 `ffprobe` 需在 PATH 中，FFmpeg 需支持 libx264 和 AAC。读取 Simai 谱面与完整回归还需要 Node.js。
- 分析真实手元时选装 Codex 或 DSH 及相应命令行工具，选择能看图的 AI。只做模型自检无需 GPU。训练依赖另装，日常复盘无需安装 PyTorch。
- 以下命令在 PowerShell 中运行。请在完整开放包根目录运行，双端源码位于 `app/`。 阅读到单端说明时，按该说明切换到对应目录。

```powershell
python --version
ffmpeg -version
ffprobe -version
node --version
python -m pip install -r .\app\Codex\requirements.txt
python -B -X utf8 .\app\quickcheck.py
```

上面只装 Pillow 和 NumPy。自检会合成一秒带声音的视频，检查编码、读回与两端工具。还可以双击 `Check-Windows.cmd`。继续安装本地识别、画面校正与可选检索依赖。

```powershell
python -m pip install -r .\app\Codex\plugins\notescope\requirements-c.txt yt-dlp
python -B -X utf8 .\manage_models.py check
```

### 验证与启用本地模型

1. `python manage_models.py verify` 核验 16 个基础运行文件以及 R6.1 的 15 个网络和 15 份可编辑参数。`check` 还会在两个插件里运行合成推理。需要完整回归可用 `python manage_models.py check --full`。双击 `Check-Models.cmd` 也可执行常规检查。
2. 临时使用时，可在同一个 PowerShell 进程中设置下面两个变量，让从它启动的程序读取当前模型。已启动的桌面客户端不一定继承新值。

```powershell
$env:NOTESCOPE_JUDGE_MODEL = (Resolve-Path .\models\judge.onnx).Path
$env:NOTESCOPE_DX_MODEL = (Resolve-Path .\models\dx-simple.npz).Path
```

3. 如决定在本机启用，可运行 `python manage_models.py enable` 或双击 `Enable-Models.cmd`。检查通过后输入 `Y` 才会向 `%USERPROFILE%\.notescope\models` 复制文件。已有不同内容会停止并保留原目录。旧模型仍需使用时，请选独立路径。显式环境变量优先。
4. `judge.bundle.json` 把主检测器和 13 个辅助 ONNX 绑定为一套。`dx-simple.npz` 供 DX 辅助分析单独加载。无需导入旧库，也无需将 `training/parameters` 复制到模型目录。

### 安装客户端

| 客户端 | 操作 | 第一次分析 |
| --- | --- | --- |
| Codex | 确认 `codex` 可用，运行 `Install.cmd`。可在 Codex 目录执行 `python setup_codex.py check` | 重启并新建对话，附上视频，发送“用 NoteScope 分析这段手元，导出视频和网页” |
| DSH | 先初始化桌面配置，从托盘退出，确认 `dsh` 可用，运行 `Install-DSH.cmd`，选 1 安装，选 4 检查 | 重启并新建对话，附上视频，发送 `/ns test` 或说「分析手元」 |

任选一端即可。两个客户端分别安装，各有入口和运行配置。安装器首次运行可能调用 pip，更新前保留旧配置与自改源码。用 `notescope_info` 或客户端帮助确认加载的版本为 **v1.0.2.2**。Codex 由 `ns` 技能调用工具，直接说需求即可。下文的斜杠命令适用于 DSH。

## 怎样开始复盘

| 你想做什么 | 可以直接这样说 | 插件怎么处理 |
| --- | --- | --- |
| 看第一次复盘 | 附上视频，说「分析手元」 | 自检、认歌、查谱校时、本地判定、复核剩余待核并导出 |
| 找掉分多的地方 | 「帮我看看这把掉在哪」 | 同一套分析，打开网页后可按失分、配置和判定筛选 |
| 只保留现场声 | 「复盘这段手元，只保留原声」 | DSH 也可用 `/ns test --original`。需要参考音源时请说明并提供有权使用的文件 |
| 恢复原任务 | `/ns resume 任务编号` | 仅续做原来的工作。已判完的任务只恢复导出，已停用的旧模式不会重新启动 |
| 修订已有记录 | 「把这份工程里第 128 颗再核对一下」 | 明确指定原工程、原视频和音符，另存修订稿，保留原结果 |

没有视频时，先补上附件或电脑能读到的路径。问用法、查看进度、暂停或取消不会启动新一轮。客户端需要加载 NoteScope 并能查看插件返回的样帧。不同客户端对自然语言和斜杠指令的支持不同，无法直接输入斜杠时可说「用 NoteScope 分析手元」。

默认只统计用量，不设次数或 token 上限。Codex 和 DSH 可在本轮请求末尾写一次 `budget:250000`，范围为 1,000 至 100,000,000。恢复时不沿用上轮额度。没有用量数据的客户端无法执行预算，系统会提示。详情见下文的「任务、路径和用量」。

## 从视频到复盘

新视频只进入 `/ns test`。下图里，查谱和校时使用同一轮编号。确认后只启动一次本地判定，后续预览、导出和复看沿用这份结果。

```mermaid
flowchart TD
  A["01 附视频说「分析手元」或发送 /ns test"] --> B["02 自检本地权重、读取内嵌样帧"]
  B --> C{"03 看清曲名、谱种、难度和取景了吗"}
  C -->|"看不清"| D["补看曲名卡和结算，查候选或请玩家补充"]
  D --> C
  C -->|"已确认"| E["04 复用已验缓存，缺谱先查国服，再查日服"]
  E --> F["05 核对物量、镜像、首中尾时间和音源"]
  F --> G{"06 谱面和校时都可靠了吗"}
  G -->|"证据不足"| H["说明原因并停止，保留查到的线索"]
  G -->|"已核实"| I["07 按 test_args 启动一次本地 ONNX 判定"]
  I --> J["08 R8 复查按键，AI 只看剩余待核的关键帧"]
  J --> K["09 合并有证据的判定，预览并导出复盘"]
  K --> L["10 点击时间轴回看，按判定和配置筛选"]
  L -->|"明确要求改判"| M["只核对指定音符，另存修订稿"]
  L -->|"无需修改"| N["保留原复盘和工程"]
```

- 权重不可用、取景看不清或无法确认同一张谱时，先说明缺少哪项。可用原编号补图或更正曲名，无需反复从头启动。
- `notescope_ready` 返回样帧和 `test_id`。`notescope_chart` 核实谱面并产生 `test_args`。调用 `notescope_test` 后按 `next_action` 继续。若返回 `notescope_pending`，先用 `pending_args` 获取局部图，每页提交全部编号。图未显示可用 `show` 重取，无法读图用 `finish` 保留其余待核。完成后用 `render_args` 预览再导出。要跳过对话复核，开始判定时传 `ai_review=false`。

### 谁在执行每一步

| 环节 | 你和 AI 做什么 | 电脑自动做什么 |
| --- | --- | --- |
| 认歌 | 看手元截图，确认曲名、DX / 标准、难度和机位 | ffprobe 获取时长、宽高、音轨，抽图、列本机谱面候选 |
| 找谱 | 核对是不是这张谱，有没有选错难度或版本 | 找公开谱面，核对五种音符各有多少颗，记下节拍和星星轨迹，缓存到电脑里 |
| 对音和对画面 | 看八个键有没有左右反，检查开头、中间和结尾的节拍是否对得上 | 把拍斜的圆屏校正，按按键节奏和音乐找首音，检查后半首有没有越走越偏 |
| 本地首轮 | 确认谱面和时间轴 | 基础网络判定，R8 多帧复查待核按键 |
| 待核复核 | 看局部关键帧，提交清晰判定或保留待核 | 核验页码、音符编号、证据时刻和归属，合并后重新统计 |
| 对分 | 对照实机成绩回看失误 | 只统计已识别的扣分，保留待核和不确定区间 |
| 看复盘 | 点柱子回放掉分前后，按判定和配置筛选 | 混入音乐，生成视频、网页，网页可另存总结图 |
| 模型更新 | 筛选可用来源，审核标注，比较独立测试结果 | 数据集导出、显式训练、模型转换与自检 |

本机脚本、神经网络判定、FFmpeg 编码和网页交互本身消耗 0 个大模型 token。发给 AI 的画面、文字和工具返回的信息仍会计入用量。核实画面中的曲目信息和视觉复核需要你选的 AI 能看图。本项目不会自动切换 AI 提供方，也不会把 Codex 和 DSH 的对话拼成一个训练任务。

### 01–03　先确认要分析的是哪一张谱

1. **看视频里的有效区域。** 区分只有手元的 `handcam` 和同时出现机台内录、实体手元的 `dual`。后者可以从内录读判定，再回看手元里的按键灯和动作。保留足够的起始、结束画面，有助于核对整曲条件。
2. **从曲名缩小到唯一谱面。** 曲名相同可能对应不同谱种、难度或版本。先核 DX / 标准和难度，再对 TAP、HOLD、SLIDE、TOUCH、BREAK 五类物量与总数。DX 展示编号用基础曲号加 10000，标准使用基础曲号。曲绘和音源仍按歌曲查找。核实到定数时保留一位小数，只有标称等级就只显示等级。
3. **自动查谱和校时。** AI 直接看 `notescope_ready` 的内嵌样帧。核实曲名、谱种、难度和取景后，给 `notescope_chart` 传 `video`、`title`、`chart_type`（`dx` 或 `standard`）和 `difficulty`。同一轮还要传 `test_id`、`scene`。省略 `chart` 就会自动联网查谱，沿用返回的 `chart` 和 `level`。先找音源时 `notescope_music_search` 也能自动查谱。指定本机谱面则跳过自动下载。
   - **先查国服，缺谱再查日服。** [落雪曲库](https://maimai.lxns.net/) 没有这首歌、这个谱种或指定难度时，插件会核对[日服官方曲目](https://maimai.sega.jp/song/)及 [arcade-songs](https://arcade-songs.zetaraku.dev/maimai/) 中的曲名、作者、谱种、难度、等级和分项物量。例如 `LAMIA` 的 DX MASTER 走国服，`ヤミナベ!!!!` 的 DX MASTER 可以转到日服。国服连接失败、同名冲突或画面物量不符时会明确提示。无需输入服务器参数。
   - 插件按谱种读取 Simai 的 [DX 目录](https://w.atwiki.jp/simai/pages/808.html) 或 [标准谱目录](https://w.atwiki.jp/simai/pages/32.html)，只从同站数字编号页面提取指定难度。目录已列出歌名的页面也可能还没填谱。只有本机解析无警告，且 TAP、HOLD、SLIDE、TOUCH、BREAK 和总数全部对上才缓存。仍可核对视频旁和 `~/.notescope/charts` 下的本机候选。
   - 在 `notescope_info` 里看到 `chart_regions` 为 `["cn","jp"]` 即已加载此功能。查谱结果的 `region` 表示核验所用的曲库，无法据此判断玩家在哪个服务器游玩。日服独有曲目没有可靠编号时，复盘中 ID 显示为 `—`。定数以谱面资料为准。
   - 核验通过的谱面放在 `~/.notescope/charts/online-v1`。命中后复查内容和物量，七天内复用。可传 `refresh_chart=true` 重新获取。网络不可用时可复用通过检查的旧缓存。音源还需另行对齐，`--original` 只关闭补音。
   - 取景和校时图随工具返回。图未显示时用同一 `video`、`test_id` 调 `notescope_chart` 并传 `replay=overview` 或 `replay=sync`。仅重发当前测试已有图像，不需要 `read_image`、目录遍历或脚本下载。
   - **同一把手元只需对一次时间。** 开头、中间、结尾都对上后，电脑会记住这局的谱面、镜像和整条时间轴。判定、预览、正式成片都沿用这次校时。若换了手元、改了谱面或校时编号已失效，需要重新核对。`/ns test` 会自动传递编号，玩家不用抄时间或填参数。
4. **建立音符清单。** 解析时间、键位、触摸区、长度、星头和路径，按时间编号。星头按谱面归 TAP 或 BREAK，各条星星的终点另有记录。WiFi 轨迹按一条处理，叠星需分辨各自的反馈。只分析片段也要保留全谱的计分分母和音符编号。

### 04–05　让画面、谱面、音乐落在同一条时间线上

**空间校正。** 先确定圆屏范围与八键顺序，再核实内外圈判定位置、画面旋转、镜像和遮挡。双画面分别指定内录框 `capture` 和实体圆屏 `hand_ring`。分数区只框百分数，排除连击数。透视四角按左上、右上、左下、右下输入。自动识别不稳定时查看首中尾样帧，机位突变要重新取景。裁切放大无法找回原片里已经糊掉的字。

**谱面时间。** `offset` 表示谱面时间 0 对应的原片秒数。若第一颗位于视频 12.400 秒，固定偏移下，第 30 秒的音符在 42.400 秒。若越到结尾越偏，可用至少两对严格递增的 `[谱面秒, 视频秒]` 锚点。在相邻锚点 `(a,b)`、`(c,d)` 之间按下式计算。

```text
视频秒 = b + (谱面秒 − a) × (d − b) ÷ (c − a)
```

例如 `[0,12.400]` 和 `[120,132.520]` 表示每 60 秒累积 60 毫秒差异。第 60 秒应取 72.460 秒。HOLD 的起点和终点分别转换。锚点外沿最近一段的斜率延伸。代码检查每段斜率在 0.9 到 1.1 之间，同时指定首音时两种结果相差超过 50 毫秒会要求重查。实际校时还要看开头、中间、结尾的键位反馈，不能只匹配第一拍。

**音乐时间。** 音频文件开头可能有前奏，不能把它的第 0 秒直接贴在第一颗音符上。自动匹配路径将录音转为时频特征，对音量和频带做归一化，用频域互相关搜索共同片段，再检查多个局部窗口中的偏差，估计平移与速率。共同音乐太短、主峰不清晰、同一副歌有多个近似峰时，需要换版本或给出同拍锚点。视频校时锚点和音频参考点解决的是两件事。

**混音验收。** 按重叠区间截取参考音源，必要时进行速率校正，设置音量、延时和淡入淡出。原片有声音时保留现场与按键声。预览通过后再编码。明确要求混音而无法核实来源或覆盖时会停止，默认尝试失败也应说明原因。验收看正式导出中的 `audio=reference_mixed`、`mix.coverage` 和 `audio_check.verified_aac_packets`，再抽听开头、中段、结尾。编码出 AAC 音轨本身无法证明补音或对齐成功。

### 06　把一帧里的字分配给具体音符

一颗音符有三个容易混淆的时刻。**谱面时间**是预期判定点，**反馈起点**是画面首次出现本次特效的时间，**证据帧时间**是实际读到清晰字或色块的时间。三者可能相差数帧。模型先看预期键位和前后窗口，再判断这次出现的反馈归谁。

- **单帧检测**先定位判定文字和类别。只有主检测器的兼容模式会核对前后帧和相邻位置。连续帧组合还会看文字轨迹、出现时刻、触摸特效、外圈灯光、星星判定条等。各分支按音符类型和现有证据选用。
- **快慢与等级分开。** FAST / LATE 描述方向，普通 TAP 只见蓝字或红字不能推出 GREAT。隐藏等级时检查本颗新出现的星簇。粉、绿分别支持 GREAT、GOOD。绝赞出现属于本颗的新快慢提示时还需结合黄星等证据分档。过路滑星、残留灯光和旧字单独不足以判级。
- **处理近邻。** 同键连打时看前一颗字何时消退、这颗是否有新触发、后一颗是否已到。一个字不能给相邻两颗重复扣分。MISS 可能延迟，符合条件时在约 190–430 毫秒后补查，仍需排除同键冲突。
- **处理特殊音符。** HOLD 的结束时间影响结算。星头和星星终点分别检查，掉分的星星用 `★1z5★`、`★1w5★` 这类谱面写法标明路径。滑尾灰色 TOO LATE 对应 MISS。重叠、反光或手部遮挡导致归属不清时保留待核。
- **区分结果的含义。** `CRITICAL_PERFECT` 和 `PERFECT` 是具体等级。`NORMAL` 仅说明没有观察到需要扣分的判定，无法保证精确区分两类黄字。`UNCERTAIN` 表示证据不足。局部复核中还可能有尚未查看的音符。后三者应分开理解。

### 07　明确要求改判已有工程时，如何核对分差

普通分析不根据分数改判。只有显式复核已有工程时，才把可读的顶屏数值沿时间排列。默认 `decrement` 从上限减损失，`accumulate` 对应从 0% 起加。后者需按当时已结算音符的类型、权重、HOLD 尾判和绝赞奖励估算进度。把后半段的分数拿来对比前半段会制造假异常。反光时保留最近读数的真实时间，缺失处留空。

1. 计算每个检查点之前已确认损失的上下界，和同一时刻的实读数比较。片段需要同一段的起点和可获得分值。
2. 找到最早冲突的一段。若前后跨度很大且中间分数可读，就补查中点缩小范围。看不清时改查候选反馈。圆屏五档累计计数或结算表可辅助排除不可能的解释。
3. 只把需要确认的几帧交给 AI 再看一次。检查同键邻居、出现顺序与颜色，采纳新证据后重算。普通 PERFECT 和绝赞落可能在同一列，不能凭列数直接定位是哪颗绝赞。
4. 默认聚焦复核每页最多 4 颗，按未核分差逐段复核。分数不可读时只选有独立线索的候选。证据用尽、手动暂停或本轮指定的预算耗尽时保留未核项和剩余差异。总分相符也可能有两处错误抵消。

可选圆屏计数网络需要单独准备 `dx-simple.counter.onnx`，完整开放包也未附这项可选模型。可用实读检查点辅助。根据计数和总分推算的候选不能直接变成单颗训练标签。独立测试跳过上述成绩核对。

## 如何计算达成率

这里解释 [core.py](app/Codex/plugins/notescope/core.py) 的计分实现。界面以 `%` 显示达成率差值。举例说，101.0000% 变成 100.8925%，记作损失 0.1075%。这是两次读数相减的结果，不再除以原成绩。

设五类总物量依次为 `T, H, S, X, B`，其中 `X` 是 TOUCH，`B` 是 BREAK。基础总权重 `W = T + 2H + 3S + X + 5B`，一个权重单位值 `u = 100 / W`。有绝赞的整曲通常以 101.0000% 为上限。普通音符权重 `w` 分别为 1、2、3、1。以下各项都是损失数值，绝赞列只在 `B > 0` 时使用。

| 判定 | 普通音符 | BREAK |
| --- | --- | --- |
| CRITICAL PERFECT | 0 | 0 |
| PERFECT | 0 | 绝赞落，两种小档为 `0.25/B` 或 `0.50/B` |
| GREAT | `0.2 × w × u` | `u + 0.6/B`、`2u + 0.6/B` 或 `2.5u + 0.6/B` |
| GOOD | `0.5 × w × u` | `3u + 0.7/B` |
| MISS | `w × u` | `5u + 1/B` |

**算一组虚构的掉分。** 假设全谱 `W = 1000`、`B = 20`，一颗 TAP GREAT 损失 0.0200%，一颗 HOLD GOOD 损失 0.1000%。再出现一颗只看清 PERFECT 的绝赞，额外损失落在 0.0125% 到 0.0250%。三次合计损失 0.1325% 到 0.1450%，从 101.0000% 扣除后得到 **100.8550% 到 100.8675%**。

这段区间只描述已经识别的扣分和未分清的小档。待核没有计入，实际成绩仍可能更低。若同一时刻实读 100.8300%，即使按最大损失算仍差 0.0250%，应回查漏判、错位和读数。差值本身无法唯一确定某颗的判定。

## 如何阅读复盘

### 成片和交互图

- **视频**将圆屏、手元、时间轴和判定记录放在一起。Achievement 为最后可核实的成绩或相应结果，实时栏展示 101% 减去已识别损失。橙、粉、绿、灰依次表示绝赞落、GREAT、GOOD、MISS。累计表用同色圆点。星头按原计分类别显示，轨迹保留反馈。
- **连击**按判定发生顺序累计，只有 MISS 断连。COMBO/MAX COMBO 展示最大连击和可达总数。缺少关键判定时可显示范围。整曲证据充分时显示 FC 或 AP，AP 优先，结算中的 FC+、AP+ 可保留。片段不发整曲徽章。
- **交互网页**默认每 5 秒一柱，可按曲目切换 2、5、10 秒。实色为已知下限，斜纹补至上限。点击柱子跳到第一处掉分前约 1.5 秒。可按音符类型、绝赞落、GREAT、GOOD、MISS 筛选，待核单查。当前筛选可导出总结 PNG。
- **练习建议**分别看“哪里掉分最多”和“本局易错配置”。前者按时间段内损失衡量，后者为所选等级掉分颗数 ÷ 该配置非待核颗数。排名要求至少 12 颗非待核且至少 3 颗目标掉分。例如 6/19 约为 31.6%，不能理解成扣了 31.6% 达成率。
- **谱面配置**按键位、节奏和轨迹归类。均匀同键 2–3 颗为子弹，4–7 颗为短纵连，8 颗起为长纵连。同向相邻 3–7 颗为扫键，8 颗起为转圈。固定一侧、另一侧换键为轴交互，另有交互、散打交互、错位和各类星星。归类能定位练习段，具体是哪只手在打、有没有换手，还要回看手元。

### 工程文件和对外分享

**等成片时不用反复问 AI。** 视频由你的电脑生成。独立测试查进度时，插件会在本机等一会儿，完成或停止后立即返回。DSH 单次最多等 120 秒，Codex 默认最多等 20 秒。这个时间只影响多久更新一次进度，不会中断导出。查询等待和视频编码会同时发生，看报告时不用把两段时间相加。

独立测试正式导出后，先看 `曲名-review` 文件夹。视频和网页同名，挪位置时一起移动。`曲名-review.zip` 只装这两个文件，方便发给朋友。安装了 Python 的 Playwright 和可用的 Chromium、Edge 或 Chrome 时，还会尝试在本机保存 `曲名-review.png`。没有自动出图时，打开网页点“保存总结图”即可，也可以先筛选判定再保存。

| 文件 | 用途 |
| --- | --- |
| `NoteScope.mp4`、`review.html` | 分析视频和交互回放。放在同一文件夹打开网页。只看视频时只需 MP4 |
| `review.notescope.json`、`events.csv`、`statistics.csv` | 继续编辑、追踪掉分和查看汇总 |
| `inference.csv`、`inference.json` | 独立测试的逐颗结论、选用帧、置信度、原因和检测细节 |
| `score-review.json`、`score-trace.json` | 核分报告和可用的分数轨迹，有相关步骤时生成 |
| `audit.html`、`decisions.json` | 在校验台修改，手动导出修订。以新目录保留修订版 |
| `collection.json` | 采集批次、写入和跳过情况，撤销批次时使用 |
| `usage.json`、`usage-stages.csv` | 每一步用了多少时间和 token。部分客户端不提供完整用量，缺失项留空 |

分享前先解压试播，拖动时间轴、点柱子并听声音。工程、原片、标框、断点和用量报告留在本机。成片仍可能出现人脸、店铺、成绩、音乐和对话，分享前需检查。

## 模型是怎么训练的

NoteScope 采用**有监督学习**。模型在训练时看到的是与特定任务对应的图片、连续小片段、相对时间和标注。训练目标是学会定位文字、分清等级、识别发生时刻和判断证据是否可靠。实际复盘时，脚本用谱面提供的时间、位置和音符类型约束推理，再用计分公式汇总。

Codex 或 DeepSeek 可以协助筛图和复核，人工也可以修订。真正更新参数的是本机训练程序。再发给 AI 一条手元、把视频放进 `practice` 目录、写入样本库、执行独立测试，这四个动作都不会自行更新权重。训练会改变 NoteScope 的专用小网络，不会改动 GPT 或 DeepSeek 的参数。

```mermaid
flowchart TD
  V["获授权的原始视频"] --> H["按内容去重，标记同场次和拍摄条件"]
  H --> P["定取景与校时，产生逐颗候选和邻帧"]
  P --> R{"能独立确认本颗的新证据吗"}
  R -->|"看不清或归属冲突"| U["待核或跳过，记录原因"]
  R -->|"完整等级字和框"| B["采集库或已审检测数据集"]
  R -->|"人工确认的时序和特效"| C["另行构造连续帧与多任务标签"]
  B --> S["按来源分训练、验证、最终测试"]
  C --> S
  S --> T["只用训练组做增强、重采样和参数更新"]
  T --> E["验证组选轮次和阈值"]
  E -->|"调整训练方案"| T
  E --> O["导出候选 ONNX，核对输入输出和组合清单"]
  O --> Q["在未参与调试的视频上评测掉分与待核"]
  Q -->|"达到目标，经确认"| J["保留旧模型，启用候选"]
  Q -->|"发现弱点"| K["分析误差，补采独立来源并另留新测试集"]
  K --> H
```

### 训练数据从哪里来

下表是随包发布的基础模型。表里的来源条数和样本量属于对应模型的训练记录。判定字检测器最后一个阶段用了 13 条手元、3,759 张图，多帧判定网络用了 11,307 组样本。各网络可以使用同一条手元，不能把各行的来源条数相加。v1.0.1 新增的 15 个辅助网络另见 [R6.1 训练记录](supplements/r6.1/training.json)。

1. **取得有权使用的素材。** 覆盖不同机位、屏幕位置、画质、帧率、反光、遮挡、手速和谱面配置。原片留在自己的私有目录。记录同场次关系，转码、裁切和左右画面仍算同一来源。
2. **把片段对应到具体音符。** 查谱和校时后，按预期键位取图，查看临近帧与相邻音符。若同一段 FAST 字持续了几帧，要先确认它是哪次按键触发的。顶屏分数和五档计数可提示哪里值得再看。
3. **区分检测标注与时序标注。** 等级字检测在 180×140 小图上框出完整新字，记录 `[左, 上, 右, 下]` 像素坐标。导出时换算成 YOLO 的类别编号、归一化中心和宽高。只有能确认无独立等级字的图才能作为背景负样本。看不清的字不能一概当背景。方向、出现时刻、特效阶段和星星路径则需要额外的序列标签。
4. **处理修改记录。** 采集库按原片标识和 Note 编号识别重复项，保留修订历史，人工决定优先。核分有疑点时，仍须能独立证实是本颗新字才能采集。自动候选、差值猜测、单独的 FAST/LATE、无框 `NORMAL` 不能直接作五类检测标签。
5. **防止训练和测试串片。** 同一局的原片、转码、剪辑和相邻帧要放在同一组。训练组更新参数，验证组用于调参，最终测试组在定案之后才打开。用测试失败画面修改过规则后，这批数据就属于开发验证，需要再找新的独立测试集。

### 为什么要分多个网络

单帧里看到一行 GREAT 只能说明画面里有这个字。还要确认它是否刚出现、属于哪一键、是否是上一颗残留、星星是否刚到终点。从 v1.0.0 保留的基础组合包含一个五类主检测器和 13 个辅助网络。部分辅助网络读单图，部分读取连续帧。脚本按场景选择分支，融合时还要检查置信度、证据位置、时序冲突与谱面约束。

下表是与公开主组合对应的**历史最终训练阶段**。输入尺寸省略批次，图像按高×宽表示，帧数写在前面。来源指提供该任务样本的视频数。记录可能是单图、一个音符的局部序列或一个轨迹窗口，同一颗可以供多个网络使用，各行不能相加当作独立样本量。

| 网络 | 主要输入 | 主要学习目标 | 来源 | 记录 | 轮数 |
| --- | --- | --- | ---: | ---: | ---: |
| `judge` | RGB 320×320 | YOLO11n 定位文字框并区分五个等级 | 13 | 3,759 | 16 |
| `sequence` | 13 帧 56×72，加相邻音符几何 | 整段等级、逐帧字类和本次触发归属 | 13 | 11,307 | 26 |
| `strip` | 48×108 | 识别星星终点判定条，允许不确定 | 13 | 2,179 | 28 |
| `feedback` | 13 帧 96×64，加相对位置 | 击打反馈、颜色、方向和活跃状态 | 11 | 9,039 | 24 |
| `timing` | 64×64 | 无方向、FAST、LATE | 13 | 1,688 | 32 |
| `glyph` | 56×112 | 五类字形与背景复核 | 13 | 4,476 | 24 |
| `impact` | 13 帧 104×80，加几何 | 本次击打起点、阶段、等级和方向 | 13 | 11,270 | 21 |
| `arrival` | 39 个 48×108 局部图 | 星星终点到达事件、阶段及条形字样 | 13 | 1,100 | 22 |
| `motion` | 13 帧 104×80，加几何 | 动态反馈、普通与绝赞 PERFECT、方向 | 13 | 11,277 | 22 |
| `bloom` | 13 帧，每帧两张 64×80 | 触摸特效、阶段和静态证据 | 10 | 529 | 24 |
| `contact` | 13 帧 104×80 | 连打事件、字形、颜色、方向及阶段 | 13 | 11,367 | 24 |
| `rim` | 13 帧 16×80 | 外圈灯光颜色及亮起阶段 | 11 | 9,438 | 23 |
| `strike` | 13 帧 104×80，加相对几何 | 联合判断等级、起点、事件、阶段、文字与快慢 | 13 | 11,641 | 32 |
| `ribbon` | 39 个 48×108 局部图 | 星星轨迹、事件起点与等级 | 13 | 1,261 | 35 |

**主检测器。** 输入固定为 `[1,3,320,320]`，输出 `[1,9,2100]`。每个候选有 4 个框坐标和 5 个类别分值。类别顺序为 CRITICAL_PERFECT、PERFECT、GREAT、GOOD、MISS。无字背景使用空标注，不增加第六个检测类。优化时同时约束定位、类别与边框分布，使目标位置和分类一起改进。

最后一阶段的 3,759 张检测样本中，五类按顺序各有 1,597、1,352、252、48、42 张，另有 468 张背景。仅按原比例抽样，训练主要看到前两类。该阶段将五类和背景按 `1, 1, 2, 5, 7, 1` 倍采样，每轮 4,455 次，16 轮共 71,280 次呈现。**同一张图反复出现不会增加独立样本数。** 训练时通过亮度、色偏、旋转、平移、局部反光、模糊和噪声增强，减少对某种机位和亮度的依赖。稀少的 MISS 仍需更多不同来源。

这套检测器基于之前的权重分阶段继续训练，最近三段分别为 48、22、16 轮。最后一段使用 AdamW、批量 32、配置学习率 0.000135，合并了先前参与训练和验证的记录。它的训练回放只能检查已见素材。源码工具 `studio.py train` 提供从随机初始化训练单检测器的路径，不能仅凭设置 16 轮就重建发布权重。

**多帧网络。** 时序分支通常先用二维卷积提取每帧的局部特征，再用一维时间卷积比较前后变化。部分网络额外输入相对时间、前后同键间隔或区域标记。训练时同时约束整段结果和帧级证据，可以减少“字看对了却分给上一颗”的错误。以 `sequence` 的训练循环为例，损失由三项交叉熵组成。

```text
总损失 = 整段等级损失 + 0.50 × 逐帧字类损失 + 0.42 × 逐帧归属损失
```

这一分支使用 0.015 标签平滑、AdamW、OneCycleLR 和梯度裁剪。每个批次先预测，再用标签求损失，反向传播得到各参数的梯度，最后由优化器更新参数。其他任务的损失权重、忽略标签和增强策略各自独立。有的分支允许放弃判断，推理时脚本还会拒绝时间上不可信的高分输出。历史训练中曾修订 `strike` 的 11,641 个方向目标中的 4,632 个旧目标，方向标签也需要逐项质检。

**DX 简约反馈。** 此外还有一个独立的 `dx-simple.npz`，保存三个 NumPy 小网络。颜色为 `38 → 32 → 4`，快慢为 `108 → 32 → 3`，数字为 `150 → 32 → 10`。它们使用提取出的特征、tanh 隐层和 softmax 分类，训练按类别频数反向加权。颜色与快慢各用 230 步，数字用 520 步。训练脚本为 [train_dx.py](app/Codex/plugins/notescope/train_dx.py)。这组参数与上表独立，未将其他候选 DX 模型的样本量归给它。

逐网络的更多资料见[训练说明](training/README.md)、[数据与评测说明](data/README.md)、[网络输入输出](data/network-io.json)、[训练配置与数量](data/training.csv)、[类别分布](data/label-counts.csv)和[历史评测原表](data/evaluation.csv)。

## 如何看待模型成绩

**历史结果支持“报出的掉分多数能复核”，还不能证明新手元逐颗准确率达到 98%。** 下表是已有实验的汇总，供了解模型强项与盲点。公开版打包自检只验证文件、转换和运行，未用私人手元重新测精度。

| 评测组 | 视频 | 总音符 | 待核 | 已报掉分同档命中 / 报出 | 已知掉分同档命中 / 总数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 训练素材回放 | 13 | 13,550 | 331 (2.44%) | 760 / 760 (100%) | 760 / 773 (98.32%) |
| 按来源分组留出 | 13 | 13,550 | 741 (5.47%) | 643 / 643 (100%) | 643 / 773 (83.18%) |
| 扩展验证 | 25 | 26,446 | 900 (3.40%) | 1,503 / 1,507 (99.73%) | 部分没有可核实总数 |
| 上一行中有可靠总数的子集 | 20 | 20,391 | 717 (3.52%) | 1,140 / 1,142 (99.82%) | 1,140 / 1,327 (85.91%) |
| 内圈显示调整后复查 | 2 | 1,479 | 197 (13.32%) | 61 / 62 (98.39%) | 缺少可靠总数 |

- **掉分精确率**回答报出的掉分有多少能核实到相同等级。25 条中有 4 处无法证实，保守按未命中计算。
- **掉分召回率**回答已知掉分里找回了多少。20 条有完整对照的记录中，仍有 187 处未核实命中。漏报、等级不一致和证据不足都值得回查。
- **待核率**是待核音符占全部音符的比例。25 条合计低于 5%，其中仍有 3 条单片超过 5%。降低阈值可以让待核变少，也可能增加误判。不能把覆盖率当成准确率。
- **逐颗准确率**需要独立、完整的逐颗真值，必须先约定如何处理 `NORMAL`、待核和错档。结算表通常不能告诉我们具体是哪一颗掉分。以上各行有重叠，不可相加，也不能把不同子集的精确率和召回率合并成一个分数。

分组留出使用按来源隔离的实验模型。训练回放是已见素材，扩展集参与过误差分析，内圈复查发生在定位修正之后。要评估新机位，建议再留出未用于挑阈值、改规则或调取景的整局，并分低帧率、强反光、重遮挡、星星重叠、同键连打等场景报告。

## 用自己的视频训练

### A　先准备有权使用的标注

**普通复盘不会自动生成训练数据。** 公开版分析入口不做训练采集。以下内容面向想研究模型的开发者，有现成模型的玩家不用准备训练库，也不必提交手元。

- 可用公开的合成标注示例检查格式。自备数据须取得相应授权，并在受保护的工作目录中核实判定字、对应音符、帧和边框。不要把待核、自动候选、靠总分推算的等级当作真值。
- 保留旧审核库时，先做备份。按原片分组划分训练集和验证集，避免相邻帧同时出现在两边。`NOTESCOPE_LIBRARY` 可指定独立的本地库。撤销标签不会删除历史图片或已经训练出的模型。
- 已有审核工程可在 `audit.html` 复核，导出 `decisions.json`。用 `studio.py apply` 校验原片并另存修订，不要把工程目录、真实手元或截图放进公开仓库。

### B　从审核库训练一个五类检测器

以下是有真实授权样本后**主动启动训练**的示例。先创建独立环境，确保磁盘空间足够，保留有效样本库和已有权重备份。选择与本机相符的 PyTorch 和 torchvision。以下路径从当前 README 所在的目录开始。DSH 可用对应的 `DSH/plugins/notescope`。

```powershell
Set-Location .\app\Codex\plugins\notescope
$set = Join-Path $HOME 'NoteScopeWork\dataset-01'
python studio.py stats
python studio.py export $set
python -m pip install torch torchvision ultralytics onnx onnxruntime
python studio.py train $set --device auto --epochs 60 --batch 8
```

- 目标目录必须是新目录。导出阶段至少要有两个独立来源才能划分训练和验证。还要事先隔离不进入该导出流程的最终测试视频。查看 `coverage.json` 与 `manifest.jsonl`，检查每类有多少来源，少数类是否只来自一个机位。清单含私人来源信息。
- 也可以从自己的视频目录显式运行 `training_media.py inventory` 增量清点，再用 `propose` 取候选、`sheet` 生成人工检查页、`dataset` 按已审决定导出、`evaluate` 分别评估 val 和 test。操作顺序、分组和标注 JSON 见[本地视频训练指南](app/Codex/TRAINING.md)。
- 查看运行目录下的 `progress.json` 和 `runs/notescope/weights/best.onnx`。检测框评测回答能否找到字和分对类，整曲测试还要考查时间归属、漏判、错档和待核。不能只看训练损失或单帧检测指标。
- 新检测器先放在**独立目录**用 `judge_model` 指定。完整组合中的配套网络与主检测器通过摘要绑定，不能只替换其中一个文件。先在未参与训练的整局比较候选和原版，再决定是否启用。测试、自检和导出不会自动替换桌面权重。

### C　用公开参数重建整套网络

在完整开放包根目录使用另建的训练环境，推荐 Python 3.13。下列操作只加载公开数值参数并进行转换验证。最后一个路径必须尚不存在。

```powershell
python -m pip install -r .\training\requirements.txt
python -B -X utf8 .\training\parameters.py
$out = Join-Path $HOME 'NoteScopeWork\rebuilt-models'
python -B -X utf8 .\training\export_onnx.py $out
python -B -X utf8 .\app\quickcheck.py --models $out
```

[参数加载器](training/parameters.py) 按网络结构核对每个数组的名称、维度、类型和有限值，再对照 PyTorch 与 ONNX 的样例输出。[转换工具](training/export_onnx.py) 在新目录生成模型和对应清单，DX 数值文件直接复制。导出器或环境改变可能导致文件摘要不同，所以本机重建版用 `app/quickcheck.py --models` 检查。`manage_models.py verify` 只认发行原件。

公开参数支持继续训练和重建推理图。完整的私人标签、视频、旧优化器状态、历史训练检查点都未包含，因此无法承诺从随机初始化复现同一组权重。详见[训练说明与限制](training/README.md)。

**如果想从公开检测器继续训练**，先运行 `python training/adapt_detector.py data/synthetic`。它只验收合成标注、检查来源分组并做一次判定。准备自己的已审数据后再按[微调说明](training/README.md)显式启动训练。想检查两端音画导出和临时启用保护，可运行 `python tests/check_open.py`，参考环境与严格像素对照说明见[数据说明](data/README.md)。

## 工程导航

| 从哪里开始读代码 | 负责的部分 |
| --- | --- |
| [Codex 入口](app/Codex/plugins/notescope/codex_server.py)、[技能](app/Codex/plugins/notescope/skills/ns/SKILL.md)、[DSH 命令](app/DSH/dsh/command.mjs)、[DSH 服务](app/DSH/dsh/dsh_server.py) | 连接 Codex 或 DeepSeek，接收指令并调用本机工具 |
| [workflow.py](app/Codex/plugins/notescope/workflow.py)、[session_store.py](app/Codex/plugins/notescope/session_store.py) | 组织任务和复核状态，保存恢复所需的信息 |
| [core.py](app/Codex/plugins/notescope/core.py)、[rhythm_alignment.py](app/Codex/plugins/notescope/rhythm_alignment.py)、[rim_alignment.py](app/Codex/plugins/notescope/rim_alignment.py) | 谱面展开、时间轴、计分、按键与圆屏对齐 |
| [chart_source.py](app/Codex/plugins/notescope/chart_source.py) | 先查国服，缺谱再查日服，检索公开 Simai、核对分项物量并缓存 |
| [music_source.py](app/Codex/plugins/notescope/music_source.py)、[audio_mix.py](app/Codex/plugins/notescope/audio_mix.py) | 音源检索与核验、音频匹配、速率校正和混音 |
| [neural.py](app/Codex/plugins/notescope/neural.py)、[sequence_review.py](app/Codex/plugins/notescope/sequence_review.py)、[dx_net.py](app/Codex/plugins/notescope/dx_net.py) | 独立推理、连续帧归属和 DX 特征分类 |
| [score_review.py](app/Codex/plugins/notescope/score_review.py)、[gauge_fusion.py](app/Codex/plugins/notescope/gauge_fusion.py)、[focused.py](app/Codex/plugins/notescope/focused.py) | 区间核分、计数与达成率、局部复核 |
| [practice_db.py](app/Codex/plugins/notescope/practice_db.py)、[studio.py](app/Codex/plugins/notescope/studio.py)、[training_media.py](app/Codex/plugins/notescope/training_media.py) | 采集库、撤销与修订、来源分组、检测器训练和评估 |
| [render.py](app/Codex/plugins/notescope/render.py)、[recap.py](app/Codex/plugins/notescope/recap.py)、[usage_stages.py](app/Codex/plugins/notescope/usage_stages.py) | 视频合成、复盘摘要、按步骤统计耗时和用量 |

表中算法链接以 Codex 源码为例。DSH 在 [DSH/plugins/notescope](app/DSH/plugins/notescope) 有独立副本。修改通用算法后需要分别验证两端。更完整的命令和参数见 [Codex 指南](app/Codex/README.md) 与 [DSH 指南](app/DSH/README.md)。

### 本机构建和回归

macOS 和 Linux 的源码与入口位于 [ports](ports/)。从主分支根目录运行 `python3 ports/pack.py 新目录` 可以构建两份完整包，打包只读取 `MANIFEST.sha256` 校验通过的文件。`python3 ports/check_unix.py` 在 macOS 或 Linux 的临时用户目录中测试当前平台的解压、真实命令行注册、中文渲染、模型推理、视频导出和卸载。需要两端命令行，测试期间会联网安装 Python 运行依赖，不登录 AI 账户。

Windows 上可在完整开放包的 `app/` 目录运行以下命令。测试使用临时目录隔离任务、训练库、模型路径与两个客户端的配置。`pack_release.py` 从清单构建**纯源码**发行件，不收集模型、私人数据或本机工程。

```powershell
python -B -X utf8 runall.py --client both --no-logs
python -B -X utf8 test_release.py
python -B -X utf8 pack_release.py
```

### 任务、路径和用量

| 设置 | 用途 |
| --- | --- |
| `NOTESCOPE_TASK_HOME` | 自定义任务与相关工作目录 |
| `NOTESCOPE_LIBRARY` | 采集库文件路径 |
| `NOTESCOPE_JUDGE_MODEL` | 主检测器路径。有配套清单时同目录放齐全部子网络 |
| `NOTESCOPE_DX_MODEL` | DX 简约反馈参数路径 |
| `NOTESCOPE_CHARTS` | 本机谱面候选和下载缓存的父目录。未设置时使用 `~/.notescope/charts`，测试环境设置 `NOTESCOPE_TASK_HOME` 时使用该目录下的 `charts` |
| `NOTESCOPE_STATIC` | 自行准备并有权使用的可选主题资源 ZIP。缺少时使用内置样式 |
| `CODEX_HOME`、`DSH_HOME` | Codex 和 DeepSeek 各自保存配置的目录。独立测试环境应分别隔离 |

每次启动记下任务 UUID。中断后先查 `notescope_task` 的 `list`、`status`，按需 `stop` 或 `resume`。DSH 可发 `/ns resume 任务UUID`。恢复前保持视频、谱面、参考音轨和修订文件不变。已提交导出时查询现有任务，避免重复编码。完成后如需改判，保留初版再另存。

`usage-stages.csv` 按环节记录工具耗时、后台编码和客户端提供的 token 用量。输入已包含缓存，输出已包含推理，总量按输入加输出。缺失值留空。Codex 的累计读数差可能包括同期其他交互，DSH 的一条消息可能跨多项工具。预估每分钟输入时，用可归属本次任务的输入量除以视频处理时长的分钟数。评估吞吐量时，分母改为对应的处理耗时秒数。切勿把视频时长当作运行耗时。

`usage.json` 还会列出输入、输出、合计的平均 token/s。分母是本轮计量经过的秒数，包含等待和本地处理，不能当作模型生成速度。后台渲染用时与轮询可能重叠，不能简单相加。导出帧率 `render_fps` 和倍速 `render_realtime_factor` 单独计算，倍速为成片秒数除以导出耗时。

Codex 优先使用这次工具请求携带的对话编号，只认当前轮次的计量记录。DSH 可用 `/ns usage` 查看结束后的读数。没有提供对话编号、缺少本轮计量记录或客户端未上报时，用量和吞吐量留空，`meter_note` 说明原因。本机处理仍能看耗时。不会借用另一段对话的数字，也不会把未知写成 0。

## 常见问题

| 现象 | 优先检查 |
| --- | --- |
| 已找到谱面，为什么没开始判定 | `NS_TEST_ARGUMENTS` 表示模型尚未启动，可以沿用本轮校时和音源更正参数。`NS_TEST_EXPIRED` 表示校时已失效或已用过，先查是否已有任务在跑。若提示 `NS_CHART_MISMATCH`，先确认 DX / 标准、难度和整谱物量是否选对 |
| 新电脑没有原训练库 | 直接使用已校验的公开权重，公开版复盘不读写私人训练样本 |
| `NS_VISION_REQUIRED` | 检查当前对话能不能看到插件发来的图。重启后检查插件版本，并确认你选的 AI 支持看图 |
| `NS_MODEL_UNAVAILABLE` 或 `NS_INFERENCE_FAILED` | 插件实际使用的 Python、ONNX Runtime、主模型和配套清单是否属于同一套。先做 CPU 自检 |
| `NS_TIMING_UNCERTAIN` 或后半首越看越偏 | 先查是否同一版本和镜像，再看开头、中间、结尾的节拍是否都对上，再检查片段起点、时间单位、帧率和跳剪 |
| 灯光很亮却没有判定 | 检查键位校正、内外圈和新旧反馈。确认手遮挡、过曝和前一颗残留。灯光亮度不能单独定级 |
| 明明有声音却没补音乐 | 看导出结果里有没有 reference_mixed，再核对音乐覆盖的时长，检查参考音乐是否同版 |
| 分析后为什么训练库没增加 | 普通复盘不写训练库。研究模型请看[用自己的视频训练](#用自己的视频训练) |
| 网页打不开视频 | 完整解压，保持网页和它引用的视频位于同一目录。检查改名后的实际引用 |
| 统计和体感不同 | 先查待核、未审、总物量与时间位置，再分别看损失百分比和配置掉分频率 |

## 隐私与许可

完整开放版按 [GNU AGPL v3](LICENSE) 提供，含基于 Ultralytics 的检测模型。应用自身的 [MIT 许可](app/LICENSE) 和字体原有许可保留。详见[开放版声明](OPEN-NOTICE.md)及 [Ultralytics 许可说明](https://www.ultralytics.com/license)。

- 原始手元、音轨、截图、现实成绩、逐局标注、采集数据库、对话记录与日志、密钥、私人路径均不随公开包提供。公开复现问题请优先使用合成输入。撤销一批采集不会删除库中全部历史影像。
- 公开的数值模型不包含供人逐条浏览的样本表。模型参数仍由私人样本学习得到，无法仅凭文件扫描证明完全没有记忆风险。请勿将本机库、工作目录或旧 Git 历史连同发行件一起分享。
- 请 AI 看图时，你选的服务商可能会收到截图。曲名和难度可能成为检索词。自动查谱只缓存核验通过的公开谱面。使用主题、谱面、曲绘、音乐和原始视频时，请确认授权范围。仓库未附官方游戏资源包。
- [版本记录](app/CHANGELOG.md) · [应用隐私说明](app/PRIVACY.md) · [应用第三方声明](app/NOTICE.md)

## 构建发行附件

运行 `python -B tools/pack_all.py OUTPUT` 在新目录生成九个基础附件及校验清单。若还需生成 Cards 和 Windows-Cards 两个附件，在命令末尾加 `--cards-from CARDS_DIR`，指向已解压的 Cards 目录。构建器只读取经校验的文字识别权重和两份上游许可。文件来源和固定摘要见 [Cards 构建代码](app/clients/cards/build_cards.py)。构建过程不会联网下载权重。
