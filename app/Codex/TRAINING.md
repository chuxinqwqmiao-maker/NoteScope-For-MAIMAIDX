# 用本地视频训练五类判定字检测器

训练的对象是 NoteScope 在本机运行的 YOLO 检测器。训练从本地随机初始化开始，输出可供 Codex 和 DSH 读取的 ONNX。以下命令在解压目录的 `plugins/notescope` 中执行，使用独立 Python 环境。训练脚本位于完整开放包的 `training/train_detector.py`；单独插件源码包不包含它。需要 FFmpeg、ffprobe、Pillow 10.1 及以上、NumPy 和 OpenCV。训练和导出另需与本机兼容的 PyTorch、torchvision、ultralytics、onnx 和 onnxruntime。网络仅在另行安装依赖时可能需要。

## 1. 清点增量素材

```powershell
$work = Join-Path $HOME 'NoteScopeWork/review'
$videos = Join-Path $HOME 'Videos/practice'
python training_media.py inventory $videos $work
```

每次新增视频后重复清点。输出目录放在素材目录外。工具按文件内容识别改名或副本，记录新增、缺失、过新、空文件及探测失败项。清点不会监控目录、改动原件或触发训练。完整哈希只识别相同文件，同一场次的转码或剪辑应指定相同的 group。移出的原片需要从新一轮训练清单中移除。已导出的历史数据集和模型保持原样。

## 2. 确定取景并查看候选

查看原片确认场景、圆屏及稳定的游戏区间。编辑工作目录的 `plans.json`。键使用 `inventory.json` 中的 source。下列数字只演示格式。region 为相对原片宽高的左上角 x、y 和宽、高，start 和 end 为视频秒。机位变化时分多段。可用 centers 指定八组相对圆屏的 x、y、转正角度，扁平数组共 24 项。

```json
{
  "原片的source": {
    "segments": [{"start":15,"end":100,"region":[0.1,0.2,0.8,0.45]}],
    "rate":6,
    "limit":70,
    "nearby":{"segments":[{"start":42.2,"end":42.7,"lane":2,"region":[0.1,0.2,0.8,0.45]}]}
  }
}
```

```powershell
python training_media.py propose $work "$work\plans.json"
python training_media.py propose $work "$work\plans.json" --batch specific
python training_media.py propose $work "$work\plans.json" --batch detail
python training_media.py propose $work "$work\plans.json" --batch nearby
python training_media.py sheet "$work\samples\原片的sha256" "$work\review01.png" --start 1 --count 36
```

默认批次 samples 收集通用候选和无字背景。可选批次 specific 缩小色域，detail 寻找短字，nearby 仅对明确指定的键位和短区间补查邻帧。各批次生成原始 180×140 PNG 及 `candidates.json`。预览页上的建议框与颜色只辅助定位，不能直接作为标签。候选已存在时复用，取景或采样参数变化时列入 changed，调整后请另建工作目录，避免沿用失效标注。

## 3. 审核后按原片划分

在工作目录新建 `decisions.json`，每个原片一条记录。sha256 是原片完整哈希，digest 是本批次对应 id 的裁片哈希。仅在看清并逐一确认后将 verified 置为 true。框是原图像素坐标 [左, 上, 右, 下]。只读完整等级字，跳过重叠、截断、残留、遮挡、滑尾长条和不确定帧。合法类别为 CRITICAL_PERFECT、PERFECT、GREAT、GOOD、MISS。确认没有独立等级字的画面可标 BACKGROUND 且不带框。不要根据方向、灯光或分数猜等级。

```json
{
  "sources": [
    {
      "sha256":"已核验原片的sha256",
      "split":"train",
      "group":"同一场次标识",
      "batches":[{"name":"samples","labels":[
        {"id":1,"digest":"已核验裁片的digest","grade":"GREAT","box":[57,51,123,78],"verified":true},
        {"id":2,"digest":"另一裁片的digest","grade":"BACKGROUND","verified":true}
      ]}]
    }
  ]
}
```

另加入独立原片分别作为 val 和 test。示例只有一条，直接训练会被拒绝。可选的 library 列表引用同一原片已复核的本机库记录，每项包含 id、digest 和 verified。导出仅以只读方式检查仍有效的条目。同键不足 0.35 秒的邻帧只保留一张。分组不能跨集合。没有可靠的独立来源时先补充素材。

## 4. 训练和评估

```powershell
$set = "$work\dataset-01"
python training_media.py dataset $work "$work\decisions.json" $set
python ..\..\..\..\training\train_detector.py $set --device auto --epochs 100 --batch 8
$model = "$set\runs\notescope\weights\best.onnx"
python training_media.py evaluate $set $model "$work\val-01.json" --split val
python training_media.py evaluate $set $model "$work\test-01.json" --split test
```

每轮使用新的数据集目录并保留先前记录。先核对 coverage.json 中的来源和类别覆盖情况，来源明细见 manifest.jsonl。独立测试图单独存放在 holdout。训练进度见 runs 下本次运行的 progress.json，重复训练使用新运行目录。按验证集选择候选，定稿后再评估留出集。评估按单张原始裁片计算，默认保留置信度至少 0.80 的无歧义预测，类别一致且交并比至少 0.50 记命中，额外预测记误报。样本量少时请同时查看各类绝对计数。单帧检测结果无法代表整曲核分准确率。

此流程不生成复盘视频、不核分、不向训练库写入判定，不会自动覆盖已部署权重。需要谱面对齐、逐颗判定、核分和成片时使用 README 中的分析或采集模式。保管好原片、标注、清单、模型和日志，勿放入发行包。
