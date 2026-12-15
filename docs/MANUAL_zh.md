# 从视频到结果：命令行使用手册

[流程图（PDF）](pipeline.pdf) · 一页看完整个流程，每一步的命令和产出。
[交互式项目地图](project-map.html) · 用浏览器打开，可按中文问题、文件名或关键函数查找代码。

适用于本仓库 2026-12-08 的版本和现在的拍摄设置：iPad（左）+ iPhone（右），240 fps 慢动作原件，
A3 自印棋盘格（内角点 7 × 4，格边 48 mm）。第 2–7 节的命令都在 12/8 的素材上实际跑过，
例子里的数字就是那次的结果；只有挥拍比较（DTW + SOM）沿用 12/01 在 11/26 素材上的测试。
12/01 的旧版（60 fps、9 × 6 大板）备份在 `analysis_outputs/backup_20261201/MANUAL_zh_20261201.md`。
每一步写四件事：做什么、命令、产出什么、怎么判断结果对不对。

## 0. 每次开终端先做

```bash
cd ~/Documents/programming/python_repositories/table-tennis-swing-analysis
source .venv/bin/activate        # 之后的 python 都是项目自己的环境
export PATH=/opt/homebrew/bin:$PATH   # 让脚本找得到 ffmpeg、ffprobe
```

任何脚本都可以加 `-h` 看参数说明，例如 `python tools/calibration/triangulate_pose_3d.py -h`。

## 1. 文件地图

| 阶段 | 脚本 | 作用 |
|---|---|---|
| 拍摄 | `tools/qa/make_chessboard_pdf.py` | 生成 A3 棋盘格 PDF（默认就是 7 × 4 内角点、48 mm） |
| 拍摄 | `tools/qa/FIELD_CHECKLIST.md` | 拍摄当天照着做的清单 |
| 检查 | `tools/qa/check_shot.py` | `shot` 元数据/同步/亮度/标定板，`moved` 机位有没有动，`cover` 板子有没有到过球员站的位置，`calib` 检查标定参数 |
| 同步 | `tools/calibration/sync_video_audio.py` | 按给定的时间差输出并排预览视频 |
| 标定 | `tools/calibration/select_chessboard_pairs.py` | 从预览视频里挑静止、互不相同的标定板姿态 |
| 标定 | `tools/calibration/calibrate_stereo.py` | 双目标定，输出 `stereo.json` |
| 标定 | `tools/calibration/correct_camera_motion.py` | 机位在标定后转了一点：按背景修正 `stereo.json`（第 4 节） |
| 2D | `mediapipe_main.py`（调用 `person_processor.py`、`pose_estimator.py`、`target_selector.py`、`motion.py`） | YOLOv8n 找人 + MediaPipe Pose 出 2D 关键点 |
| 2D | `postprocess_keypoints.py` | 短缺口插值 + Savitzky–Golay 平滑 |
| 2D | `normalize_keypoints.py` | 换成以身体为原点、以躯干长为单位的坐标 |
| 3D | `tools/calibration/convert_keypoints_for_3d.py` | 把 2D 结果换成三角化的输入格式 |
| 3D | `tools/calibration/triangulate_pose_3d.py` | 两视角三角化，输出每个关键点的 3D 坐标 |
| 分析 | `tools/analysis/swing_phases.py` | 按手腕速度切出每一拍的 T1–T4，算阶段时长，出图 |
| 击球 | `tools/analysis/hit_events.py` | 用 `contact_tracking.py` 找转折并检查球拍距离，用 `hit_audio.py` 核对声音，生成复核页 |
| 分析 | `tools/analysis/annotate_elbow.py` | 人工标注肩、肘、腕，和模型的肘角对比 |
| 分析 | `tools/compare_motion.py` | 切出每次挥拍，DTW 两两比较，SOM 可视化 |
| 辅助 | `compare_video_cycles.py` | 两段视频截取后并排播放，用来目视对比 |
| 辅助 | `tools/calibration/summarize_pose_2d.py` | 统计各关键点的检出率和缺口 |

**不要用于发表**：`motion_analysis_pca_som.py` 里的“熟练者/初学者”数据是 `np.random.normal`
生成的假数据，只是当初的演示。真实数据的比较用 `tools/compare_motion.py`。

流程总览（详细版见 [流程图](pipeline.pdf)）：

```
拍摄 → 数据线导入 → check_shot shot / moved / cover
    → 同步预览 → 挑标定帧 → 标定 → check_shot calib → （机位转了）correct_camera_motion
打球视频 → mediapipe_main（每台相机）→ convert → triangulate → 3D 坐标
                    ↓
          swing_phases、annotate_elbow、compare_motion（2D 分析）
```

下文用这几个变量，换素材时只改这里：

```bash
L=video_samples/2026_12_8_13/2026-12-8-13_ipad      # 左 = iPad，在球员身后
R=video_samples/2026_12_8_13/2026-12-8-13_iphone    # 右 = iPhone，在侧面
O=analysis_outputs/my_run_20261208                   # 这次的输出目录（新建，不覆盖旧结果）
mkdir -p $O
```

12/8 的片子：标定 `IMG_1796`（iPad）↔ `IMG_2254`（iPhone），打球 1797↔2255、1798↔2256、1799↔2257、
1800↔2258。下面的例子用标定对和 1799/2257。

## 2. 导入和检查素材

**导入**：用数据线，不用隔空投送。iPhone / iPad 上 设置 → 照片 → 传输到 Mac 或 PC → 选「保留原片」，
在 Mac 上用「图像捕捉」导入。每段慢动作会导出四个文件，只有 `IMG_xxxx.MOV` 是 240 fps 原件；
`IMG_Exxxx.mov`（30 fps 渲染版）和两个 `.AAE` 不需要。把 iPad 和 iPhone 的原件分别放进
`video_samples/日期/` 下的两个文件夹。

**求时间差 Δ**：两台相机不是同时按下录制，要知道“左视频时间 − 右视频时间”是多少秒。
**每一对视频都要跑一次**，标定对和打球对的 Δ 不一样。

```bash
python tools/qa/check_shot.py shot $L/IMG_1796.MOV $R/IMG_2254.MOV --fps 240 --pattern-size 7 4
python tools/qa/check_shot.py shot $L/IMG_1799.MOV $R/IMG_2257.MOV --fps 240 --board none
```

`shot` 默认从两路视频开始重叠后的第 0.5 秒起，每 0.5 秒检查一次标定板，直到重叠时段结束。
现场快速复查可加 `--limit 90 --every 1`，只采样到左视频第 90 秒。打球视频用 `--board none` 跳过标定板检查。

棋盘格检测默认使用一半逻辑核心（最少 1 个、最多 6 个进程），用 `--workers 1` 可切回串行。
每帧检测前固定 OpenCV 随机种子，再按时间顺序筛选静止姿态，避免进程分配影响结果。
第 4 项会显示抽样数、左视频的首末抽样时刻、进程数和标定板扫描耗时。

**产出**：第 1 项是元数据（分辨率、帧率），第 2 项 `Audio sync` 给出两种方法的偏移，
第 4 项是标定板检出情况。12/8 标定对的 Δ 是 `−7.970 s`，1799/2257 是 `+2.605 s`。

**怎么判断**：
- 第 1 项两台都应是 1920x1080、约 240 fps。显示 30 fps 说明导入的是渲染版，不是原件。
- 两种同步方法相差 ≤ 2 帧是 PASS（1799/2257：+2.603 与 +2.605）。
- 只有起音法（onset）有结果时是 WARN，看 `peak ... x the next-best peak`：倍数 ≥ 3 就可以用
  （12/8 标定对是 7.3 倍）。波形法在球馆里常常失败，这是正常的，起音法才是主力。

**机位动了没有**（每台相机一次，第一个是标定片）：

```bash
python tools/qa/check_shot.py moved $L/IMG_1796.MOV $L/IMG_1797.MOV $L/IMG_1798.MOV $L/IMG_1799.MOV $L/IMG_1800.MOV
python tools/qa/check_shot.py moved $R/IMG_2254.MOV $R/IMG_2255.MOV $R/IMG_2256.MOV $R/IMG_2257.MOV $R/IMG_2258.MOV
```

背景位移在 2 px 以内是 PASS，可以共用一份标定。12/8 的 iPad 是 WARN（1.6–2.3 px，`scale` 约 1.000，
只是转了一点），iPhone 每段打球片都是 FAIL（5–7 px，`scale` 0.976–0.993）：iPhone 没锁对焦，焦距变了。
这两种情况都可以用第 4 节修正。

**板子有没有到过球员站的位置**（每台相机一次）：

```bash
python tools/qa/check_shot.py cover $L/IMG_1796.MOV $L/IMG_1799.MOV --pattern-size 7 4 --save $O/cover_ipad.png
```

肩、髋、膝等落在板子扫过区域内的比例 ≥ 80 % 是 PASS。FAIL 多时下次按走位图重拍标定。

## 3. 双目标定（用标定对的 Δ）

```bash
python tools/calibration/sync_video_audio.py $L/IMG_1796.MOV $R/IMG_2254.MOV $O/calib_synced.mp4 --offset -7.970
python tools/calibration/select_chessboard_pairs.py $O/calib_synced.mp4 $O/pairs.json --offset -7.970 --pattern-size 7 4
python tools/calibration/calibrate_stereo.py $L/IMG_1796.MOV $R/IMG_2254.MOV $O/pairs.json $O/stereo.json \
    --board chessboard --pattern-size 7 4 --square-size 0.048 --distortion-model k1
python tools/qa/check_shot.py calib $O/stereo.json --baseline 4 6 --videos $L/IMG_1796.MOV $R/IMG_2254.MOV
```

- 打开 `calib_synced.mp4`，看拍手或板子停下的瞬间左右是否同一帧。
- `--square-size` 是格边长度（米）。48 mm 已经用三角化的板子对角线验证过（0.324 m，设计值 0.322 m）。
- `--distortion-model k1`：只解一个径向畸变系数。板子没走到画面边角时必须加。
  11/26 用默认的 `full` 解出 k2 = −9.3、k3 = +40.7（物理上不可能），`check_shot calib` 判 FAIL。
- `--baseline` 是两台相机之间距离的合理范围（米），按现场布置填。12/7 是 4.67 m，12/8 是 5.15 m。
- 输出文件已存在时脚本会拒绝覆盖，换个文件名或换输出目录。

**产出**：`pairs.json`（挑出的帧）、`stereo.json`（两台相机的内参、畸变、相对位置）。

**怎么判断**：看 `check_shot calib` 的表，含义见 `FIELD_CHECKLIST.md` 第 4 节。
12/8 的结果：21 对，基线 5.150 m，除重投影 RMS 0.997 px 为 WARN（目标 ≤ 0.5 px）外全部 PASS，
`VERDICT: calibration is physically plausible`。有 FAIL 就不要往下做三角化。

## 4. 机位在标定后转了：修正外参（每一对打球片一次）

**做什么**：按录制键时相机常会转零点几度，iPhone 没锁对焦时焦距也会变约 1 %。只要相机没有平移，
脚本就能从背景（沿时间取中值，去掉人）求出这个转动和焦距变化，生成这一对打球片专用的标定文件。
`moved` 是 PASS 的话跳过这一节，直接用 `stereo.json`。

```bash
python tools/calibration/correct_camera_motion.py $O/stereo.json $O/stereo_1799_2257.json \
    --calib $L/IMG_1796.MOV $R/IMG_2254.MOV --play $L/IMG_1799.MOV $R/IMG_2257.MOV
```

- `--calib` 是做 `stereo.json` 用的那两段标定片，`--play` 是要三角化的那两段打球片，都是先左后右。
- `--focal auto`（默认）：焦距变化超过 0.5 % 才一起修。12/8 的 iPhone 变了 1.02 %，自动打开；
  12/7 最大 0.39 %，自动关闭。也可以写 `--focal yes` 或 `--focal no`。
- 每对约 20 秒（每段视频取 25 帧做背景）。

**产出**：`stereo_1799_2257.json`，格式和 `stereo.json` 相同，多一项 `orientation_correction`
记录每台相机转了多少度、焦距缩放和残差。第 5 节用它代替 `stereo.json`。

**怎么判断**：最后一行。
- `[PASS] residual … px (target < 1)`：转动能解释背景的变化，可以用。12/8 的 1799/2257 是 0.64 px。
- `[WARN]`（1–2 px）：能用，三角化后看重投影误差。
- `[FAIL]`（≥ 2 px）：不写文件。相机多半平移了（三脚架被碰），只能重新拍标定。

验证（`analysis_outputs/motion_tool_test_20261208/`）：在同一批点上，三角化的重投影误差中位数
12/8 的 1799/2257 从 3.66 降到 3.32 px，12/7 的 1793/2235 从 4.40 降到 3.98 px。

## 5. 2D 关键点（每台相机的每段打球视频各跑一次）

```bash
python mediapipe_main.py $L/IMG_1799.MOV --no-display --output-dir $O/IMG_1799
python mediapipe_main.py $R/IMG_2257.MOV --no-display --output-dir $O/IMG_2257
```

先试跑时加 `--max-frames 2400`（240 fps 下是 10 秒）。整段 240 fps 视频要跑很久（40 秒的片子约一万帧），
可以让两台相机的片子同时在两个终端里跑。不加 `--no-display` 会弹出预览窗口，按 q 退出。

**产出**：`raw_keypoints.csv`（每帧每个关键点的像素坐标、可见度 `_visibility`、是否有效 `_valid`），
`keypoint_detection_summary.csv`（各关键点检出率）。

**怎么判断**：终端最后的 `Overall` 一行和 `Primary weak points`。被列为 weak 的关键点不要当主要指标。
12/8 的 IMG_2257（iPhone）：右踝、右膝偏弱；IMG_1799（iPad，在球员身后）弱的点更多，
多半是身体前侧的关节被自己挡住了。

画面里有别人走过时，跟踪可能换到别人身上。检查 `target_id` 那一列是否一直是同一个值。

## 6. 三角化成 3D（用打球对的 Δ）

```bash
python tools/calibration/convert_keypoints_for_3d.py $O/IMG_1799/raw_keypoints.csv $L/IMG_1799.MOV \
    $O/IMG_1799_2d.csv --calibration $O/stereo_1799_2257.json --side left
python tools/calibration/convert_keypoints_for_3d.py $O/IMG_2257/raw_keypoints.csv $R/IMG_2257.MOV \
    $O/IMG_2257_2d.csv --calibration $O/stereo_1799_2257.json --side right
python tools/calibration/triangulate_pose_3d.py $O/IMG_1799_2d.csv $O/IMG_2257_2d.csv $O/stereo_1799_2257.json \
    $O/IMG_1799_2257_3d.csv --offset 2.605 --time-tolerance-ms 2.5
```

- 第 4 节没做修正的话，三条命令里的 `stereo_1799_2257.json` 换成 `stereo.json`。
- `--side`：左相机就是 iPad，和 `--offset` 的“左 − 右”一致。
- `--offset` 用**打球这一对**的偏移（第 2 节），不是标定那一对的。
- `--time-tolerance-ms 2.5`：每个左帧配时间最近的右帧，差超过 2.5 ms 就不配对。240 fps 时一帧是 4.17 ms。
  默认的 12 ms 是按 60 fps 定的；在 240 fps 下，丢帧的地方会配到错开约 3 帧的画面。
- 转换脚本用视频里每一帧的真实时间戳，所以实际帧率是 239.82 / 240.19 也没关系；
  iPad 偶尔丢帧（12/7 约 7 %）的地方会变成 `no_time_match`。

**产出**：每行一个“帧 × 关键点”，`x_m y_m z_m`（米，打球时左相机的坐标系），两视角的重投影误差
`left_error_px right_error_px`，以及 `status`：

| status | 含义 |
|---|---|
| `ok` | 成功 |
| `missing_2d` | 有一个视角没检出这个点 |
| `no_time_match` | 右视频在 ±2.5 ms 内没有对应帧（开头结尾不重叠的部分，或丢帧） |
| `reprojection_error` | 重投影误差 > 8 px，多半是一个视角认错了点 |

**怎么判断**：
- `ok` 点的重投影误差中位数应在几个像素以内。12/8 的 1799/2257：76200 / 144858 行是 `ok`，
  中位数 2.8 px。
- 某个关键点 `reprojection_error` 特别多：去 2D 视频里看那个视角是不是被遮挡或左右认反了。
- 同一帧里骨段的 3D 长度在整段里应基本不变。12/8 修正后骨段长度的波动是 4–9 %。

目前还没有读 3D 结果的分析脚本，第 7 节的分析都在 2D 上做。

## 7. 2D 分析

### 挥拍分期

```bash
python tools/analysis/swing_phases.py $O/IMG_2257/raw_keypoints.csv --video $R/IMG_2257.MOV \
    --outdir $O/phases --fps 240 --hand right --lang zh
```

12/8 的 IMG_2257 找出 11 拍合格的挥拍。按持拍手腕的速度找出每一拍的 T1–T4（引拍最快、引拍结束、击球附近、随挥结束），输出 `strokes.csv`
和图（PNG、SVG）。几段视频可以一起放进去，`--labels` 给每段起名。`--hand` 按球员的持拍手选。
`--fps` 要和视频一致。

### 击球声与视觉转折

同一段侧拍原片和逐帧关键点表就能运行。以下命令在第 7 节的分期示例之后执行，若没有分期表可去掉 `--strokes`。请使用新的输出目录。

```bash
H=analysis_outputs/hits_2257
python tools/analysis/hit_events.py "$O/IMG_2257/raw_keypoints.csv" \
  --video "$R/IMG_2257.MOV" --strokes "$O/phases/strokes.csv" --clips --outdir "$H"
open "$H/review.html"
```

1. **找转折。** 视觉候选由拍面附近的球路转折决定。T3 表示手腕前向速度峰，只供对照。导出的 `frame_idx` 从 1 开始。
2. **看球是否先近后远。** 在转折前后约 40 ms 内，只用球和拍面同帧可见的二维中心距离。取转折附近约 10 ms 内的最小值，要求它不超过 2.25 个球直径。在转折与最近点两者之前、两者之后各至少有 2 次观测，两侧距离中位数都要比最小值大至少 0.15 个球直径。任一侧缺测会提示复核。
3. **找声峰。** 保留音视频起点差，以 48 kHz 单声道解码，做 1500 Hz 三阶高通滤波。每 1 ms 求一次均方根，在转折前后各 100 ms 中取最强的一格，以格中心计时。峰值至少高于窗口中位数 10 dB 才参与核对。相距至少 15 ms 又相差不足 3 dB 的竞争峰和多个候选共用的峰都不用于校正。
4. **校正时差。** 每个清晰声峰的延迟为 `1000 × (声峰秒数 − 转折秒数)`。本片至少有 4 个独立清晰峰，且至少三分之二的延迟落在中位数附近的容差内，才自动采用该中位数。默认容差为 `min(1000 / fps, 10)` 毫秒。若有独立标定，用 `--audio-offset-ms` 指定声音延迟，正数表示声音晚，负数表示声音早。用 `--audio-tolerance-ms` 调整容差。没有可用音轨或校正不稳时继续保留所有视觉候选。
5. **人工确认。** 网页里的校正后残差为延迟减去本片偏移。即使残差小，也要排查球台和旁人发出的声音。自动偏移与残差使用同一批候选，无法据此推断击球识别精度或漏检率。在 `review.csv` 中核对并修正帧号，确认改为 `confirmed`，排除改为 `rejected`，不确定保留 `candidate`。保留同目录 `timeline.csv`，再按人工结果对齐。

```bash
python tools/analysis/hit_events.py "$O/IMG_2257/raw_keypoints.csv" \
  --video "$R/IMG_2257.MOV" --review "$H/review.csv" --outdir "${H}_confirmed"
```

以上阈值是实验默认值。新的拍摄场次需要单独核对。原速音频嵌在本机复核页中，`--no-audio` 可关闭音频处理。

### 给参与者的结果单

招募传单答应给参与者"用自己的挥拍做的图 1、图 2"。每人一张 A4，只放本人的数据，不和别人比较。
用 iPhone（侧面）视频，每块一段：

```bash
S=S03; F=analysis_outputs/feedback/$S
python mediapipe_main.py $R/IMG_xxxx.MOV --no-display --output-dir $F/block1
python mediapipe_main.py $R/IMG_yyyy.MOV --no-display --output-dir $F/block2
python tools/analysis/swing_phases.py $F/block1/raw_keypoints.csv $F/block2/raw_keypoints.csv \
    --video $R/IMG_xxxx.MOV $R/IMG_yyyy.MOV --labels 1回目 2回目 --fps 240 --hand right --preset paper \
    --face-cover presentation_assets/stickers/naiwa_square_front.png \
    --face-cover-34 presentation_assets/stickers/naiwa_square_34_left.png \
    --face-cover-side presentation_assets/stickers/naiwa_square_side_left.png --outdir $F
python tools/analysis/make_feedback_sheet.py $F --id $S --date 2026-12-10
```

**产出**：`$F/結果シート_S03.pdf`（1 球的 T1–T4 画面和手腕速度、全部球重叠的平均曲线、4 个指标的均值 ± SD）。
打印前先看 `$F/events_*.jpg`，确认 T1–T4 落在对的位置，再看图 1 里脸有没有被贴纸完全挡住。
左手持拍的人改 `--hand left`。姓名不印在 PDF 上，打印后手写。

### 挥拍比较（DTW + SOM）

`compare_motion.py` 把**每个 CSV 当作一名受试者**，用文件名当标签。`mediapipe_main.py` 的输出都叫
`raw_keypoints.csv`，所以先用软链接改个名字：

```bash
mkdir -p $O/subjects
ln -s $PWD/$O/IMG_2257/raw_keypoints.csv $O/subjects/IMG_2257.csv
ln -s $PWD/$O/IMG_2258/raw_keypoints.csv $O/subjects/IMG_2258.csv
python tools/compare_motion.py $O/subjects/IMG_2257.csv $O/subjects/IMG_2258.csv \
    --features 右肘,右膝,体干 --fps 240 --outdir $O/compare
```

- `--features` 可选 `右肘 左肘 右膝 左膝 体干`，默认是 `左肘,左膝,体干`。**按球员的持拍手选**。
- 挥拍是按 `right_wrist` 的速度峰切出来的（脚本里写死）。左手持拍的球员需要先改这一处。
- 要比较的几段视频应来自**同一台相机**：角度是在 2D 画面里算的，换了视角数值就不可比。

**产出**：`dtw_matrix.png`（所有挥拍两两的 DTW 距离），`som_components.png`（SOM 各特征的分布图）。

**怎么判断**：终端打印“同一受试者内”和“受试者之间”的平均 DTW 距离。只有“之间”明显大于“之内”，
才能说是个体差异。11/26 的 IMG_2159 与 IMG_2160 是同一名球员的两段，两者是 12.58° 与 12.28°，
差不多，这是预期结果，正好可以当作“同一人”的基准。

### 可选的 2D 后处理

```bash
python postprocess_keypoints.py --input $O/IMG_2257/raw_keypoints.csv \
    --output $O/IMG_2257/filtered_keypoints.csv --plot $O/IMG_2257/before_after.png
python normalize_keypoints.py --input $O/IMG_2257/filtered_keypoints.csv \
    --output $O/IMG_2257/normalized_keypoints.csv
```

看 `before_after.png`：平滑后的曲线应当贴着原始点走，不应把挥拍的峰削平。削平了就把 `--window` 调小
（必须是奇数）。三角化用原始 CSV，不用平滑后的。

## 8. 同步用什么声音

起音法找的是“声音突然变响”的时刻，所以任何短促、高频的声音都可以，不一定是拍手。
用 11/26 的打球声实测（`analysis_outputs/sync_cue_test_20261201/test_ball_sync.log`）：
从左视频里任取 10 s 只有击球声的片段，去右视频里找，1773/2159 是 15/15 段、1774/2160 是 10/10 段
都落在正确偏移的 1 帧以内。不过有些片段的峰值只比第二高峰大 1.1–1.2 倍，因为对打的节奏接近
周期性，错开一拍也能对上一部分。所以建议每段开头仍留一个清楚的锚点声音。

熊铃可以用：起音陡、频率高。摇一下或不规则地摇几下都行，两台相机听到的是同一串声音。
在球台附近或两台相机中间摇。声音每走 1 m 约 2.9 ms；两台相机相距 5 m 时，
贴着一台相机拍手，偏移会偏差最多约 15 ms，在 240 fps 下约 3.5 帧。所以要在两台相机中间发声。

## 9. 写论文和发表时怎么描述方法

整个流程是确定性的脚本，同样的输入每次得到同样的输出，你可以自己逐条运行和检查。
方法部分按所用的算法写，并引用原始文献：

| 步骤 | 方法 | 常引文献 |
|---|---|---|
| 人物检测 | YOLOv8n（Ultralytics 8.3.158） | Jocher et al., Ultralytics YOLOv8, 2023 |
| 2D 关键点 | MediaPipe Pose 0.10.21 | Bazarevsky et al., BlazePose, CVPR Workshop 2020 |
| 平滑 | Savitzky–Golay 滤波，窗口 13、二阶 | Savitzky & Golay, Anal. Chem., 1964 |
| 相机标定 | 棋盘格平面标定（OpenCV 4.11） | Zhang, IEEE TPAMI, 2000 |
| 机位修正 | 背景 SIFT 特征 + 纯转动（加焦距缩放）的鲁棒最小二乘 | Lowe, IJCV, 2004；Hartley & Zisserman, Multiple View Geometry（纯转动的单应） |
| 3D | 线性三角化（`cv2.triangulatePoints`） | Hartley & Zisserman, Multiple View Geometry |
| 挥拍比较 | DTW（Sakoe–Chiba 带宽 30 %） | Sakoe & Chiba, IEEE TASSP, 1978 |
| 可视化 | 自组织映射 SOM（MiniSom） | Kohonen, Biol. Cybern., 1982 |
| 同步 | 音频起音包络的互相关 | 自己的实现，写明 1.5 kHz 高通、5 ms 步长 |

MediaPipe 和 YOLO 本身是深度学习模型，这属于方法，照常写版本号即可。
写代码或文字时用过生成式 AI 的话，看所投学会的规定，有的要求在致谢里注明。

## 10. 常见问题

| 现象 | 原因与处理 |
|---|---|
| `FileNotFoundError: 'ffmpeg'` | `export PATH=/opt/homebrew/bin:$PATH` |
| `check_shot shot` 显示 30 fps | 导入的是慢动作渲染版：用数据线、「保留原片」重新导入 `IMG_xxxx.MOV` |
| `No clear audio match` | 波形法失败；用 `check_shot.py shot` 的起音法偏移，再用 `--offset` 传入 |
| `FileExistsError` / 拒绝覆盖 | 输出已存在；换文件名或新建输出目录 |
| `check_shot calib` 里 k2 或 k1 FAIL | 加 `--distortion-model k1` 重新标定 |
| 找棋盘格时 `Segmentation fault`（退出码 139） | 这台 Mac 上 OpenCV 4.11 的已知问题，已在 `check_chessboard_detection.py` 里规避；自己写脚本时调用 `find_chessboard_sb()`，别直接调 `cv2.findChessboardCornersSB` |
| `check_shot moved` FAIL | 第 4 节修正；`correct_camera_motion.py` 也 FAIL 就重新拍标定 |
| `findfont: Failed to find font ...` | 只是图里的中文字体替换，不影响数字 |
| ffmpeg 报 `non monotonically increasing dts` | 慢动作原件的时间戳提示，不是视频损坏 |
| 3D 里 `no_time_match` 很多 | `--offset` 的符号或数值不对，或用了标定那一对的偏移 |
| 3D 里 `reprojection_error` 很多 | 标定和打球之间机位动了：用 `check_shot.py moved` 检查，再做第 4 节 |

---
ClawsGO Science Agent，2026-12-01 初版，2026-12-08 更新
