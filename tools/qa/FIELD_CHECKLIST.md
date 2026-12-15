# 拍摄现场检查清单 / Field checklist

目标：在志愿者离开之前，确定这次的素材能不能用。所有检查通过才收工。

Goal: know before the volunteers leave whether the footage is usable. Pack up
only when every check passes.

---

## 0. 拍摄前 / Before shooting

- [ ] 两台设备、标定和打球，全部用**同一个录制模式**。推荐慢动作 1080p 120 fps
      （设置 → 相机 → 录制慢动作视频）。不同模式的视野可能不同（11/26：iPad 1080p 与 4K 差 4.5 %）
      Same recording mode on both cameras for calibration and play; slow motion
      1080p 120 fps is recommended. Modes can differ in field of view.
- [ ] 长按画面锁定对焦和曝光（AE/AF 锁定）/ Lock focus and exposure
- [ ] 三脚架定好后**全程不动**，标定之后也不要调整构图 / Do not touch the tripods after calibration
- [ ] 标定板，任选其一 / Calibration board, either of:

      | 板子 | 内角点 `--pattern-size` | 格边 `--square-size` |
      |---|---|---|
      | 900 × 600 mm 硬板棋盘格（借得到时）| 9 6 | 0.07 |
      | A3 自印棋盘格 `make_chessboard_pdf.py`，8 × 5 格 | 7 4 | 0.048（以实测为准）|

      A3 板：按"实际尺寸 / 100 %"打印，贴在平整的硬板（KT 板、塑料瓦楞板）上，
      用尺子量 100 mm 刻度条和格子，`--square-size` 填实测值。
      **旧的带二维码 ChArUco（5 × 7 格）印成 A3 也不行**：模拟中 4 m 以外一个角点都检不出。
      A3 board: print at actual size, mount it flat on a rigid sheet, measure the
      squares and use the measured size. The old 5 × 7 ChArUco design fails beyond
      about 4 m even at A3.
- [ ] 发球机设定（旋转、速度、频率）记在纸上，每换一次条件就记一次，见第 0b 节
      Write down the ball-machine settings each time they change (section 0b)

## 0b. 发球机 / Ball machine

所有被试都用同一组设置，个人之间的比较才有共同基准。设置一旦定下，整个系列都不改。
Every player gets the same settings, so players can be compared. Once chosen, keep them for the whole series.

- [ ] **球**：40 mm 的 40+ 标准球，机器不附带。一次至少装 15 个，准备约 100 个。
      Balls: 40 mm "40+" balls (not included). At least 15 per load; about 100 covers one block.
- [ ] **位置**：发球机放在对面端线。在台面上用胶带贴出它的位置，并拍下面板照片，下次照着摆。
      不要挡住 iPhone 看球员的视线。对面不站人（YOLO 可能把对面的人当成目标），遥控器在画面外操作。
      Place it at the far end line, tape its outline on the table and photograph the panel.
      It must not block the iPhone's view of the player. Nobody stands on the far side; use the remote out of frame.
- [ ] **第一次用时先试机（不录正式数据）**：面板档位没有物理单位，先测出实际值。
      First session only: measure what the dial settings actually do.
  - 发球间隔：录一段声音，量发射声之间的时间 / interval: record audio and measure the gap between launches
  - 落点：摆动调到 0，发 20 个球，看台面落点散开多大 / landing spread: swing 0, 20 balls
  - 定档位：请固定的那位球员和一位初学者各打十几个球。初学者成功率约一半以上、熟练者明显更轻松的档位就用它。
    Choose the setting where a beginner returns about half or more and an experienced player finds it clearly easier.
- [ ] 记录：旋转、速度、频率、摆动的档位，发球间隔和落点的实测值 / record the dial settings and the measured interval and spread

**每块 / Each block**：20 球录成一个视频（和同意书"20 球 × 2 セット"一致），记在 `make_session_forms.py` 生成的打球記録上。开头拍手，报出被试编号和第几块，例如"S03、第 2 块"。
旁边有人逐球记"○ / ×"（○ = 打进表头写的目标区域，发球机失误记"－"）。失败的挥拍不删；之后看视频，用另一种颜色在 × 旁边补 T（上台但不在目标区）/ N（下网）/ A（出界）。偶尔的空挥画 ×，备注里写明，不进入动作分析。
One block = 20 balls = one clip (as in the consent form), recorded on the sheet from `make_session_forms.py`. Clap and say the player ID and block number. Someone marks each ball
○ / × (○ = into the target area written on the sheet; "－" = machine fault). Keep failed swings; later, from the video, add T / N / A next to each × (note the rare whiff in the remarks) in another colour.

**固定来的那位球员**：每次拍摄的开头、结尾各打一块，用来看同一个人跨天的波动。
The player who comes every session does one block at the start and one at the end, to measure day-to-day variation.

**同步**：发射声每隔一个发球间隔就重复一次，音频互相关可能锁到相隔整数个间隔的错误峰值上。
每段开头的拍手不能省，同步结果要落在拍手附近。反过来，两台相机都录到了每一声发射，可以用来检查整段同步有没有漂移。
Sync: launch sounds repeat at the ball interval, so audio cross-correlation can lock onto a peak a whole
number of intervals off. Keep the clap and check that the offset matches it. The launch sounds,
heard by both cameras, can then show whether sync drifts during the clip.

## 1. 拍摄顺序 / Shooting order

1. **拍手一次**，两台相机都拍到。这是同步的锚点。/ Clap once, seen and heard by both cameras.
2. **双机标定**：板子在两台共同看得见的区域，8–12 个不同朝向，**每个姿态静止 1–2 秒**。
   Shared calibration: 8–12 orientations in the shared view, each held still for 1–2 s.
   - **板子要拿到球员打球时站的位置**：从膝盖到肩膀的高度都走一遍，再加 2–3 个贴近地面的姿态，
     板面朝向两台相机之间。三维误差在板子到过的区域最小，离得越远越大
     （11/26：板子只在场边一处，脚踝误差是髋的 2–3 倍）。
     Hold the board **where the player stands**: knee to shoulder height, plus 2–3
     low poses near the floor, facing between the two cameras. 3D error is
     smallest where the board has been (26 Nov: the board stayed at one spot
     beside the court, and ankle error was 2–3 times the hip error).
   - 用发球机时站位基本固定：试机后在球员双脚中间贴胶带 P，板子按走位图在 P 和周围 4 个点走。
     12/8 体育馆、机位不变时用 `analysis_outputs/walk_guide_20261210/walk_guide.pdf`；场地或机位变了要重新生成。
     With the ball machine the stance is nearly fixed: tape P between the player's feet after the trial
     balls and follow the walk guide around P. Regenerate the guide if the venue or camera positions change.
   - 用 A3 板时姿态要多：**20–30 个**。板子小，每个姿态的信息少，靠数量补
     （模拟：A3 板 40 个姿态 ≈ 大板 12 个；25 个时外参带来的三维误差中位数 0.4 mm，
     远小于关键点本身约 1 cm 的误差）。板子的**位置**比大小重要得多。
     With the A3 board take 20–30 poses. In simulation 40 A3 poses match 12
     large-board poses, and 25 poses give a 0.4 mm median 3D error from the
     extrinsics, far below the ~1 cm keypoint error. Where the board is held
     matters far more than its size.
3. **单机内参**：每台相机各拍一段，板子离镜头 1.5–2 m，移到画面四角和边缘。
   对焦保持锁定，不要为了近处重新对焦（对焦一变，焦距也跟着变）。
   Per-camera intrinsics: board 1.5–2 m from each camera, moved to the corners
   and edges, focus still locked (refocusing changes the focal length).
4. **侧面二维肘角核对（热身后、打球前，每个固定机位请一位自愿者，预留 5 分钟） / Static side-view check.**
   - [ ] 先说明并取得拍摄同意；此项可单独跳过，不影响打球。关闭发球机，让协助者在击球站位标记处，用持拍侧的手臂示范。不要求握拍、不用力伸直；不舒服立即停止。
   - [ ] iPhone 保持打球时的机位、焦段和录制模式。让上臂和前臂尽量平行于画面，肩、肘、腕都可见。依次自然伸直、弯到约直角、再张开到约 120°；每姿势稳定约 2 秒。放松、重新摆位，再做一轮。角度口令只帮助示范。
   - [ ] 当场回放，逐段确认三点清楚、无重叠。记录匿名编号、持拍侧、机位、文件名、姿势、轮次和稳定段时间；遮挡或跳过如实标记。仅在本人愿意时补拍。
   - [ ] 回去后取每段稳定区间的中间帧，先在**不显示模型点**的原图上手工点同侧肩、肘、腕，以肘为顶点，按原图像素算夹角；再和模型在同一帧的二维角作差。按姿势列两轮的差值、缺测数和遮挡情况。没有手工参照时只报告可见性和静态波动。
   - 结果只描述该机位下静态二维读数与人工标注的一致程度。口令不是实测真值，静态差值不能外推到高速挥拍或三维关节角。
5. **打球**：每一块开始前拍手，并对镜头报出条件（或举牌），例如"下旋、第 2 块"。用发球机时按第 0b 节。
   Play: clap and announce the condition at the start of each block. With the ball machine, follow section 0b.

## 2. 导出原件 / Export the originals

慢动作视频必须拿**未修改的原件**，否则时间轴会被放慢，同步和速度都会错。

- Mac：「图像捕捉」直接拷贝，或照片 App →「文件 → 导出 → 导出未修改的原件」
- AirDrop：发送前点「选项」，打开「所有照片数据」

A slow-motion clip must be the unmodified original; an exported "slowed"
version is re-timed and breaks sync and speed. Check the metadata below: the
frame rate should be about 120 fps and the duration should match how long you
actually recorded.

## 3. 现场检查 / On-site check（收器材之前 / before packing up）

用 A3 板时，下面 `shot` 和 `cover` 的标定检查都加上 `--pattern-size 7 4`。
With the A3 board, add `--pattern-size 7 4` to the `shot` and `cover` board checks below.

```bash
cd <项目根目录>
# 标定对默认每 0.5 秒并行检查整个重叠时段 / full overlap, sampled every 0.5 s in parallel
# 快速检查可加 --limit 90 --every 1 / optional quick scan through 90 s of the left video
python tools/qa/check_shot.py shot <左_标定.MOV> <右_标定.MOV> --fps 120

# 打球那一对，持拍手按实际填（约 2 分钟）/ a play pair; set the real playing hand
python tools/qa/check_shot.py shot <左_打球.MOV> <右_打球.MOV> --fps 120 --board none \
    --pose-frames 600 --playing-hand right

# 每台相机：标定之后机位动了没有 / per camera: did it move after calibration?
python tools/qa/check_shot.py moved <左_标定.MOV> <左_打球1.MOV> <左_打球2.MOV>
python tools/qa/check_shot.py moved <右_标定.MOV> <右_打球1.MOV> <右_打球2.MOV>

# 每台相机：板子有没有到过球员站的位置（约 1 分钟，含 5 秒姿势估计）
# per camera: did the board reach where the player stands? (about 1 min)
python tools/qa/check_shot.py cover <左_标定.MOV> <左_打球1.MOV> --save cover_left.png
python tools/qa/check_shot.py cover <右_标定.MOV> <右_打球1.MOV> --save cover_right.png
```

| 检查 | 通过标准 | 不通过怎么办 |
|---|---|---|
| 1. 元数据 | 帧率在 `--fps` 的 ±3 % 内、有音轨、两台分辨率相同 | 检查录制模式；慢动作要导出原件 |
| 2. 同步 | 两种方法相差 ≤ 2 帧（PASS），或起音法峰值清楚（WARN，可用） | 拍手一次，重拍开头 |
| 3. 亮度与闪烁 | 亮度 ≥ 50/255，闪烁 < 2 % | 加灯、锁曝光调亮；240 fps 改 120 fps |
| 4. 棋盘格 | 两视角同时检出、互不相同、静止的姿态 ≥ 8；每个视角角点覆盖 ≥ 5/9 格 | 每个姿态停 1–2 秒；板子移到画面边角 |
| 5. 部位检测 | 持拍手腕两视角同时可见 ≥ 50 %（WARN ≥ 25 %） | 后方相机移到右后方 45° 左右 |
| moved | 背景最大位移 < 2 px | 机位或模式变了：当场补拍标定 |
| cover | 每个部位 ≥ 80 % 落在板子扫过的区域内（WARN ≥ 50 %） | 打开 `--save` 的图：绿色是板子到过的地方，红点是身体。把板子拿到红点处补拍 |

第 5 项要跑模型，只在加了 `--pose-frames` 时执行；这时必须写 `--playing-hand`，
因为持拍手因人而异，要看视频确认。

Item 5 runs the pose model and only happens with `--pose-frames`, which then
requires `--playing-hand`: the playing hand differs between players.

如果第 4 项、moved 或 cover 失败：**不要收工**。板子就在手上，补拍一次只要几分钟；
等回家发现，就要重新约人。

## 4. 回家后的标定 / Offline calibration

```bash
# 同步并生成并排预览 / sync and a side-by-side preview
python tools/calibration/sync_video_audio.py <左.MOV> <右.MOV> out/synced.mp4
# 挑出静止、互不相同的配对帧 / pick still, distinct frame pairs
python tools/calibration/select_chessboard_pairs.py out/synced.mp4 out/pairs.json --offset <偏移>
# 标定 / calibrate
python tools/calibration/calibrate_stereo.py <左.MOV> <右.MOV> out/pairs.json out/stereo.json \
    --board chessboard --pattern-size 9 6 --square-size 0.07
# A3 板：后两步都加 --pattern-size 7 4，标定再加 --square-size <实测格边，米>
# A3 board: add --pattern-size 7 4 to both steps above, and --square-size <measured, m>
# 板子没走到画面边角时加 --distortion-model k1，防止 k2/k3 跑飞（11/26 4K 素材就需要）
# Add --distortion-model k1 when the board did not reach the frame edges (needed for the 26 Nov 4K clips)
# 检查参数 / check the parameters
python tools/qa/check_shot.py calib out/stereo.json --baseline 5 7 --videos <左_打球.MOV> <右_打球.MOV>
```

`--baseline` 按卷尺量的机位间距填。`--offset` 用第 3 节检查给出的偏移（sync_video_audio.py 也接受 `--offset`，跳过它自己的估计）；
如果 sync_video_audio.py 的结果和它相差超过 2 帧，以起音法为准，再用标定的重投影误差确认。

| 参数 | 期望值 | 不合格的含义 |
|---|---|---|
| fx | 约 0.6–1.0 × 画面宽度 | 内参没解对 |
| k1, k2 | \|k\| < 1 | 畸变跑飞，通常是角点没覆盖画面边缘 |
| baseline | 与卷尺量的间距相符 | 外参解错 |
| 重投影 RMS | ≤ 0.5 px | 板子在动，或同步偏了 |
| 共享姿态数 | ≥ 8 | 姿态太少 |

以上任何一项 FAIL，**不要做三角测量**。

## 5. 为什么要在现场查 / Why check on site

标定板（包括它摆的位置）、机位和持拍手腕的可见性，都只能在现场补救。同步和检测参数可以回家再调，
这三项不行。

The board (including where it was held), the camera position and the
visibility of the playing wrist can only be fixed on site; sync and detection
settings can be tuned at home.
