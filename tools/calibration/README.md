# ChArUco / 普通棋盘格标定工具

## 60 × 90 cm 普通棋盘格板

这块板使用 9 × 6 个内角点（10 × 7 个方格），单格暂按 70 mm。
请实测横竖连续几个格子的长度后确认；整板尺寸包含白边，不能用来推算单格。
普通棋盘格使用 `findChessboardCornersSB()`，要求完整棋盘清晰可见。
在仓库根目录先检查 PNG/JPEG 照片（HEIC 请先转换）：

```sh
.venv/bin/python tools/calibration/check_chessboard_detection.py board_photo.png \
  --pattern-size 9 6 --output board_corners.png
```

成功时显示 `54/54`，输出带角点编号的图片。输出文件必须是新路径。
两侧都要拍到板子的同一面，并检查编号是否对应相同的物理角点。
如编号相反，先处理对应关系，不要直接采用标定结果。

固定双机，使用正式动作录像的镜头、分辨率、裁切和变焦设置；
板子每次换位置或倾角后停稳，选出同一次静止姿态的左右时间点。
建议采集 15–25 组清晰且不同的姿态，覆盖活动区域的位置和深度；程序最低需要六组。
将配对时间写入 JSON，例如 `[[2.0, 3.2], [5.0, 6.2], ...]`（省略号不能写入实际 JSON）。

```sh
.venv/bin/python tools/calibration/calibrate_stereo.py \
  left.mov right.mov pairs.json stereo_chessboard.json \
  --board chessboard --pattern-size 9 6 --square-size 0.07
```

`--square-size` 单位为米，实测不是 70 mm 时修改该值。
此命令先分别估计左右内参，再固定内参估计双机外参，输出与
`triangulate_pose_3d.py` 兼容的 JSON，并记录标定板规格及重投影误差。
正式用于三维重建前，还需用未参与标定的板子姿态和已知长度验证结果；
角点全部识别不代表三维精度已通过验证。标定后保持双机位置不变。

不传 `--board` 时仍使用下面原有的 ChArUco 板配置，棋盘格尺寸参数仅对
`--board chessboard` 生效。

## 原有 ChArUco 板

使用带有 `cv2.aruco.CharucoDetector` 的 OpenCV，例如 `opencv-python>=4.8`。
在仓库根目录运行：

```sh
python tools/calibration/generate_charuco_board.py
python tools/calibration/check_charuco_detection.py charuco_board.png
```

第一条命令生成 `charuco_board.png`。第二条输出角点数量并保存
`detected_board.png`。生成图完整识别时应显示 `24/24`。两条命令都可以用
`--output` 指定输出位置。

打印时将棋盘区域设为 150 × 210 mm，周围留白。打印后用尺确认每格边长是
30 mm。将检测命令的输入替换成手机拍下的实体板照片，就能检查实际拍摄条件
下的角点识别情况：

```sh
python tools/calibration/check_charuco_detection.py phone_photo.jpg --output phone_detected.png
```

## 从标定视频抽帧

播放原视频，记下板子停稳且清晰的时间。比如板子在第 8.5 秒停稳，在仓库根目录运行：

```sh
python tools/calibration/extract_video_frame.py phone_a.mov 8.5 phone_a_board.png
python tools/calibration/check_charuco_detection.py phone_a_board.png --output phone_a_detected.png
```

把 `phone_a.mov` 换成你的视频路径。脚本从指定时间附近取一帧并以原帧尺寸
保存为 PNG。双手机可以各用自己的时间点，选出板子处于同一停稳姿态的两帧。

## 用音轨自动对齐两段视频

两段原片都有录到击球声或拍手声时，在仓库根目录运行下面的命令。需要
`ffmpeg` 和装有 NumPy、SciPy 的 Python。

```sh
mkdir -p analysis_outputs/synced_videos
python tools/calibration/sync_video_audio.py \
  video_samples/IMG_1751.MOV video_samples/IMG_2092.MOV \
  analysis_outputs/synced_videos/IMG_1751_IMG_2092_synced.mp4
```

同一组的并排视频集中放在 `analysis_outputs/synced_videos/`。换一组原片时，
用两段原片的编号给输出命名。已有同名文件时，请指定新的输出文件名。

打开生成的 MP4 即可并排查看两段视频共同覆盖的时间。预览的声音来自左侧视频，
终端会显示两条原片时间轴之间的偏移。两段起录时间相差超过 30 秒时，
可在命令末尾加 `--max-offset 60` 扩大搜索范围。
要确认击球在哪一帧，可以在两边用同一次清楚的击球或拍手核对对齐结果。

## 从双视角关节点重建三维坐标

先用同一块 ChArUco 板标定两台相机。保持各自的打球录像设置和机位，
在左右视频里各找一帧板子同一次停稳的画面。把配对时间写入一个
`pairs.json`，每对的顺序是 `[左侧原片秒数, 右侧原片秒数]`。
脚本至少需要六组具有不同位置或倾角的可用姿态。每组至少有六个分布在
不同行列的共同角点。建议多录几组，覆盖画面不同位置和深度。

```sh
.venv/bin/python tools/calibration/calibrate_stereo.py \
  video_samples/IMG_1749.MOV video_samples/IMG_2090.MOV pairs.json stereo.json
```

如果板子在画面里很小，可加 `--left-roi X Y W H --right-roi X Y W H`，
框出每侧视频中板子出现的区域。参数依次是左上角像素坐标、宽度和高度。
脚本会局部放大检测，并把角点换回原片像素坐标。请检查终端输出的共同角点计数
和重投影误差。标定结果可先用另一组板子画面验证。

有了适用于打球原片的 `stereo.json`，就可以用两份逐帧二维姿态 CSV 求三维点。
左右顺序要和标定一致，二维坐标要对应同样的分辨率和画面裁切。
下面以 iPad `1751` 和 iPhone `2092` 的时间差为例：

```sh
run=analysis_outputs/dual_view_1751_2092.ssFgje
.venv/bin/python tools/calibration/triangulate_pose_3d.py \
  "$run/IMG_1751_2d.csv" "$run/IMG_2092_2d.csv" stereo.json "$run/pose_3d.csv" \
  --offset 4.922
```

`--offset` 是左侧原片时间减去右侧原片时间，单位为秒。
脚本按原始时间戳配对，默认允许 12 毫秒的配对差。表里的两侧时间戳和
`time_residual_ms` 可用于复查配对。每行对应一帧里的一个关节点，
`x_m`、`y_m`、`z_m` 是以左相机为原点的米制坐标，正方向分别是画面右方、
下方和相机前方。默认置信度门槛为 0.5，任一侧重投影偏差超过 8 像素、
时间配对失败或二维点缺失时，三维坐标留空，原因记在 `status`。
这三个阈值是试跑设置，可按素材调整。真实运动数据还需核对同步和关节点位置。

现有 `1749／2090` 的抽检未找到足够的共同角点，所以命令示例需要先补齐或
验证可用的标定数据，再生成 `1751／2092` 的三维 CSV。
