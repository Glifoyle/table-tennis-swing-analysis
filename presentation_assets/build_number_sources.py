"""生成「数字出典表」：把 32 页 PPT 上出现的每个数字对应到文件 / 命令 / 代码行。

用法：
    /opt/anaconda3/bin/python3 presentation_assets/build_number_sources.py

输出：
    output/数字出典表_20261118.xlsx
    output/数字出典表_20261118.md
"""

from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"
XLSX = OUT / "数字出典表_20261118.xlsx"
MD = OUT / "数字出典表_20261118.md"

# ---------------------------------------------------------------- 状态定义

OK = "再现済み"      # 本次重跑得到同一数值
CODE = "コード记载"  # 数值就是代码里的常数，给出文件:行
NOSAVE = "未保存"    # 跑过，但输出文件没留下来；需重跑
BAD = "不一致"       # 重算结果与页面不同
EXT = "外部"         # 文献 / 厂商规格 / 学内日程，不在仓库里

FILL = {
    OK: "E6F4EA",
    CODE: "EAF1FB",
    NOSAVE: "FFF4E0",
    BAD: "FBE4E1",
    EXT: "F0F0F0",
}

# ---------------------------------------------------------------- 主表
# (页, 页面上的写法, 含义, 出处, 状态, 备注 · 复现方法)

ROWS = [
    # ---- 封面 / 现状
    (1, "2026 年 11 月 18 日", "发表日", "任意", EXT, ""),
    (1, "実験：2026-11-15",
     "拍摄日",
     "mdls kMDItemContentCreationDate video_samples/IMG_1751.MOV → 2026-11-15 09:00 UTC",
     OK, "与 IMG_2092.MOV 同时刻（相差 5 秒）"),
    (1, "iPad Pro 11 ＋ iPhone SE",
     "两台机器",
     "机型记录（拍摄者记忆）", EXT,
     "仓库里没有机型元数据，只有 1920×1080 / 3840×2160 的分辨率，与机型相符"),
    (2, "A4 提出は 12 月 24 日", "A4 概要提交日", "学内日程（指导教师通知）", EXT, "不在仓库里"),
    (2, "5 件（W1–W5）", "已完成的工作项", "页面自身", EXT, ""),
    (3, "Bootsma & Van Wieringen (1990) / Wu et al. (2023)",
     "先行研究", "第 31 页文献表", EXT, ""),

    # ---- 基础
    (5, "33 点のランドマーク", "MediaPipe Pose 的关节点总数",
     "BlazePose 规格（Bazarevsky et al. 2020）", EXT, ""),
    (5, "14 点を使用", "本研究实际使用的点数",
     "analysis_outputs/raw_keypoints.csv 的列数：66 = 5 + 14×4 + 5", OK,
     "python -c \"import csv;print(len(next(csv.reader(open('analysis_outputs/raw_keypoints.csv')))))\" → 66"),
    (5, "矩形を 18 % 広げて", "ROI 扩张比例",
     "person_processor.py:7  ROI_EXPAND_RATIO = 0.18", CODE, ""),
    (5, "min_detection_confidence=0.8 / min_tracking_confidence=0.8",
     "MediaPipe 两个阈值", "pose_estimator.py:27-28", CODE, "与第 5 页代码块一致"),
    (5, "model_complexity=2", "MediaPipe 模型档位", "pose_estimator.py:24", CODE, ""),

    # ---- 架构
    (6, "1920×1080 / 60 fps",
     "处理输入",
     "mdls video_samples/IMG_2092.MOV → 1920×1080；1,630 帧 ÷ 27.168 s = 60.0 fps", OK,
     "同样可由 raw_keypoints.csv 的 1,630 行与视频时长验证"),
    (6, "YOLOv8n, conf 0.25",
     "人物检测",
     "mediapipe_main.py:343 model = YOLO(\"yolov8n.pt\")；:415 model.track(...) 未显式给 conf",
     CODE, "0.25 是 Ultralytics 的默认值，代码里没有写死——这一点值得在答辩时说明"),
    (6, "CPU でも 26 ms 台",
     "YOLO 单帧耗时",
     "analysis_outputs/trace_events.csv：yolo_track 平均 25.34 ms（全 1,630 帧），24.73 ms（仅姿势帧）",
     OK, "与「26 ms 台」相差约 1 ms，属报告口径差异（见第 17 页）"),
    (6, "det / track 0.8, visibility 0.5",
     "阈值",
     "pose_estimator.py:27-28；person_processor.py:9 KEYPOINT_VISIBILITY_THRESH = 0.5", CODE, ""),
    (6, "ROI 18 % 拡張", "同第 5 页", "person_processor.py:7", CODE, ""),

    # ---- 流水线
    (7, "1,630 行（raw_keypoints.csv）", "总帧数",
     "wc -l analysis_outputs/raw_keypoints.csv；或 len(list(csv.DictReader(...)))", OK, ""),
    (7, "5 フレーム以下の穴だけ線形補間", "补间上限",
     "postprocess_keypoints.py:40 --max-gap default=5", CODE, ""),
    (7, "Savitzky–Golay（13, 2）",
     "平滑化参数", "postprocess_keypoints.py:41-42 --window default=13, --polyorder default=2", CODE, ""),

    # ---- 滤波
    (8, "5 フレーム以下", "同第 7 页", "postprocess_keypoints.py:40", CODE, ""),
    (8, "窓 13 = 0.22 s", "窗口对应的时长",
     "13 ÷ 60 fps = 0.2167 s", OK, "重算"),
    (8, "窓 13 = 0.22 s（周期 1.6 s の約 1/7）",
     "窗口与周期的关系",
     "0.2167 s ÷ 1.6 s = 1/7.4；周期由 IMG_2092_2d.csv 5.0–9.2 s 窗口重算", OK,
     "原来写的是「0.8 s の約 1/3」，与实测周期不符，已改为 1/7"),
    (8, "右手首の有効率 39.1 %（637 / 1,630）",
     "右手腕有效率",
     "analysis_outputs/keypoint_detection_summary.csv 第 2 行：637 / 1630 = 39.08", OK, ""),
    (8, "14 の欠損区間はすべて 7 フレーム以上／5 フレーム以下の穴は 0",
     "右手腕的缺口分布",
     "由 raw_keypoints.csv 的 right_wrist_valid 逐帧统计：14 个缺口，最短 7 帧，≤5 帧的缺口 0 个", OK,
     "注意：这是右手腕单独的统计，不是全部 14 点"),

    # ---- 归一化
    (9, "8 種の角度", "角度特征数",
     "normalize_keypoints.py:27-35 ANGLE_FIELDS（右肘/左肘/右膝/左膝/肩线/髋线/体干/肩髋差）", CODE, ""),
    (9, "原点 = 推定重心（欠損時は股関節中点）",
     "归一化原点", "normalize_keypoints.py:209-219 choose_origin()", CODE, ""),
    (9, "尺度 = 肩中点–股関節中点",
     "归一化尺度", "normalize_keypoints.py:222-230 choose_scale(torso)", CODE, ""),
    (9, "回転は補正しない", "残留项", "normalize_keypoints.py 全篇无旋转项", CODE, ""),

    # ---- 重心
    (10, "16 部位", "重心模型的分段数",
     "motion.py:25 起 SEGMENT_MODEL 实际是 14 段（体干 1、头颈 1、上肢 6、下肢 6）", BAD,
     "len(motion.SEGMENT_MODEL) → 14。页面上写 16，与实现不符"),
    (10, "質量比 0.479 / 0.077 / 0.0265 / 0.015 / 0.009 / 0.100 / 0.0535 / 0.019",
     "各段质量比",
     "motion.py SEGMENT_MODEL 的 mass_ratio（四肢按左右拆分）", CODE, "八个数逐一核对一致"),
    (10, "coverage ≥ 0.6", "重心有效门槛",
     "motion.py:19 MIN_COM_MASS_COVERAGE = 0.6", CODE, ""),
    (10, "「14 点で質量の 95 %」",
     "对被引用说法的否定",
     "motion.py 的 mass_ratio 合计 = 1.002（≈100%）", BAD,
     "页面写 95 %，代码模型是约 100 %。建议改为「模型合计约 100 %，但代表点位置仍是近似」"),

    # ---- 输出
    (11, "基本列 5 / 関節列 14×4 = 56 / 重心列 5",
     "CSV 列结构", "raw_keypoints.csv 表头：66 列 = 5 + 56 + 5", OK, ""),
    (11, "center_coverage", "重心覆盖率列名",
     "实际列名是 center_mass_coverage", BAD, "列名对照表应写 center_mass_coverage / center_segments_used"),
    (11, "all% / person% / target% / pose%", "四种分母",
     "keypoint_detection_summary.csv 的 overall_pct / within_person_pct / within_target_pct / within_pose_pct", CODE, ""),

    # ---- 检测率
    (12, "1,630 / 1,141 / 1,137 / 1,124", "四个分母",
     "raw_keypoints.csv：总行数 1630；person_detected=1141；target_locked=1137；pose_valid=1124（与 summary CSV 一致）", OK, ""),
    (12, "right_wrist 637 / 39.1 / 55.8 / 56.0 / 56.7", "右手腕",
     "keypoint_detection_summary.csv：637, 39.08, 55.83, 56.02, 56.67", OK, ""),
    (12, "right_elbow 276 / 16.9 / 24.2 / 24.3 / 24.6", "右肘",
     "同上：276, 16.93, 24.19, 24.27, 24.56", OK, ""),
    (12, "left_wrist 762 / 46.8 / 66.8 / 67.0 / 67.8", "左手腕",
     "同上：762, 46.75, 66.78, 67.02, 67.79", OK, ""),
    (12, "left_elbow 883 / 54.2 / 77.4 / 77.7 / 78.6", "左肘",
     "同上：883, 54.17, 77.39, 77.66, 78.56", OK, ""),
    (12, "right_knee 175 / 10.7 / 15.3 / 15.4 / 15.6", "右膝",
     "同上：175, 10.74, 15.34, 15.39, 15.57", OK, ""),
    (12, "left_knee 1,046 / 64.2 / 91.7 / 92.0 / 93.1", "左膝",
     "同上：1046, 64.17, 91.67, 92.00, 93.06", OK, ""),
    (12, "right_ankle 265 / 16.3 / 23.2 / 23.3 / 23.6", "右踝",
     "同上：265, 16.26, 23.23, 23.31, 23.58", OK, ""),
    (12, "center 1,086 / 66.6 / 95.2 / 95.5 / 96.6", "重心",
     "同上：1086, 66.63, 95.18, 95.51, 96.62", OK, ""),

    # ---- 拍摄条件
    (13, "iPad 4K / 60 fps、iPhone 1080p / 60 fps", "两台机器的分辨率与帧率",
     "cv2.VideoCapture：IMG_1751（iPad）= 1920×1080、IMG_2092（iPhone）= 1920×1080，均 59.93／59.99 fps", BAD,
     "iPad 侧不是 4K。全部 iPad 素材（1747–1754）都是 1920×1080；仓库里唯一的 4K 是 IMG_2094（iPhone）。"
     "建议改成「iPad 1080p / iPhone 1080p（標定用の iPhone 素材 2094 のみ 4K）」"),
    (13, "三脚 1.5 m", "相机高度", "拍摄记录", EXT, "仓库里没有测量记录"),
    (13, "視線は約 90°", "两机夹角", "拍摄记录", EXT, "可按上面版图与两个机位估算，但没有实测"),
    (14, "左：iPad／右：iPhone，同試行の同時刻", "双视角对照图",
     "presentation_assets/occlusion_pair.png", EXT, "由同期后的视频抽帧"),

    # ---- 时系列（关键问题页）
    (16, "谷の間隔は 1.58–1.63 s", "IMG_2092 的摆臂周期",
     "IMG_2092_2d.csv 5.0–9.2 s：谷 0.38/1.97/3.60 s → 1.59、1.63 s", OK,
     "原写 0.72–0.98 s（平均 0.78 s），与同页图矛盾。那个量级属于 pingpong_V_S01（0.88–0.98 s），现已移到新第 13 页"),
    (16, "60 fps なら 1 周期は約 96 フレーム", "周期换算成帧数",
     "1.6 s × 60 fps = 96 帧", OK, "原写 45 帧（对应 0.78 s）"),
    (16, "SG 窓 13（0.22 s）＝周期の 1/7", "平滑窗口的正当性",
     "13/60 = 0.217 s；周期 1.6 s → 1/7.4", OK, "窗口远小于周期，结论不变"),
    (16, "※ 撮影がスロー設定なら実時間は半分", "对帧率的保留",
     "IMG_2092.MOV 元数据 59.99 fps（mdls / cv2）", EXT,
     "若素材本来是 120 fps 慢动作，真实周期是 0.8 s。这一句是为了在问答时留退路"),

    # ---- 处理时间
    (17, "74.7 ms / フレーム", "单帧总耗时",
     "trace_events.csv：pose 成功帧 1,141 帧的均值 73.9 ms、中位数 74.2 ms；yolo+pose+其余 = 73.65 ms", OK,
     "与 74.7 ms 相差 1 %以内。但下两项对不上"),
    (17, "YOLO 26.6 ms ＋ MediaPipe 47.9 ms",
     "分项耗时",
     "同一 trace 重算：YOLO 25.34 ms、MediaPipe 48.89 ms（合计 74.2 ms）", BAD,
     "两个分项与页面各差约 1 ms。图 presentation_assets/timing.png 里的数值是 make_figures_60.py:204 手写的常数，不是算出来的"),
    (17, "13.4 fps", "等效处理帧率",
     "1,000 ÷ 74.7 = 13.39；按 73.9 算是 13.53", OK, ""),
    (17, "4.5 倍", "相对 60 fps 的倍数",
     "74.7 × 60 ÷ 1,000 = 4.48；按 73.9 算是 4.44", OK, ""),

    # ---- 2D 小结
    (18, "1,630 フレーム", "总帧数", "raw_keypoints.csv", OK, ""),

    # ---- 3D
    (19, "x₁ ≃ P₁X、x₂ ≃ P₂X", "三角测量原理",
     "Hartley & Zisserman (2004)，第 31 页文献 10", EXT, ""),
    (19, "Z = f b / d は平行化ステレオの式", "常见错误",
     "立体视觉教科书；本设置约 90°，不满足前提", EXT, ""),

    # ---- 同步
    (20, "250–3,000 Hz のバンドパス", "音频带通",
     "tools/calibration/sync_video_audio.py:29 signal.butter(4, (250, 3000), 'bandpass', fs=8000)", CODE, ""),
    (20, "16.7 ms", "60 fps 的帧间隔", "1/60 = 16.67 ms", OK, ""),
    (20, "+4.922 s", "左右视频的音频偏移",
     "重跑 tools/calibration/sync_video_audio.py IMG_1751.MOV IMG_2092.MOV → 输出 +4.922 s", OK,
     "命令：PATH=/opt/homebrew/bin:$PATH python tools/calibration/sync_video_audio.py video_samples/IMG_1751.MOV video_samples/IMG_2092.MOV /tmp/out.mp4"),
    (20, "正規化相関 0.043", "该偏移的可信度", "同上命令的输出 audio correlation 0.043", OK, "重跑一致"),
    (20, "3.3 ms", "假定的同步误差",
     "无实测；页面上已注明「仮定した同期ずれの例・実測の精度ではない」", EXT,
     "保留为假设值即可，但答辩时不要说成测量值"),

    # ---- 标定
    (21, "3 つの誤差指標", "误差指标分层", "本研究设计", EXT, ""),
    (22, "iPad 20 / 24 点", "1749 的检测数",
     "/tmp/board_1749.json：max len(ids) = 20（1080p，非 4K）", OK,
     "点数正确。但页面写「4K。ボードの 20 点を検出」——1749 是 1920×1080，4K 的只有 iPhone 的 2094"),
    (22, "iPhone 5 / 24 点", "2090 的检测数",
     "/tmp/board_2090.json：max len(ids) = 5（1920×1080）", OK, ""),
    (22, "同じ 4K 映像のまま…再検出すると 24 点",
     "2094 的再检测",
     "/tmp/scan_board2.py detect_tiled()：1000×800 瓦片、1.5 倍放大；/tmp/board_2094_b.json max 24、size 3840×2160", BAD,
     "24 点确实来自同一段 4K 影像的 ROI 放大再检测。但那段影像是 IMG_2094（47.5 s），"
     "上表的 5 点来自另一段 IMG_2090（38.3 s，1080p）。所以「5 → 24」跨了两段素材，"
     "写成「同じ 4K 映像のまま」会把「换了一段素材」藏起来"),
    (22, "原因：4K のタイル分割で…",
     "检测失败的原因说明",
     "全仓库视频分辨率：iPad 1747–1754 均为 1920×1080；4K 只有 IMG_2094", BAD,
     "这条原因只对 iPhone 的 4K 素材成立；iPad 的 20/24 是 1080p 下的结果，不能用 4K 分块解释"),
    (23, "1754/2094", "配对用的第二组素材",
     "IMG_1754 = 1920×1080 / 40.9 s；IMG_2094 = 3840×2160 / 47.5 s", OK,
     "与第一组（1749 / 2090）是两次不同的拍摄。答辩若被问「后来有没有重拍」，这里要有明确答案"),
    (23, "1754/2094：24 / 24 / 共同 20",
     "第二组的角点",
     "board_1754_b.json max 24；board_2094_b.json max 24；12.18 s / 25.17 s 那一对：iPad 20 点、iPhone 22 点、共同 20 点", OK,
     "24 是整段视频的最大值；实际配对的帧是 20/22。表格里最好写成「最大 24、配对帧 20/22」"),
    (23, "必要最低 6 点", "标定最少角点",
     "tools/calibration/calibrate_stereo.py:13 MIN_CORNERS = 6", CODE, ""),
    (24, "0–1.7 s 最大 16 点", "第一段共同角点",
     "presentation_assets/make_figures_60.py:219-232 _calib_pairs()（offset −12.693 s，容差 0.09 s）", OK,
     "重跑 _calib_pairs()：0–2 s 内 11 对，最大 16"),
    (24, "11.4–12.7 s 最大 20 点", "第二段共同角点",
     "同上：11.35–12.68 s 内 9 对，最大 20", OK, ""),
    (24, "その間 約 10 秒間、共通点は 0", "中间的空档",
     "同上：2.0–11.3 s 之间共同点 ≥6 的配对为 0", OK, "实际空档约 9.7 s"),
    (24, "7.8° / 6.3°", "板法线的最大偏差",
     "make_figures_60.py calib_stats() 输出：iPad max dev 7.8、iPhone max dev 6.3", OK,
     "重跑打印一致；注意这是「相对各自平均法线」的偏差，用假定内参 K（fx=1100）估算"),
    (24, "オフセット −12.693 s", "配对用的时间偏移",
     "make_figures_60.py:222 off = -12.693（手调）", CODE,
     "这个偏移不是音频测出来的，是按板子姿态对齐后手调的——答辩被问「怎么同步的」时要能说清"),

    # ---- 标定参数（没有落盘）
    (25, "37 組", "试算的配对数",
     "无保存文件。仓库里没有 stereo.json / pose_3d.csv；用 _calib_pairs() 复算只有 20 组", NOSAVE,
     "需要重跑并保存输出：python tools/calibration/calibrate_stereo.py video_samples/IMG_1754.MOV video_samples/IMG_2094.MOV pairs.json stereo.json"),
    (25, "baseline 5.498 m", "基线长",
     "同上，只在控制台打印过，没有存盘", NOSAVE,
     "重跑后从 stereo.json 的 translation 取模；同时核对与两台机器的实际间距（约 3 m）"),
    (25, "fx（iPad）0.767 px", "iPad 焦距",
     "同上，未存盘", NOSAVE, "正常值应在 1,000–3,000 px 量级，0.767 说明标定崩了"),
    (25, "k₂ = −881", "iPad 径向畸变系数",
     "同上，未存盘", NOSAVE, ""),
    (25, "|k₂| < 1 程度", "合理范围",
     "经验判据，页面上已注明「本実装では」", EXT, "换成别的实现 / 归一化方式时这个门槛不通用"),

    # ---- 再拍方案
    (26, "共通視野で 10 秒以上 / 8–10 通り / 2 秒静止 / 手拍子 3 回 / 三脚 1.5 m / 右前 45°",
     "重拍协议", "本研究设计值", EXT, "都是计划值，不是测量值"),
    (26, "2 台のなす角は 90° → 約 135°", "改机位后的夹角",
     "几何估算：iPhone 从左侧移到右前 45°", EXT, "答辩时按「约」说即可"),

    # ---- 评价计划
    (27, "≤ 0.5 px / ≤ 10 px / ≤ 5°", "三级暂定基准",
     "本研究自定，页面上已注明「暫定値」", EXT, "没有外部标准来源，说清楚是自定即可"),
    (27, "37 組の試算では両視点とも十数〜二十数 px",
     "L2 的试算结果", "无保存文件（同第 25 页）", NOSAVE,
     "重跑 triangulate_pose_3d.py 并用 RMS 而非中位数重算后再写这个数"),

    # ---- 今后
    (28, "〜12 月前半 / 12 月〜1 月 / 1 月〜2 月 / 12/24", "时间安排",
     "学内日程与个人计划", EXT, ""),
    (28, "右肘 17 %・右膝 11 %", "欠损率",
     "keypoint_detection_summary.csv：right_elbow 16.93 %、right_knee 10.74 %", OK, ""),

    # ---- DTW
    (29, "手首速度のピーク ±26 フレーム", "切段窗口",
     "tools/compare_motion.py:117 segment_swings(half=26)；/tmp/make_dtw_som.py 同", CODE, ""),
    (29, "帯付き DP（Sakoe–Chiba）", "带宽 DTW",
     "tools/compare_motion.py:143 dtw_distance(band_frac=0.30)", CODE, "带宽 = 30 % 的最大长度"),
    (29, "平均絶対差 1.26°", "两个挥拍的 DTW 距离",
     "/tmp/dtw_som_stats.json：dtw_cost 1.26238、path_len 68；窗口 peaks 441 与 673", OK,
     "距离 = 累积代价 ÷ 路径长度，单位是度"),
    (29, "同じ選手の 2 スイング（左膝角度）", "图的来源",
     "presentation_assets/dtw_demo.png，由 /tmp/make_dtw_som.py 生成；特征 = 左膝角度", OK, ""),

    # ---- SOM
    (30, "8 × 8 のマップ", "SOM 网格",
     "tools/compare_motion.py:275 plot_som(side=8)；/tmp/make_dtw_som.py 同", CODE, ""),
    (30, "第 1・2 主成分で 84 %", "PCA 贡献率",
     "/tmp/dtw_som_stats.json：0.5755 + 0.2663 = 84.2 %", OK, ""),
    (30, "735 フレーム", "可用样本数",
     "/tmp/dtw_som_stats.json：samples 735", OK, "1,630 帧中 4 个特征都有效的帧"),
    (30, "検出の安定した 4 つ", "特征数",
     "/tmp/make_dtw_som.py:142 np.stack([EL, SH, KR, TR])：左肘、左肩、左膝、体干", CODE,
     "注意：compare_motion.py 的默认特征是左肘/左膝/体干 3 个，跑多人数据时要显式给 --features"),
    (30, "1 セルあたり 10 フレーム以上", "SOM 的经验门槛",
     "经验值；compare_motion.py:293 用的是「至少 320 帧才跑」的另一条门槛", EXT, ""),

    # ---- 文献
    (31, "12 篇文献", "参考文献",
     "各条均可按 DOI / 卷期核对；松井(1958) 体育学研究 3(2) 65–76", EXT,
     "motion.py:23 的注释也注明质量比取自 Matsui(1958) 男子平均值"),
]

# ---------------------------------------------------------------- 新第 13 页

NEW13 = [
    (13, "フレーム 241 / 1,630", "两条素材的帧数",
     "analysis_outputs/pingpong_s01/raw_keypoints.csv 241 行；analysis_outputs/raw_keypoints.csv 1,630 行", OK, ""),
    (13, "人 100.0 / 70.0", "「检测到人」的比例",
     "pingpong_s01/keypoint_detection_summary.csv person_detected_frames=241（241/241）；IMG_2092 1,141/1,630", OK, ""),
    (13, "対象 98.3 / 69.8", "锁定目标的比例",
     "237/241 = 98.34；1,137/1,630 = 69.75", OK, ""),
    (13, "姿勢 98.3 / 69.0", "姿态成立的比例",
     "237/241 = 98.34；1,124/1,630 = 68.96", OK, ""),
    (13, "右手首 96.3 / 39.1", "右手腕",
     "232/241 = 96.27；637/1,630 = 39.08", OK, ""),
    (13, "右肘 94.2 / 16.9", "右肘",
     "227/241 = 94.19；276/1,630 = 16.93", OK, ""),
    (13, "重心 98.3 / 66.6", "重心",
     "237/241 = 98.34；1,086/1,630 = 66.63", OK, ""),
    (13, "図：右手首 X / Y の比較", "图的来源",
     "presentation_assets/condition_compare.png ← presentation_assets/make_condition_fig.py"
     "（数据：pingpong_s01/raw_keypoints.csv 全段、raw_keypoints.csv 的 frame 480–720）", OK,
     ".venv/bin/python presentation_assets/make_condition_fig.py 即可重画"),
    (13, "別の被験者・別の日", "两条素材的关系",
     "mdls：pingpong_V_S01 拍摄于 2026-10-05；IMG_2092 拍摄于 2026-11-15", EXT,
     "人物也不同。所以是「同一套代码、不同条件」的参照，不是控制变量比较"),
]

# ---------------------------------------------------------------- 页码顺移（新第 13 页插入后，原 13–31 → 14–32）

import re as _re


def _shift_page(n):
    return n + 1 if n >= 13 else n


def _shift_ref(text):
    def rep(m):
        a = int(m.group(1))
        b = m.group(2)
        if a < 13:
            return m.group(0)
        out = f"第 {a + 1}"
        if b:
            out += f"・{int(b) + 1}"
        return out + " 页"
    return _re.sub(r"第 (\d+)(?:・(\d+))? 页", rep, text)


ROWS = [(_shift_page(r[0]), r[1], r[2], _shift_ref(r[3]), r[4], _shift_ref(r[5])) for r in ROWS]
ROWS = ROWS + NEW13
ROWS.sort(key=lambda r: r[0])

# ---------------------------------------------------------------- 汇总

SUMMARY = [
    ("这页是什么",
     "32 页 PPT 上每一个数字，对应到仓库里的文件、命令或代码行。答辩被问「这个数哪来的」，按页码查这张表。"),
    ("五种标记",
     "绿=本次重跑得到同一数值；蓝=数值就是代码里的常数（给了文件:行）；橙=跑过但输出没存盘，需要重跑；"
     "红=重算结果与页面不一致；灰=仓库外的来源（文献、厂商规格、学内日程）。"),
    ("这一版已改 1 处，还需确认 4 处",
     "① 已改：第 17 页周期 0.72–0.98 s → 1.58–1.63 s（与同页的图一致），并加了一句「スロー撮影なら実時間は半分」的保留；"
     "② 第 14・23 页仍写 iPad 4K，但仓库里的 iPad 素材全是 1080p，4K 只有 IMG_2094；"
     "③ 第 10 页写 16 部位、95 %，实现是 14 段、合计约 100 %；"
     "④ 第 18 页分项耗时 26.6・47.9 ms，trace 重算是 25.3・48.9 ms，且 timing.png 的数值是手写常数；"
     "⑤ 第 26・28 页的 37 组与标定参数没有落盘，需要重跑一次把 stereo.json 存下来。"),
]

RERUN = [
    ("标定参数（第 26・28 页：37 组、5.498 m、0.767 px、k₂ = −881）",
     "仓库里没有 stereo.json，也没有 pose_3d.csv。这些值只在控制台出现过。",
     "python tools/calibration/calibrate_stereo.py video_samples/IMG_1754.MOV video_samples/IMG_2094.MOV pairs.json stereo.json\n"
     "# pairs.json 用 [iPad 秒数, iPhone 秒数] 的数组；至少 6 组不同姿态"),
    ("人体再投影误差（第 28 页 L2：十数〜二十数 px）",
     "没有保存 pose_3d.csv，且当时用的是中位数，不是 RMS。",
     "python tools/calibration/triangulate_pose_3d.py <iPad 2d.csv> <iPhone 2d.csv> stereo.json pose_3d.csv --offset 4.922\n"
     "# 再从 pose_3d.csv 的 reproj 列按点算 RMS"),
    ("分项耗时（第 18 页：26.6 / 47.9 ms）",
     "trace_events.csv 重算是 25.3 / 48.9 ms；图里的数值是 make_figures_60.py:204 手写的。",
     "从 trace_events.csv 按 stage 求均值后，直接改 make_figures_60.py:204-205 的常数再重画"),
]


# ---------------------------------------------------------------- 写 xlsx

def _weight(text):
    """按显示宽度估算长度：CJK 记 2，其它记 1。"""
    return sum(2 if ord(ch) > 0x2E7F else 1 for ch in str(text))


def _lines(text, width):
    total = 0
    for part in str(text).split("\n"):
        total += max(1, -(-_weight(part) // max(1, int(width * 1.0))))
    return total


def style_header(ws, row, ncol):
    for c in range(1, ncol + 1):
        cell = ws.cell(row=row, column=c)
        cell.font = Font(bold=True, color="FFFFFF", size=10.5)
        cell.fill = PatternFill("solid", fgColor="0B5B56")
        cell.alignment = Alignment(vertical="center", horizontal="center", wrap_text=True)


def build_xlsx():
    wb = Workbook()

    # --- 摘要
    ws = wb.active
    ws.title = "摘要"
    ws.sheet_view.showGridLines = False
    ws["A1"] = "数字出典表"
    ws["A1"].font = Font(size=20, bold=True, color="0B5B56")
    ws["A2"] = "卒業研究 段階報告（2026-11-18・32 頁）"
    ws["A2"].font = Font(size=11, color="6D7B7A")

    r = 4
    for head, body in SUMMARY:
        ws.cell(row=r, column=1, value=head).font = Font(bold=True, size=11, color="0B5B56")
        c = ws.cell(row=r, column=2, value=body)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        c.font = Font(size=10.5)
        ws.row_dimensions[r].height = max(22, 15 * _lines(body, 105) + 6)
        r += 1

    r += 1
    ws.cell(row=r, column=1, value="统计").font = Font(bold=True, size=11, color="0B5B56")
    from collections import Counter
    cnt = Counter(row[4] for row in ROWS)
    r += 1
    for k in (OK, CODE, NOSAVE, BAD, EXT):
        ws.cell(row=r, column=1, value=k)
        ws.cell(row=r, column=1).fill = PatternFill("solid", fgColor=FILL[k])
        ws.cell(row=r, column=2, value=f"{cnt[k]} 项")
        r += 1
    ws.column_dimensions["A"].width = 34
    ws.column_dimensions["B"].width = 110

    # --- 主表
    ws = wb.create_sheet("数值出典")
    headers = ["页", "页面上的写法", "含义", "出处（文件:行 / 命令）", "状态", "备注・复现方法"]
    ws.append(headers)
    style_header(ws, 1, len(headers))
    widths = [5, 34, 20, 52, 15, 62]
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    for row in ROWS:
        ws.append(list(row))
        i = ws.max_row
        st = row[4]
        ws.cell(row=i, column=5).fill = PatternFill("solid", fgColor=FILL[st])
        for c in range(1, len(headers) + 1):
            cell = ws.cell(row=i, column=c)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cell.font = Font(size=9.5)
            cell.border = Border(bottom=Side(style="hair", color="DDE5E3"))
        n = max(_lines(row[k], widths[k]) for k in (1, 3, 5))
        ws.row_dimensions[i].height = max(17, 13.5 * n + 4)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:F{ws.max_row}"
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.print_title_rows = "1:1"

    # --- 重跑
    ws = wb.create_sheet("要重跑")
    ws.sheet_view.showGridLines = False
    headers = ["项目", "为什么需要重跑", "命令"]
    ws.append(headers)
    style_header(ws, 1, 3)
    for row in RERUN:
        ws.append(list(row))
        i = ws.max_row
        for c in range(1, 4):
            cell = ws.cell(row=i, column=c)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cell.font = Font(size=9.5, name="Menlo" if c == 3 else None)
        ws.row_dimensions[i].height = max(
            40, 13.5 * max(_lines(row[1], 44), _lines(row[2], 86)) + 6
        )
    for i, w in enumerate([34, 44, 86], 1):
        ws.column_dimensions[get_column_letter(i)].width = w

    # --- 读法
    ws = wb.create_sheet("判读规则")
    ws.sheet_view.showGridLines = False
    rules = [
        ("分母", "1,630 = 视频总帧；1,141 = 检测到人；1,137 = 锁定目标；1,124 = 姿态成立。任何百分比都要说清分母。"),
        ("角度", "2D 关节角是「看起来的角度」，随相机方向变化；3D 角度尚未验证。"),
        ("误差", "标定角点 RMS、人体重投影 RMS、关节角误差是三种不同的量，不能相加也不能互相替代。"),
        ("DTW 距离", "累积代价 ÷ 路径长度，单位是度；只说明两个序列有多像，不说明技术好坏。"),
        ("SOM", "单受试者、735 帧的预备计算；能说明特征被组织到地图上，不能说明熟练度。"),
        ("时间", "所有「日・周」都是 2026 年；拍摄 11-15，报告 11-18。"),
    ]
    ws.append(["项目", "判读时要说的一句话"])
    style_header(ws, 1, 2)
    for a, b in rules:
        ws.append([a, b])
        ws.cell(row=ws.max_row, column=1).alignment = Alignment(vertical="top")
        ws.cell(row=ws.max_row, column=2).alignment = Alignment(wrap_text=True, vertical="top")
        ws.cell(row=ws.max_row, column=2).font = Font(size=10)
        ws.row_dimensions[ws.max_row].height = 34
    ws.column_dimensions["A"].width = 14
    ws.column_dimensions["B"].width = 110

    wb.save(XLSX)
    return XLSX


# ---------------------------------------------------------------- 写 markdown

def build_md():
    lines = ["# 数字出典表", "",
             "卒業研究 段階報告（2026-11-18・32 頁）。左列是页码，中间是页面上的写法，右边是仓库里的出处。", ""]
    lines.append("**状态**：绿=重跑一致／蓝=代码常数／橙=跑过但没存盘／红=重算不一致／灰=外部来源。")
    lines.append("")
    lines.append(f"## {SUMMARY[2][0]}")
    lines.append("")
    for i, s in enumerate(SUMMARY[2][1].split("；"), 1):
        lines.append(f"{i}. {s.strip('；')}")
    lines.append("")
    lines.append("## 全表")
    lines.append("")
    lines.append("| 页 | 页面上的写法 | 出处 | 状态 | 备注 |")
    lines.append("|---:|---|---|---|---|")
    for p, text, mean, src, st, note in ROWS:
        t = text.replace("|", "\\|")
        s = src.replace("|", "\\|")
        n = note.replace("|", "\\|")
        lines.append(f"| {p} | {t} | `{s}` | {st} | {n} |")
    lines.append("")
    lines.append("## 需要重跑的项目")
    lines.append("")
    for name, why, cmd in RERUN:
        lines.append(f"### {name}")
        lines.append("")
        lines.append(why)
        lines.append("")
        lines.append("```sh")
        lines.append(cmd)
        lines.append("```")
        lines.append("")
    MD.write_text("\n".join(lines), encoding="utf-8")
    return MD


if __name__ == "__main__":
    print(build_xlsx())
    print(build_md())
