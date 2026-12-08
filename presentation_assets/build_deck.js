const pptxgen = require("pptxgenjs");
const path = require("path");

const pptx = new pptxgen();
pptx.layout = "LAYOUT_WIDE";
pptx.author = "ClawsGO Science Agent";
pptx.company = "ClawsGO";
pptx.subject = "卒業研究 中間報告";
pptx.title = "姿勢推定を用いた卓球スイング動作の分析";
pptx.lang = "ja-JP";

const FONT = "Hiragino Sans";
const NAVY = "123B57";
const NAVY_DARK = "0B2638";
const BLUE = "2E6F8E";
const PALE = "F4F8FA";
const LIGHT = "DCE9F2";
const ORANGE = "E8702A";
const RED = "A93226";
const TEXT = "1B2733";
const MUTED = "6B7C8C";
const LINE = "E1E9EE";
const WHITE = "FFFFFF";
const S = pptx.ShapeType;

const ASSETS = path.join(__dirname);
const IMG = {
  hero: path.join(ASSETS, "IMG_1750_frame_8p5s.png"),
  setup: path.join(ASSETS, "setup_topview.png"),
  detect: path.join(ASSETS, "detection_rates.png"),
  occl: path.join(ASSETS, "occlusion_pair.png"),
  series: path.join(ASSETS, "wrist_timeseries.png"),
  calib: path.join(ASSETS, "calibration_zoom.png"),
};

function txt(slide, text, o = {}) {
  const opt = Object.assign({
    x: 0.6, y: 1.4, w: 12.1, h: 0.4,
    fontFace: FONT, fontSize: 14, color: TEXT, bold: false,
    align: "left", valign: "top", margin: 0, breakLine: false,
  }, o);
  slide.addText(text, opt);
}

function card(slide, x, y, w, h, fill = PALE, line = LINE) {
  slide.addShape(S.roundRect, {
    x, y, w, h, rectRadius: 0.09,
    fill: { color: fill },
    line: { color: line, width: 0.75 },
    shadow: { type: "outer", color: "8FA3B0", blur: 7, offset: 1.5, angle: 90, opacity: 0.10 },
  });
}

function ball(slide, x, y, d, label, color = ORANGE) {
  slide.addShape(S.ellipse, {
    x, y, w: d, h: d, fill: { color }, line: { color: WHITE, width: 1.2 },
  });
  txt(slide, String(label), {
    x, y, w: d, h: d, fontSize: Math.round(d * 33), color: WHITE, bold: true,
    align: "center", valign: "middle",
  });
}

function footer(slide, page) {
  txt(slide, "姿勢推定を用いた卓球スイング動作の分析｜2026.11.18", {
    x: 0.6, y: 7.14, w: 9.0, h: 0.2, fontSize: 8.5, color: MUTED,
  });
  txt(slide, String(page).padStart(2, "0"), {
    x: 12.1, y: 7.12, w: 0.65, h: 0.22, fontSize: 9, color: MUTED, align: "right",
  });
}

function base(kicker, title, page, opts = {}) {
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  txt(s, kicker, {
    x: 0.62, y: 0.34, w: 8, h: 0.24, fontSize: 10, color: ORANGE, bold: true, charSpacing: 1.8,
  });
  txt(s, title, {
    x: 0.6, y: 0.62, w: 12.1, h: 0.6, fontSize: opts.titleSize || 29, bold: true, color: NAVY,
  });
  footer(s, page);
  return s;
}

function notes(slide, text) {
  slide.addNotes(text);
}

// ---------------------------------------------------------------- 01 title
{
  const s = pptx.addSlide();
  s.addImage({ path: IMG.hero, x: 0, y: 0, w: 13.333, h: 7.5 });
  s.addShape(S.rect, { x: 0, y: 0, w: 13.333, h: 7.5, fill: { color: NAVY_DARK, transparency: 30 }, line: { color: NAVY_DARK, width: 0 } });
  txt(s, "卒業研究 中間報告", { x: 0.85, y: 1.15, w: 8, h: 0.3, fontSize: 12, color: "F2B48C", bold: true, charSpacing: 2 });
  txt(s, "姿勢推定を用いた\n卓球スイング動作の分析", {
    x: 0.8, y: 1.65, w: 9.8, h: 2.1, fontSize: 40, color: WHITE, bold: true, lineSpacing: 46,
  });
  txt(s, "2D 時系列の実装から、二視点 3D 再構成の予備検討へ", {
    x: 0.85, y: 3.95, w: 9.6, h: 0.45, fontSize: 16, color: "D9E6EE",
  });
  s.addShape(S.ellipse, { x: 0.85, y: 5.55, w: 0.14, h: 0.14, fill: { color: ORANGE }, line: { color: ORANGE, width: 0 } });
  txt(s, "2026 年 11 月 18 日", { x: 1.15, y: 5.45, w: 5, h: 0.35, fontSize: 12, color: "E8F0F5" });
  txt(s, "実験：2026-11-15 / iPad Pro 11 + iPhone SE", {
    x: 0.85, y: 6.45, w: 8, h: 0.3, fontSize: 10, color: "AFC3D0",
  });
  notes(s, "本日は、2D時系列解析の実装結果と、二視点3D再構成の準備状況を報告します。結論から言うと、2Dは動いていますが、3Dは標定データの不足で未完了です。その原因まで特定できたので、次回の撮影方法まで含めて話します。");
}

// ---------------------------------------------------------------- 02 conclusion
{
  const s = base("SUMMARY", "本日の結論", 2);
  const rows = [
    ["2D 計測は動作している", "同一スイング・同一モデルで、右手首の検出率は後方 70.7%、側面 92.9%。視点依存が大きい。"],
    ["二視点の撮影と音声同期は実施した", "iPad 後方＋iPhone 側面、1080p / 60 fps。音声相互相関で offset +4.922 s を推定した。"],
    ["3D 再構成は未完了。原因は標定データ", "iPhone 側の共通角点は同時刻で最大 1 点（必要 6 点）。標定ファイルは未生成で、3D 座標は算出していない。"],
  ];
  rows.forEach((r, i) => {
    const y = 1.45 + i * 1.52;
    ball(s, 0.65, y + 0.12, 0.46, i + 1);
    txt(s, r[0], { x: 1.35, y, w: 11.2, h: 0.4, fontSize: 19, bold: true, color: NAVY });
    txt(s, r[1], { x: 1.35, y: y + 0.46, w: 11.2, h: 0.66, fontSize: 13, color: TEXT, lineSpacing: 19 });
    if (i < 2) s.addShape(S.line, { x: 1.35, y: y + 1.28, w: 11.1, h: 0, line: { color: LINE, width: 1 } });
  });
  card(s, 0.6, 6.05, 12.13, 0.72, "FDF1E8", "F3D7C3");
  txt(s, "できなかったことも、原因と次の手順まで含めて報告します。", {
    x: 0.9, y: 6.22, w: 11.6, h: 0.4, fontSize: 13.5, bold: true, color: ORANGE,
  });
  notes(s, "結論は3点です。2Dの計測パイプラインは動いています。二視点の撮影と音声同期も実施しました。しかし3D再構成は、標定に必要な共通角点が足りず未完了です。今日はこの3点目を、失敗の言い訳ではなく、次に何を直すかという形で説明します。");
}

// ---------------------------------------------------------------- 03 background & related work
{
  const s = base("BACKGROUND", "背景と先行研究", 3);
  txt(s, "なぜ動画から測るのか", { x: 0.6, y: 1.3, w: 5.4, h: 0.35, fontSize: 16, bold: true, color: NAVY });
  const bullets = [
    ["学習の入口", "初心者は自分のフォームを客観視しにくい。可視化は動作理解の助けになる。"],
    ["計測コスト", "光学式モーションキャプチャは高精度だが、設備と準備の負担が大きい。"],
    ["姿勢推定の限界", "安価で非接触に計測できる一方、推定座標はそのまま真値ではない。"],
  ];
  bullets.forEach((b, i) => {
    const y = 1.85 + i * 1.35;
    s.addShape(S.ellipse, { x: 0.66, y: y + 0.08, w: 0.11, h: 0.11, fill: { color: ORANGE }, line: { color: ORANGE, width: 0 } });
    txt(s, b[0], { x: 0.95, y, w: 4.9, h: 0.3, fontSize: 14.5, bold: true, color: NAVY });
    txt(s, b[1], { x: 0.95, y: y + 0.34, w: 4.9, h: 0.72, fontSize: 12.5, color: TEXT, lineSpacing: 18 });
  });

  txt(s, "先行研究", { x: 6.5, y: 1.3, w: 6.2, h: 0.35, fontSize: 16, bold: true, color: NAVY });
  const refs = [
    ["Bootsma & van Wieringen (1990)", "卓球フォアハンドの時間制御。打球時点の正確さが開始時より高い。"],
    ["Rodrigues et al. (2002)", "頭部・視線・腕の協調を、動作時系列として扱う。"],
    ["Wu et al. (2023)", "卓球動画への姿勢推定の適用。角度や遮蔽による誤検出を報告。"],
    ["Zsarnoczky-Dulhazi et al. (2024)", "OpenPose の関節角を Kinovea と比較（スクワット）。"],
  ];
  refs.forEach((r, i) => {
    const y = 1.8 + i * 1.08;
    card(s, 6.45, y, 6.3, 0.92, i % 2 ? WHITE : PALE);
    txt(s, r[0], { x: 6.65, y: y + 0.1, w: 5.9, h: 0.26, fontSize: 10.5, bold: true, color: BLUE });
    txt(s, r[1], { x: 6.65, y: y + 0.38, w: 5.9, h: 0.48, fontSize: 11.5, color: TEXT, lineSpacing: 15 });
  });
  card(s, 0.6, 6.3, 12.13, 0.6, "EDF4F8", "D5E5EE");
  txt(s, "本研究の位置付け：市販カメラ・姿勢推定・標定・時系列処理を組み合わせ、どこまで定量評価に使えるかを確かめる。", {
    x: 0.85, y: 6.43, w: 11.7, h: 0.35, fontSize: 12, bold: true, color: NAVY,
  });
  notes(s, "背景は、安価な動画計測でフォームを可視化したいという点です。先行研究では、卓球の時間制御や視線・腕の協調が示され、姿勢推定の適用と誤検出の報告もあります。本研究は、計測そのものの信頼性をどこまで確保できるかを扱います。");
}

// ---------------------------------------------------------------- 04 aims
{
  const s = base("RESEARCH AIM", "研究目的と 3 つの課題", 4);
  card(s, 0.6, 1.3, 12.13, 0.95, "EDF4F8", "D5E5EE");
  txt(s, "動画から、スイングの関節運動を「再現可能な精度」で取り出す。", {
    x: 0.88, y: 1.48, w: 11.6, h: 0.55, fontSize: 20, bold: true, color: NAVY,
  });

  const rqs = [
    ["RQ 1", "2D でどこまで安定に取れるか", ["関節点の検出率", "欠損長と再現性", "視点による差"]],
    ["RQ 2", "二視点 3D の誤差は何 cm か", ["標定の再投影誤差", "三角測量の誤差", "1 視点との比較"]],
    ["RQ 3", "時系列で動作差を検出できるか", ["正規化した関節角", "DTW による時間整合", "SPM による区間比較"]],
  ];
  rqs.forEach((r, i) => {
    const x = 0.6 + i * 4.12;
    card(s, x, 2.55, 3.88, 3.25);
    txt(s, r[0], { x: x + 0.28, y: 2.75, w: 3.3, h: 0.3, fontSize: 11, bold: true, color: ORANGE, charSpacing: 1.5 });
    txt(s, r[1], { x: x + 0.28, y: 3.1, w: 3.35, h: 0.85, fontSize: 16.5, bold: true, color: NAVY, lineSpacing: 22 });
    r[2].forEach((item, j) => {
      s.addShape(S.ellipse, { x: x + 0.3, y: 4.0 + j * 0.4 + 0.07, w: 0.09, h: 0.09, fill: { color: BLUE }, line: { color: BLUE, width: 0 } });
      txt(s, item, { x: x + 0.52, y: 3.94 + j * 0.4, w: 3.0, h: 0.3, fontSize: 11.5, color: TEXT });
    });
  });
  txt(s, "本発表は RQ 1 の結果と、RQ 2 の準備状況まで。", {
    x: 0.62, y: 6.15, w: 11.8, h: 0.35, fontSize: 13, bold: true, color: ORANGE,
  });
  notes(s, "目的は、動画からスイングの関節運動を再現可能な精度で取り出すことです。課題は3つ。2Dの安定性、二視点3Dの誤差、その時系列で動作差を検出できるか。今日は1つ目と、2つ目の準備状況まで報告します。");
}

// ---------------------------------------------------------------- 05 pipeline
{
  const s = base("PIPELINE", "全体パイプラインと現在地", 5);
  const lane = (y, label, items, doneCount, accent) => {
    txt(s, label, { x: 0.6, y: y + 0.55, w: 0.9, h: 0.4, fontSize: 12, bold: true, color: accent, align: "center" });
    const w = 1.66, gap = 0.16;
    items.forEach((item, i) => {
      const x = 1.65 + i * (w + gap);
      const done = i < doneCount;
      s.addShape(S.roundRect, {
        x, y, w, h: 0.95, rectRadius: 0.08,
        fill: { color: done ? NAVY : "FDF1E8" },
        line: done ? { color: NAVY, width: 0 } : { color: ORANGE, width: 1.2, dashType: "dash" },
      });
      txt(s, item, {
        x: x + 0.08, y: y + 0.12, w: w - 0.16, h: 0.7, fontSize: 11, bold: true,
        color: done ? WHITE : ORANGE, align: "center", valign: "middle", lineSpacing: 13,
      });
      if (i < items.length - 1) {
        s.addShape(S.chevron, {
          x: x + w + 0.015, y: y + 0.36, w: 0.13, h: 0.22,
          fill: { color: done ? NAVY : "C9D6DF" }, line: { color: WHITE, width: 0 },
        });
      }
    });
  };
  lane(1.5, "2D 解析", ["撮影", "姿勢推定", "追跡・CSV", "補間・平滑化", "正規化・角度", "時系列解析"], 6, NAVY);
  lane(3.55, "3D 再構成", ["音声同期", "標定", "対応点", "三角測量", "再投影評価"], 1, ORANGE);

  card(s, 0.6, 4.95, 12.13, 1.45, "EDF4F8", "D5E5EE");
  txt(s, "現在地", { x: 0.85, y: 5.1, w: 1.5, h: 0.3, fontSize: 12, bold: true, color: ORANGE });
  txt(s, "2D は 6 工程すべて実装済み。3D は「標定」で停止している。", {
    x: 2.0, y: 5.06, w: 10.4, h: 0.35, fontSize: 15, bold: true, color: NAVY,
  });
  txt(s, "同期は音声で推定できたが、標定に必要な共通角点が足りないため、三角測量へ進めていない。", {
    x: 2.0, y: 5.48, w: 10.4, h: 0.55, fontSize: 12, color: TEXT, lineSpacing: 17,
  });
  s.addShape(S.ellipse, { x: 11.95, y: 5.05, w: 0.13, h: 0.13, fill: { color: ORANGE }, line: { color: ORANGE, width: 0 } });
  txt(s, "未完了", { x: 11.35, y: 5.25, w: 1.3, h: 0.25, fontSize: 9, color: ORANGE, align: "right" });
  txt(s, "実施済み", { x: 11.05, y: 5.72, w: 1.5, h: 0.25, fontSize: 9, color: NAVY, align: "right" });
  s.addShape(S.ellipse, { x: 11.95, y: 5.52, w: 0.13, h: 0.13, fill: { color: NAVY }, line: { color: NAVY, width: 0 } });
  notes(s, "全体は2D解析と3D再構成の2本です。2Dは、撮影から時系列解析まで6工程すべて実装しました。3Dは、標定・同期・対応点・三角測量・再投影評価のうち、同期までは進みましたが、標定で止まっています。");
}

// ---------------------------------------------------------------- 06 implementation
{
  const s = base("IMPLEMENTATION", "実装した 2D パイプライン", 6);
  const steps = [
    ["姿勢推定と追跡", "YOLO Pose（17 点系）で関節点を抽出し、人物 ID を追跡。1 フレーム 1 行の CSV に保存。"],
    ["欠損の補間", "信頼度 0.5 未満を欠損として扱い、5 フレーム以下の穴だけ線形補間。"],
    ["平滑化", "Savitzky–Golay フィルタ（window 13、2 次）を、連続する有効区間の内側だけで適用。"],
    ["正規化", "原点を center（欠損時は hip）、尺度を torso 長にして、カメラ距離の影響を除く。"],
    ["特徴量", "肘・膝の角度、肩・股関節ライン、体幹角度の計 8 種。"],
  ];
  steps.forEach((st, i) => {
    const y = 1.35 + i * 1.02;
    ball(s, 0.62, y + 0.08, 0.38, i + 1, BLUE);
    txt(s, st[0], { x: 1.18, y, w: 5.4, h: 0.3, fontSize: 14, bold: true, color: NAVY });
    txt(s, st[1], { x: 1.18, y: y + 0.32, w: 5.55, h: 0.6, fontSize: 11.5, color: TEXT, lineSpacing: 16 });
  });

  card(s, 7.0, 1.3, 5.75, 4.6, PALE);
  txt(s, "コード上の既定値", { x: 7.25, y: 1.48, w: 5.2, h: 0.3, fontSize: 13, bold: true, color: NAVY });
  const params = [
    ["補間", "max_gap = 5 frame"],
    ["平滑化", "window = 13, polyorder = 2"],
    ["正規化の原点", "center → hip の順にフォールバック"],
    ["正規化の尺度", "torso → shoulder → hip"],
    ["角度特徴量", "8 種類（肘・膝・肩・股・体幹）"],
    ["重心", "身体分節モデル（Matsui 1958）の 2D 投影"],
  ];
  params.forEach((p, i) => {
    const y = 1.95 + i * 0.62;
    txt(s, p[0], { x: 7.25, y, w: 1.65, h: 0.28, fontSize: 10.5, color: MUTED });
    txt(s, p[1], { x: 8.9, y, w: 3.6, h: 0.28, fontSize: 11.5, bold: true, color: TEXT });
    if (i < params.length - 1) s.addShape(S.line, { x: 7.25, y: y + 0.42, w: 5.25, h: 0, line: { color: LINE, width: 0.75 } });
  });
  txt(s, "Center は実測の身体質量中心ではなく、分節質量比による推定値。", {
    x: 0.62, y: 6.35, w: 11.9, h: 0.3, fontSize: 11, color: MUTED,
  });
  notes(s, "2D側の実装です。YOLOで関節点を出し、追跡してCSVにします。欠損は5フレーム以下だけ補間し、Savitzky-Golayで平滑化します。その後、体型差とカメラ距離を消すために、center基準・torso長で正規化し、角度特徴量を出します。Centerは推定値で、実測の重心ではない点に注意してください。");
}

// ---------------------------------------------------------------- 07 capture
{
  const s = base("DATA", "撮影実験（2026-11-15）", 7);
  s.addImage({ path: IMG.setup, x: 0.45, y: 1.35, w: 7.0, h: 3.58 });
  txt(s, "模式図：後方 iPad と側面 iPhone。2 台は音声で同期。", {
    x: 0.55, y: 5.1, w: 7.0, h: 0.3, fontSize: 9.5, color: MUTED,
  });
  card(s, 0.45, 5.65, 7.0, 0.95, "EDF4F8", "D5E5EE");
  txt(s, "2 視点の狙い", { x: 0.68, y: 5.95, w: 1.8, h: 0.24, fontSize: 9.5, bold: true, color: ORANGE });
  txt(s, "片方で隠れる関節を、もう片方の視点で補う。", {
    x: 1.95, y: 5.9, w: 5.3, h: 0.4, fontSize: 12, bold: true, color: NAVY, lineSpacing: 16,
  });

  card(s, 8.3, 1.3, 4.45, 3.0, PALE);
  txt(s, "使用したデータ", { x: 8.55, y: 1.45, w: 4.0, h: 0.3, fontSize: 13, bold: true, color: NAVY });
  const rows = [
    ["", "iPad（後方）", "iPhone（側面）"],
    ["打球", "IMG_1751", "IMG_2092"],
    ["標定①", "IMG_1749", "IMG_2090"],
    ["標定②", "IMG_1754", "IMG_2094"],
    ["解像度", "1080p / 60", "1080p / 60"],
  ];
  rows.forEach((r, i) => {
    const y = 1.9 + i * 0.44;
    const bold = i === 0;
    txt(s, r[0], { x: 8.55, y, w: 1.1, h: 0.25, fontSize: 9.5, color: MUTED, bold });
    txt(s, r[1], { x: 9.55, y, w: 1.5, h: 0.25, fontSize: 9.5, color: bold ? BLUE : TEXT, bold });
    txt(s, r[2], { x: 11.05, y, w: 1.6, h: 0.25, fontSize: 9.5, color: bold ? ORANGE : TEXT, bold });
    if (i === 0) s.addShape(S.line, { x: 8.55, y: y + 0.3, w: 3.95, h: 0, line: { color: LINE, width: 1 } });
  });

  card(s, 8.3, 4.5, 4.45, 1.05, "FDF1E8", "F3D7C3");
  txt(s, "音声同期", { x: 8.55, y: 4.62, w: 4.0, h: 0.25, fontSize: 10, bold: true, color: ORANGE });
  txt(s, "offset = +4.922 s", { x: 8.55, y: 4.88, w: 4.0, h: 0.32, fontSize: 17, bold: true, color: NAVY });
  txt(s, "相互相関 0.043（弱い）。同期誤差は未評価。", { x: 8.55, y: 5.22, w: 4.0, h: 0.25, fontSize: 9, color: MUTED });

  txt(s, "打球 13 s・標定 27–47 s。標定②の iPhone のみ 4K。", {
    x: 8.32, y: 5.72, w: 4.4, h: 0.5, fontSize: 9.5, color: MUTED, lineSpacing: 13,
  });
  notes(s, "11月15日に、後方iPadと側面iPhoneで撮りました。打球は1751と2092、標定は1749/2090と1754/2094です。2台は別々に録画しているので、音声の相互相関で4.922秒のずれを推定しました。ただし相関は弱く、同期誤差そのものはまだ評価できていません。");
}

// ---------------------------------------------------------------- 08 detection result
{
  const s = base("RESULT 1", "関節点の検出率は視点に強く依存する", 8);
  s.addImage({ path: IMG.detect, x: 0.5, y: 1.3, w: 7.45, h: 4.03 });
  txt(s, "同じ 13 秒区間・同一人物。", {
    x: 0.62, y: 5.5, w: 6.8, h: 0.3, fontSize: 9.5, color: MUTED,
  });

  card(s, 8.35, 1.35, 4.4, 1.35, "FDF1E8", "F3D7C3");
  txt(s, "右手首", { x: 8.58, y: 1.48, w: 3.9, h: 0.25, fontSize: 10, bold: true, color: ORANGE });
  txt(s, "70.7% → 92.9%", { x: 8.58, y: 1.72, w: 3.9, h: 0.45, fontSize: 25, bold: true, color: NAVY });
  txt(s, "後方 → 側面で +22 ポイント", { x: 8.58, y: 2.22, w: 3.9, h: 0.25, fontSize: 9.5, color: MUTED });

  card(s, 8.35, 2.9, 4.4, 1.05, PALE);
  txt(s, "右足首", { x: 8.58, y: 3.0, w: 3.9, h: 0.25, fontSize: 10, bold: true, color: BLUE });
  txt(s, "35.6% → 100%", { x: 8.58, y: 3.24, w: 3.9, h: 0.4, fontSize: 20, bold: true, color: NAVY });

  card(s, 8.35, 4.1, 4.4, 1.05, PALE);
  txt(s, "右肩・右肘", { x: 8.58, y: 4.2, w: 3.9, h: 0.25, fontSize: 10, bold: true, color: BLUE });
  txt(s, "両視点で 95% 以上", { x: 8.58, y: 4.44, w: 3.9, h: 0.4, fontSize: 17, bold: true, color: NAVY });

  txt(s, "後方視点は腕の分析に使えない。", {
    x: 8.4, y: 5.45, w: 4.3, h: 0.55, fontSize: 14, bold: true, color: RED, lineSpacing: 19,
  });
  txt(s, "肩・肘が取れていても、手首が欠けるとスイング軌道は復元できない。", {
    x: 8.4, y: 6.0, w: 4.3, h: 0.6, fontSize: 10.5, color: MUTED, lineSpacing: 15,
  });
  notes(s, "結果1です。同じスイング、同じモデルでも、後方iPadでは右手首が70.7%、右足首が35.6%しか取れていません。側面iPhoneでは92.9%、100%です。肩と肘は両方とも95%以上なので、問題は前腕と下肢、つまり体の陰に入る部分です。後方視点は腕の分析には使えません。");
}

// ---------------------------------------------------------------- 09 occlusion
{
  const s = base("RESULT 2", "同じ瞬間でも、片方の視点では腕が消える", 9);
  s.addImage({ path: IMG.occl, x: 1.62, y: 1.25, w: 10.1, h: 5.5 });

  notes(s, "この2枚は同じ瞬間です。左の後方視点では、右手首が胴体の陰に入り、信頼度0.26でほぼ検出できていません。右の側面では0.98で腕の線が引けています。これが、二視点にした理由そのものです。");
}

// ---------------------------------------------------------------- 10 time series
{
  const s = base("RESULT 3", "2D 時系列は周期的に見えるが、精度は未評価", 10);
  s.addImage({ path: IMG.series, x: 0.5, y: 1.3, w: 7.95, h: 4.22 });
  txt(s, "側面 iPhone・右手首。点：raw、線：Savitzky–Golay 後。", {
    x: 0.62, y: 5.62, w: 7.6, h: 0.3, fontSize: 9.5, color: MUTED,
  });

  card(s, 8.6, 1.35, 4.15, 2.35, PALE);
  txt(s, "読み取れること", { x: 8.82, y: 1.47, w: 3.8, h: 0.3, fontSize: 12, bold: true, color: BLUE });
  const obs = ["X と Y に約 1.6 s の周期的変化", "平滑化で高周波の揺れを除去", "欠損は短い区間だけ補間"];
  obs.forEach((o, i) => {
    s.addShape(S.ellipse, { x: 8.85, y: 1.93 + i * 0.52 + 0.07, w: 0.09, h: 0.09, fill: { color: BLUE }, line: { color: BLUE, width: 0 } });
    txt(s, o, { x: 9.07, y: 1.87 + i * 0.52, w: 3.45, h: 0.4, fontSize: 10.5, color: TEXT, lineSpacing: 13 });
  });

  card(s, 8.6, 3.9, 4.15, 2.3, "FDF1E8", "F3D7C3");
  txt(s, "まだ言えないこと", { x: 8.82, y: 4.02, w: 3.8, h: 0.3, fontSize: 12, bold: true, color: ORANGE });
  const cav = ["平滑化で真値精度が上がったか", "1 周期 = 1 ストロークか", "関節角度の絶対値が正しいか"];
  cav.forEach((o, i) => {
    s.addShape(S.ellipse, { x: 8.85, y: 4.48 + i * 0.5 + 0.07, w: 0.09, h: 0.09, fill: { color: ORANGE }, line: { color: ORANGE, width: 0 } });
    txt(s, o, { x: 9.07, y: 4.42 + i * 0.5, w: 3.45, h: 0.4, fontSize: 10.5, color: TEXT, lineSpacing: 13 });
  });
  txt(s, "周期性は「動作の記述」には使えるが、「精度の証明」にはならない。", {
    x: 8.62, y: 6.3, w: 4.1, h: 0.55, fontSize: 10.5, bold: true, color: NAVY, lineSpacing: 14,
  });
  notes(s, "2D時系列はきれいな周期に見えます。右手首で約1.6秒周期です。ただし、これは平滑化後の見た目であって、真値との誤差を評価したわけではありません。周期が1ストロークに対応するかも、イベントと突き合わせていないので、まだ言えません。");
}

// ---------------------------------------------------------------- 11 calibration failure
{
  const s = base("PROBLEM", "3D 再構成は標定で停止している", 11);
  s.addImage({ path: IMG.calib, x: 0.5, y: 1.3, w: 7.55, h: 3.55 });


  card(s, 8.3, 1.3, 4.45, 1.25, PALE);
  txt(s, "iPad（後方）", { x: 8.55, y: 1.42, w: 3.9, h: 0.25, fontSize: 10, bold: true, color: BLUE });
  txt(s, "最大 20 角点", { x: 8.55, y: 1.66, w: 3.9, h: 0.4, fontSize: 20, bold: true, color: NAVY });
  txt(s, "標定に使える水準", { x: 8.55, y: 2.1, w: 3.9, h: 0.25, fontSize: 9, color: MUTED });

  card(s, 8.3, 2.7, 4.45, 1.25, "FDF1E8", "F3D7C3");
  txt(s, "iPhone（側面）", { x: 8.55, y: 2.82, w: 3.9, h: 0.25, fontSize: 10, bold: true, color: ORANGE });
  txt(s, "5 角点", { x: 8.55, y: 3.04, w: 3.9, h: 0.36, fontSize: 19, bold: true, color: ORANGE });
  txt(s, "6 点未満で標定不可（IMG_2090）", { x: 8.55, y: 3.4, w: 3.95, h: 0.24, fontSize: 8.8, color: RED });
  txt(s, "別組 IMG_2094 でも最大 8 点", { x: 8.55, y: 3.64, w: 3.95, h: 0.24, fontSize: 8.8, color: MUTED });

  card(s, 8.3, 4.1, 4.45, 1.25, "FFFFFF", "E1E9EE");
  txt(s, "同時刻の共通角点", { x: 8.55, y: 4.22, w: 3.9, h: 0.25, fontSize: 10, bold: true, color: MUTED });
  txt(s, "最大 1 点", { x: 8.55, y: 4.46, w: 3.9, h: 0.4, fontSize: 20, bold: true, color: RED });
  txt(s, "必要：6 点以上 × 6 姿勢", { x: 8.55, y: 4.9, w: 3.9, h: 0.25, fontSize: 9, color: MUTED });

  txt(s, "原因", { x: 0.62, y: 5.35, w: 1.2, h: 0.3, fontSize: 12, bold: true, color: NAVY });
  const causes = [
    "iPhone のピントが背景に合い、ボードが常にぼけている",
    "ボードが画面に対して小さく、角点が 5–8 点しか出ない",
    "同じ瞬間に両機で十分な角点が写る姿勢がない",
  ];
  causes.forEach((c, i) => {
    s.addShape(S.ellipse, { x: 0.66, y: 5.75 + i * 0.33 + 0.07, w: 0.09, h: 0.09, fill: { color: ORANGE }, line: { color: ORANGE, width: 0 } });
    txt(s, c, { x: 0.88, y: 5.68 + i * 0.33, w: 6.9, h: 0.3, fontSize: 11, color: TEXT });
  });

  card(s, 7.95, 5.62, 4.8, 0.85, "FBEAE6", "EFC9C1");
  txt(s, "stereo.json は未生成。3D 座標は算出していない。", {
    x: 8.15, y: 5.76, w: 4.45, h: 0.55, fontSize: 11.5, bold: true, color: RED, lineSpacing: 15,
  });
  notes(s, "ここが今回の一番大事な点です。iPadは最大20角点取れていますが、iPhoneは5点、同時刻の共通角点は最大1点でした。別の組でもiPhoneは最大8点、共通は0点です。標定には共通角点が6点以上必要なので、stereo.jsonを作れず、3D座標は出していません。原因はほぼ、iPhoneのピントが背景に合っていて、ボードが常にぼけていることです。");
}

// ---------------------------------------------------------------- 12 3D principle
{
  const s = base("3D RECONSTRUCTION", "二視点 3D の原理と、必要な条件", 12);

  // left diagram
  card(s, 0.6, 1.3, 6.4, 4.55, "F7FAFC");
  const camY = [2.1, 4.55];
  camY.forEach((cy, i) => {
    s.addShape(S.roundRect, { x: 1.15, y: cy - 0.18, w: 0.55, h: 0.36, rectRadius: 0.05, fill: { color: i ? ORANGE : NAVY }, line: { color: WHITE, width: 1 } });
    txt(s, i ? "Camera 2" : "Camera 1", {
      x: 0.72, y: i ? cy + 0.26 : cy - 0.52, w: 1.4, h: 0.25,
      fontSize: 9, color: i ? ORANGE : NAVY, bold: true, align: "center",
    });
  });
  // target point
  const px = 4.9, py = 3.25;
  s.addShape(S.ellipse, { x: px - 0.09, y: py - 0.09, w: 0.18, h: 0.18, fill: { color: ORANGE }, line: { color: ORANGE, width: 0 } });
  txt(s, "P (X, Y, Z)", { x: px + 0.15, y: py - 0.14, w: 1.5, h: 0.3, fontSize: 10, color: TEXT, bold: true });
  // two rays from camera centres to P
  s.addShape(S.line, { x: 1.7, y: 2.1, w: px - 1.7, h: py - 2.1, line: { color: NAVY, width: 1.4 } });
  s.addShape(S.line, { x: 1.7, y: py, w: px - 1.7, h: 4.55 - py, flipV: true, line: { color: ORANGE, width: 1.4 } });
  // baseline
  s.addShape(S.line, { x: 1.62, y: 2.1, w: 0, h: 2.45, line: { color: MUTED, width: 1, dashType: "dash" } });
  txt(s, "基線 b", { x: 0.62, y: 3.18, w: 0.9, h: 0.25, fontSize: 9, color: MUTED, align: "center" });
  txt(s, "視差 → 奥行き", { x: 4.55, y: 5.36, w: 2.2, h: 0.3, fontSize: 10, color: MUTED });
  txt(s, "再投影誤差 = ‖x_obs − x_proj‖", { x: 0.9, y: 5.38, w: 3.6, h: 0.25, fontSize: 9.5, color: MUTED, fontFace: "Courier New" });

  // right steps
  const st = [
    ["内部・外部標定", "レンズ歪みと 2 台の相対姿勢を推定"],
    ["同期・対応点", "同じ瞬間の同一点を、両画像で対応づける"],
    ["三角測量", "2 本の視線の交点として 3D 座標を計算"],
    ["再投影で検証", "3D 点を画像に戻し、2D 観測との差を測る"],
  ];
  st.forEach((x, i) => {
    const y = 1.35 + i * 1.12;
    ball(s, 7.3, y + 0.05, 0.36, i + 1);
    txt(s, x[0], { x: 7.82, y, w: 4.6, h: 0.3, fontSize: 13.5, bold: true, color: NAVY });
    txt(s, x[1], { x: 7.82, y: y + 0.32, w: 4.7, h: 0.5, fontSize: 10.5, color: TEXT, lineSpacing: 14 });
  });

  card(s, 7.3, 5.95, 5.4, 0.75, "FDF1E8", "F3D7C3");
  txt(s, "必要条件：共通角点 6 点以上 × 6 姿勢以上／同期 1 フレーム以内", {
    x: 7.5, y: 6.1, w: 5.0, h: 0.45, fontSize: 10.5, bold: true, color: ORANGE, lineSpacing: 14,
  });
  notes(s, "原理は通常のステレオ視です。2台のカメラの内部・外部パラメータを標定し、同じ瞬間の同一点を対応づけ、2本の視線の交点として3Dを出します。最後に3D点を画像へ戻して、2D観測との差、再投影誤差で検証します。条件は、共通角点6点以上を6姿勢以上、同期は1フレーム以内です。");
}

function GRAYLINE() { return "9AAAB8"; }

// ---------------------------------------------------------------- 13 protocol
{
  const s = base("NEXT EXPERIMENT", "再撮影プロトコル", 13);
  const cols = [
    ["撮影前", ["ボードを A3 以上にする", "画面の 1/3 以上に写す", "フォーカスと露出を固定", "両機を同じ解像度に"]],
    ["撮影中", ["10–15 姿勢をゆっくり提示", "各姿勢で 2 秒止める", "画面の四隅と中央をカバー", "開始時に拍手で同期"]],
    ["撮影後", ["共通角点 12 点以上を確認", "6 姿勢以上を確保", "再投影 RMS 2 px 未満", "打球前に標定を検証"]],
  ];
  cols.forEach((c, i) => {
    const x = 0.6 + i * 4.12;
    card(s, x, 1.35, 3.88, 3.95);
    ball(s, x + 0.26, 1.55, 0.4, i + 1, i === 1 ? ORANGE : NAVY);
    txt(s, c[0], { x: x + 0.78, y: 1.58, w: 2.8, h: 0.35, fontSize: 15, bold: true, color: NAVY });
    c[1].forEach((item, j) => {
      const y = 2.25 + j * 0.72;
      s.addShape(S.line, { x: x + 0.3, y: y + 0.1, w: 0.16, h: 0, line: { color: i === 1 ? ORANGE : BLUE, width: 1.6 } });
      txt(s, item, { x: x + 0.58, y, w: 3.0, h: 0.55, fontSize: 11, color: TEXT, lineSpacing: 14 });
    });
  });
  card(s, 0.6, 5.55, 12.13, 0.95, "EDF4F8", "D5E5EE");
  txt(s, "合格条件", { x: 0.85, y: 5.68, w: 1.4, h: 0.3, fontSize: 11, bold: true, color: ORANGE });
  txt(s, "共通角点 12 点以上 × 6 姿勢以上／再投影 RMS 2 px 未満／同期誤差 1 フレーム以内", {
    x: 2.1, y: 5.66, w: 10.4, h: 0.35, fontSize: 12.5, bold: true, color: NAVY,
  });
  txt(s, "6 点は下限。余裕を見て 12 点以上を確保し、満たすまで打球解析には進まない。", { x: 2.1, y: 6.05, w: 10.3, h: 0.3, fontSize: 10.5, color: MUTED });
  notes(s, "次回の撮影プロトコルです。ポイントは3つ。ボードを大きく写す、ピントと露出を固定する、各姿勢で共通角点が12点以上あることをその場で確認する。これを満たすまで打球の解析には進みません。撮影後に再投影RMSが2px未満かどうかで合格判定します。");
}

// ---------------------------------------------------------------- 14 evaluation
{
  const s = base("EVALUATION", "評価計画：3 つのレベルで確かめる", 14);
  const rows = [
    ["レベル 1", "2D の安定性", "検出率・最長欠損・試行間の再現性", "同一動画の再実行"],
    ["レベル 2", "3D の幾何精度", "再投影誤差・骨長のばらつき", "既知長（ボード・身体寸法）"],
    ["レベル 3", "動作指標の妥当性", "関節角・軌道の誤差", "1 視点 vs 2 視点／高速度カメラ"],
  ];
  rows.forEach((r, i) => {
    const y = 1.35 + i * 1.28;
    card(s, 0.6, y, 12.13, 1.1, i === 2 ? "FDF1E8" : PALE, i === 2 ? "F3D7C3" : LINE);
    txt(s, r[0], { x: 0.85, y: y + 0.18, w: 1.2, h: 0.3, fontSize: 10, bold: true, color: i === 2 ? ORANGE : BLUE, charSpacing: 0.8 });
    txt(s, r[1], { x: 2.1, y: y + 0.14, w: 2.8, h: 0.35, fontSize: 14, bold: true, color: NAVY });
    txt(s, r[2], { x: 5.0, y: y + 0.16, w: 4.0, h: 0.62, fontSize: 11, color: TEXT, lineSpacing: 15 });
    txt(s, r[3], { x: 9.25, y: y + 0.16, w: 3.2, h: 0.62, fontSize: 10.5, color: MUTED, lineSpacing: 14 });
  });

  txt(s, "誤差の内訳を分けて評価する", { x: 0.6, y: 5.3, w: 5.5, h: 0.3, fontSize: 12, bold: true, color: NAVY });
  const errs = ["標定誤差", "同期誤差", "2D 検出誤差", "三角測量"];
  errs.forEach((e, i) => {
    const x = 0.6 + i * 2.4;
    s.addShape(S.roundRect, { x, y: 5.75, w: 1.9, h: 0.55, rectRadius: 0.06, fill: { color: i === 3 ? NAVY : WHITE }, line: { color: i === 3 ? NAVY : "C9D6DF", width: 1 } });
    txt(s, e, { x, y: 5.88, w: 1.9, h: 0.3, fontSize: 10.5, bold: true, color: i === 3 ? WHITE : TEXT, align: "center" });
    if (i < 3) txt(s, "+", { x: x + 1.9, y: 5.88, w: 0.5, h: 0.3, fontSize: 13, color: MUTED, align: "center" });
  });
  txt(s, "→ 3D 位置の誤差", { x: 10.3, y: 5.9, w: 2.3, h: 0.3, fontSize: 12, bold: true, color: ORANGE });
  txt(s, "同じ試行で 1 視点と 2 視点を比較し、差が視差から来ているかを確かめる。", {
    x: 0.62, y: 6.55, w: 11.9, h: 0.3, fontSize: 10.5, color: MUTED,
  });
  notes(s, "評価は3段階に分けます。1つ目は2Dの安定性、2つ目は3Dの幾何精度、3つ目は動作指標としての妥当性です。特に、標定・同期・2D検出・三角測量の誤差を分解して、どこが効いているかを示します。最終的には同じ試行で1視点と2視点を比較します。");
}

// ---------------------------------------------------------------- 15 schedule
{
  const s = base("SCHEDULE", "12 月 24 日の要旨提出まで", 15);
  const x0 = 2.05, x1 = 12.55;
  const weeks = 5.4;
  const wx = (w) => x0 + (w / weeks) * (x1 - x0);
  const tasks = [
    ["再撮影・標定", 0.0, 1.7, NAVY],
    ["3D 精度検証", 1.7, 1.7, BLUE],
    ["2D 時系列・DTW / SPM 予備", 3.4, 1.2, BLUE],
    ["要旨執筆", 4.6, 0.8, ORANGE],
  ];
  tasks.forEach((t, i) => {
    const y = 1.65 + i * 1.02;
    txt(s, t[0], { x: 0.6, y: y + 0.12, w: 1.35, h: 0.45, fontSize: 10, bold: true, color: NAVY, lineSpacing: 12 });
    s.addShape(S.roundRect, { x: wx(t[1]), y, w: wx(t[1] + t[2]) - wx(t[1]), h: 0.42, rectRadius: 0.05, fill: { color: t[3] }, line: { color: t[3], width: 0 } });
  });
  // axis
  s.addShape(S.line, { x: x0, y: 5.95, w: x1 - x0, h: 0, line: { color: "C9D6DF", width: 1 } });
  const labels = [["11/18", 0], ["11/25", 1], ["12/2", 2], ["12/9", 3], ["12/16", 4], ["12/24", 5.4]];
  labels.forEach(([lab, w]) => {
    s.addShape(S.line, { x: wx(w), y: 5.88, w: 0, h: 0.14, line: { color: "C9D6DF", width: 1 } });
    txt(s, lab, { x: wx(w) - 0.4, y: 6.05, w: 0.8, h: 0.25, fontSize: 9, color: MUTED, align: "center" });
  });
  // milestone
  s.addShape(S.diamond, { x: wx(5.4) - 0.11, y: 5.65, w: 0.22, h: 0.22, fill: { color: ORANGE }, line: { color: WHITE, width: 1 } });
  txt(s, "A4 要旨", { x: wx(5.4) - 0.55, y: 5.35, w: 1.1, h: 0.25, fontSize: 9, bold: true, color: ORANGE, align: "center" });

  card(s, 0.6, 6.35, 12.13, 0.55, "EDF4F8", "D5E5EE");
  txt(s, "優先順位：新手法を増やすより、計測の再現性と評価方法を先に固める。", {
    x: 0.85, y: 6.47, w: 11.6, h: 0.3, fontSize: 11.5, bold: true, color: NAVY,
  });
  notes(s, "スケジュールです。11月中に再撮影と標定、12月上旬に3D精度、中旬に2D時系列とDTW・SPMの予備検討、最後に要旨をまとめます。優先順位は、新しい手法を増やすことではなく、計測の再現性と評価方法を固めることです。");
}

// ---------------------------------------------------------------- 16 summary (dark)
{
  const s = pptx.addSlide();
  s.background = { color: NAVY_DARK };
  txt(s, "CONCLUSION", { x: 0.62, y: 0.36, w: 6, h: 0.25, fontSize: 10, color: "F2B48C", bold: true, charSpacing: 2 });
  txt(s, "まとめ", { x: 0.6, y: 0.66, w: 10, h: 0.7, fontSize: 34, bold: true, color: WHITE });

  const items = [
    ["できたこと", "2D パイプラインを実装し、同一スイングを 2 視点で撮影・音声同期した。"],
    ["わかったこと", "関節点の検出率は視点に強く依存し、後方視点では手首・足首が欠ける。"],
    ["次にやること", "ボードを大きく写し、ピントを固定して再標定。共通角点 12 点以上を確認する。"],
  ];
  items.forEach((it, i) => {
    const y = 1.75 + i * 1.35;
    txt(s, String(i + 1).padStart(2, "0"), { x: 0.65, y, w: 0.8, h: 0.5, fontSize: 24, bold: true, color: ORANGE });
    txt(s, it[0], { x: 1.55, y, w: 3.0, h: 0.4, fontSize: 15, bold: true, color: "F2B48C" });
    txt(s, it[1], { x: 4.55, y: y - 0.02, w: 8.1, h: 0.8, fontSize: 14, color: WHITE, lineSpacing: 21 });
    if (i < 2) s.addShape(S.line, { x: 1.55, y: y + 1.08, w: 11.0, h: 0, line: { color: "2E4C60", width: 1 } });
  });
  txt(s, "3D は未完了。ただし、止まった原因は特定できた。", {
    x: 0.65, y: 6.25, w: 11.8, h: 0.45, fontSize: 17, bold: true, color: WHITE,
  });
  txt(s, "次回の撮影で、同じ手順が通るか検証する。", {
    x: 0.65, y: 6.72, w: 11.8, h: 0.3, fontSize: 11, color: "AFC3D0",
  });
  txt(s, "17", { x: 12.1, y: 7.12, w: 0.65, h: 0.22, fontSize: 9, color: "7E96A6", align: "right" });
  notes(s, "まとめです。2Dのパイプラインは実装し、二視点の撮影と同期も行いました。検出率が視点に強く依存することも、実データで確認できました。3Dは未完了ですが、原因は标定データの品質だと特定できています。次回、ボードを大きく、ピントを固定して再標定し、同じ手順が通るか検証します。");
}

// ---------------------------------------------------------------- 17 references
{
  const s = base("REFERENCES", "参考文献", 17);
  const refsL = [
    "[1] Bootsma, R. J. & van Wieringen, P. C. W. (1990). Timing an attacking forehand drive in table tennis. JEP: HPP, 16(1), 21–29.",
    "[2] Rodrigues, S. T., Vickers, J. N. & Williams, A. M. (2002). Head, eye and arm coordination in table tennis. J Sports Sci, 20(3), 187–200.",
    "[3] Wu, C.-H., Wu, T.-C. & Lin, W.-B. (2023). Exploration of Applying Pose Estimation Techniques in Table Tennis. Applied Sciences, 13(3), 1896.",
    "[4] Zsarnoczky-Dulhazi, F. et al. (2024). AI Based Motion Analysis Software for Sport and Physical Therapy Assessment. Rev Bras Med Esporte, 30, e2022_0020.",
  ];
  const refsR = [
    "[5] Lugaresi, C. et al. (2019). MediaPipe: A Framework for Building Perception Pipelines. arXiv:1906.08172.",
    "[6] Ultralytics. YOLO Pose Documentation. https://docs.ultralytics.com",
    "[7] OpenCV. Camera Calibration and ArUco / ChArUco. https://docs.opencv.org",
    "[8] Sakoe, H. & Chiba, S. (1978). Dynamic programming algorithm optimization for spoken word recognition. IEEE Trans. ASSP, 26(1), 43–49.",
  ];
  const col = (arr, x) => {
    arr.forEach((r, i) => {
      txt(s, r, { x, y: 1.5 + i * 1.24, w: 5.85, h: 1.05, fontSize: 12, color: TEXT, lineSpacing: 17 });
    });
  };
  col(refsL, 0.6);
  col(refsR, 6.7);
  txt(s, "本研究のデータ：IMG_1749 / 1751 / 1754（iPad）、IMG_2090 / 2092 / 2094（iPhone）。", {
    x: 0.62, y: 6.55, w: 11.8, h: 0.3, fontSize: 9.5, color: MUTED,
  });
  notes(s, "参考文献です。手法の位置付けは、卓球の時間制御、視線と腕の協調、姿勢推定の適用、関節角の検証です。技術資料は MediaPipe、Ultralytics、OpenCV、DTW の原典を挙げています。");
}

const out = process.env.OUT_PATH || path.join(__dirname, "../output/卓球スイング研究_組会中間報告_20261118.pptx");
pptx.writeFile({ fileName: out }).then(() => console.log("written", out));
