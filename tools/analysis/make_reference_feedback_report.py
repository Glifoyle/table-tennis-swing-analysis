"""基于保留原片时间戳的骨架数据，生成日文 A4 双面反馈草稿。"""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from reportlab.lib.colors import HexColor, white
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
import json
from feedback_analysis import DEFAULT_CONFIG, stats
from feedback_session import prepare, read_config

FONT = Path.home() / 'Library/Fonts/BIZUDPGothic-Regular.ttf'
BOLD = FONT.with_name('BIZUDPGothic-Bold.ttf')
font_manager.fontManager.addfont(str(FONT))
plt.rcParams.update({'font.family': font_manager.FontProperties(fname=str(FONT)).get_name(),
    'font.size': 10, 'axes.unicode_minus': False, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.labelcolor': '#415765', 'text.color': '#17334a',
    'xtick.color': '#536978', 'ytick.color': '#536978'})
pdfmetrics.registerFont(TTFont('JP', str(FONT)))
pdfmetrics.registerFont(TTFont('JPB', str(BOLD)))
W, H = A4
M = 33
WIDTH = W - 2*M
NAVY = '#17334a'
GREEN = '#087e79'
ORANGE = '#c15b2b'
GRAY = '#556e7c'


def text(c, s, x, y, size=9, color=NAVY, bold=False):
    c.setFillColor(HexColor(color))
    c.setFont('JPB' if bold else 'JP', size)
    c.drawString(x, y, s)


def para(c, s, x, y, width=WIDTH, size=8.4, leading=12):
    line = ''
    for ch in s:
        if ch == '\n' or pdfmetrics.stringWidth(line+ch, 'JP', size) > width:
            text(c, line, x, y, size)
            y -= leading
            line = '' if ch == '\n' else ch
        else:
            line += ch
    if line:
        text(c, line, x, y, size)
        y -= leading
    return y


def box(c, x, y, w, h, color='#f0f5f7'):
    c.setFillColor(HexColor(color))
    c.roundRect(x, y, w, h, 5, stroke=0, fill=1)


def section(c, no, s, y):
    text(c, no, M, y, 10, GREEN, True)
    text(c, s, M+23, y, 11, NAVY, True)


def image(c, path, top, height):
    im = ImageReader(str(path))
    iw, ih = im.getSize()
    scale = min(WIDTH/iw, height/ih)
    c.drawImage(im, (W-iw*scale)/2, top-ih*scale, iw*scale, ih*scale, mask='auto')


def curves(infos, key, grid):
    values = []
    for i in infos:
        for s in i['strokes']:
            t = i['times']-i['times'][s['T3']]
            if key in ('hip_x','hip_y'):
                axis = 0 if key == 'hip_x' else 1
                v = (i['hip'][:,axis]-i['hip'][s['T3'],axis])/i['torso']*100
                if axis: v = -v
            else:
                v = i[key]
            values.append(np.interp(grid, t, v, left=np.nan, right=np.nan))
    return np.asarray(values)


def plot_pair(person, refs, keys, path):
    fig, axes = plt.subplots(1,2,figsize=(9.6,3.1),dpi=190)
    grid = np.linspace(-.3,.3,121)
    labels = {'speed':('手首の速さ','胴体長/秒'), 'elbow':('持ち手側の肘角度','度'),
              'hip_x':('腰の水平移動','胴体長の％'), 'hip_y':('腰の上下移動','胴体長の％')}
    for ax,key in zip(axes,keys):
        for group,col,label in [(refs,ORANGE,'熟練者2名'), (person,GREEN,'ご本人')]:
            vals = curves(group,key,grid)
            med = np.nanmedian(vals,axis=0)
            q1,q3 = np.nanpercentile(vals,[25,75],axis=0)
            ax.fill_between(grid,q1,q3,color=col,alpha=.14,lw=0)
            ax.plot(grid,med,color=col,lw=2,label=label)
        ax.axvline(0,color='#8ca1aa',lw=.8,ls='--')
        if key.startswith('hip'): ax.axhline(0,color='#bccbd0',lw=.7)
        ax.set_title(labels[key][0],loc='left',fontsize=12,pad=10)
        ax.set_ylabel(labels[key][1],fontsize=9)
        ax.set_xlabel('手首速度ピークからの時間（秒）',fontsize=9)
        ax.set_xlim(-.3,.3)
        ax.set_xticks([-.3,-.15,0,.15,.3])
        ax.tick_params(labelsize=8)
        ax.grid(axis='y',color='#e0e8ec',lw=.7)
        ax.legend(fontsize=8,frameon=False,loc='upper right')
    fig.tight_layout(w_pad=2)
    fig.savefig(path,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)


def skeleton(person,refs,path):
    def representative(infos):
        pairs = [(i,s) for i in infos for s in i['strokes']]
        vals = np.array([[s['peak_speed'],s['elbow_T3'],s['t_total']] for _,s in pairs])
        z = (vals-np.nanmedian(vals,axis=0))/(np.nanstd(vals,axis=0)+1e-8)
        return pairs[int(np.nanargmin(np.nansum(abs(z),axis=1)))]
    selected = [representative(person),representative(refs)]
    fig,axes=plt.subplots(1,4,figsize=(9.6,2.85),dpi=190)
    edges=[('right_shoulder','left_shoulder'),('right_shoulder','right_hip'),
           ('left_shoulder','left_hip'),('right_hip','left_hip'),
           ('right_shoulder','right_elbow'),('right_elbow','right_wrist'),
           ('left_shoulder','left_elbow'),('left_elbow','left_wrist'),
           ('right_hip','right_knee'),('right_knee','right_ankle'),
           ('left_hip','left_knee'),('left_knee','left_ankle')]
    titles=['ピーク前 0.15 秒','ピーク前 0.07 秒','手首速度ピーク','ピーク後 0.12 秒']
    for ax,delta,title in zip(axes,[-.15,-.07,0,.12],titles):
        for (info,s),col in zip(selected,[GREEN,ORANGE]):
            target=info['times'][s['T3']]+delta
            f=int(np.argmin(abs(info['times']-target)))
            root=info['hip'][f]
            pts={k:(v[f]-root)/info['torso'] for k,v in info['points'].items()}
            for a,b in edges:
                seg=np.array([pts[a],pts[b]])
                if np.isfinite(seg).all():ax.plot(seg[:,0],-seg[:,1],color=col,lw=1.8,alpha=.84)
            for k in ['right_shoulder','right_elbow','right_wrist','right_knee']:
                p=pts[k]
                if np.isfinite(p).all():ax.plot(p[0],-p[1],'o',ms=3.5,color=col,mec='white',mew=.4)
        ax.set_title(title,fontsize=10,pad=6)
        ax.set_xlim(-1.35,1.4);ax.set_ylim(-1.85,1.45);ax.set_aspect('equal');ax.axis('off')
    fig.tight_layout(w_pad=.5)
    fig.savefig(path,bbox_inches='tight',pad_inches=.05)
    plt.close(fig)
    return [dict(clip=i['label'],source_frame_idx=i['rows'][s['T3']]['source_frame_idx'],
                 time_s=float(i['times'][s['T3']])) for i,s in selected]


def header(c,pid,page,date):
    c.setFillColor(HexColor(NAVY));c.rect(0,H-66,W,66,stroke=0,fill=1)
    text(c,'フォアハンド動作の比較レポート',M,H-30,17,'#ffffff',True)
    text(c,f'{pid}  |  撮影 {date}  |  本人向け・暫定版',M,H-49,9,'#ffffff')
    c.setFillColor(HexColor(GRAY));c.setFont('JP',7);c.drawRightString(W-M,21,f'{page} / 2')


def report(pid, paths=None, refpaths=None, out=None, config=DEFAULT_CONFIG):
    cfg = read_config(config, pid)
    player = cfg['players'][pid]
    date = cfg['date'].replace('-', '.')
    out = out or Path(cfg['output_dir']) / pid
    person, refs = prepare(cfg, config, pid, paths, refpaths)
    ps, rs = stats(person), stats(refs)
    if any(v['n'] == 0 for group in (ps, rs) for v in group.values()):
        raise ValueError('存在完全缺失的指标，需核查关节点后再出报告')
    out.mkdir(parents=True, exist_ok=True)
    counts = [len(i['strokes']) for i in person]
    ref_count = sum(len(i['strokes']) for i in refs)
    n1, n2 = player['success']
    t1, t2 = player['trials']
    top=out/f'{pid}_arm.png';bottom=out/f'{pid}_pelvis.png';sk=out/f'{pid}_skeleton.png'
    plot_pair(person,refs,['speed','elbow'],top)
    plot_pair(person,refs,['hip_x','hip_y'],bottom)
    samples=skeleton(person,refs,sk)
    rows=[]
    for i in person+refs:
        for no,s in enumerate(i['strokes'],1):
            rows.append(dict(clip=i['label'],candidate=no,time_s=i['times'][s['T3']],
                source_frame_idx=i['rows'][s['T3']]['source_frame_idx'],**s))
    with (out/f'{pid}_audit.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    data=dict(subject=pid,person=ps,reference=rs,representative=samples,
              n_by_clip={i['label']:len(i['strokes']) for i in person+refs})
    data.update(date=cfg['date'], hand=player['hand'], success=[n1,n2], trials=[t1,t2],
                windows={i['label']: i['window'] for i in person+refs})
    (out/f'{pid}_metrics.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
    pdf=out/f'{pid}_フォアハンド比較_暫定版.pdf'
    c=canvas.Canvas(str(pdf),pagesize=A4);c.setTitle(f'{pid} フォアハンド比較・暫定版');c.setAuthor('ClawsGO Science Agent')
    header(c,pid,1,date)
    para(c,'あなたの動きを、熟練者2名の動きと見比べました。数字の差と練習の手がかりをまとめた暫定版です。',M,758,size=9,leading=14)
    for j,(label,val,unit) in enumerate([
        ('前半加速区間の平均腕速',ps['mean_speed']['mean'],'胴体長/秒'),
        ('各候補のピーク腕速平均',ps['peak_speed']['mean'],'胴体長/秒'),
        ('記録上の返球成功率',(n1+n2)/(t1+t2)*100,f'％  （{n1+n2}/{t1+t2}）')]):
        cw=(WIDTH-18)/3;x=M+j*(cw+9);box(c,x,650,cw,64)
        text(c,label,x+9,699,7.5,GRAY)
        text(c,f'{val:.1f}',x+9,674,23,GREEN,True)
        text(c,unit,x+63,674,8,GRAY)
    text(c,f'返球成功：第1組 {n1}/{t1}  →  第2組 {n2}/{t2}    ｜    手首速度のピーク：第1組 {counts[0]} 回、第2組 {counts[1]} 回',M,636,8,GRAY)
    section(c,'01','腕の動きは、どこが違う？',612)
    image(c,top,598,190)
    para(c,'緑＝本人、橙＝熟練者2名。線は中央値、帯は中央50％の範囲。全候補を手首速度ピーク（0秒）でそろえました。0秒は実際に球へ当たる瞬間とは限りません。',M,403,size=8,leading=11)
    section(c,'02','代表動作の骨格を重ねると',363)
    image(c,sk,350,163)
    para(c,'各組の候補から典型的な1動作を選択。骨盤中心をそろえ、胴体長で大きさを調整しています。緑＝本人、橙＝参考。写真・氏名は含みません。',M,183,size=8,leading=11)
    box(c,M,80,WIDTH,65,'#fff2e2')
    para(c,'見方のポイント',M+10,128,WIDTH-20,9,12)
    peakdiff=ps['peak_speed']['mean']-rs['peak_speed']['mean']
    ediff=ps['elbow_T3']['mean']-rs['elbow_T3']['mean']
    para(c,f'参照平均との差は、手首のピーク速度で {peakdiff:+.1f} 胴体長/秒、ピーク時の肘角度で {ediff:+.0f}° でした。映像で加速のタイミングと腕の曲がり方を見比べましょう。',M+10,111,WIDTH-20,8.3,12)
    text(c,'2Dの画像計測です。腕速はラケット速度・球速と異なります。暫定値の確認条件は裏面へ。',M,51,7,GRAY)
    c.showPage();header(c,pid,2,date)
    section(c,'03','腰は、どのくらい動いている？',752)
    image(c,bottom,738,187)
    para(c,'腰＝左右の股関節点の中点（骨盤中心）。0秒の位置を基準に、右／上を正で表示。全身重心、左右の足への荷重や筋力を直接測った値ではありません。',M,547,size=8,leading=11)
    section(c,'04','数値で比べる（候補ごとの平均）',505)
    widths=[211,79,79,WIDTH-369]
    box(c,M,470,WIDTH,23,NAVY)
    for x,h in zip([M+9,M+217,M+296,M+375],['測定項目','本人','熟練者','本人−参照']):text(c,h,x,478,8,'#ffffff',True)
    entries=[('前半加速区間の平均腕速（胴体長/秒）','mean_speed',1),
             ('各候補のピーク腕速平均（胴体長/秒）','peak_speed',1),
             ('速度20％閾値間の動作時間（秒）','t_total',3),
             ('腕速ピーク時の肘角度（度）','elbow_T3',0),
             ('腕速ピーク時の膝角度（度）','knee_T3',0),
             ('腰の水平移動幅（胴体長の％）','pelvis_x_range',1),
             ('腰の上下移動幅（胴体長の％）','pelvis_y_range',1)]
    y=470
    for k,(name,key,nd) in enumerate(entries):
        if k%2==0:box(c,M,y-26,WIDTH,26,'#f2f6f7')
        a,b=ps[key]['mean'],rs[key]['mean']
        text(c,name,M+8,y-17,7.8)
        for x,value in zip([M+223,M+302,M+381],[a,b,a-b]):text(c,f'{value:+.{nd}f}' if x==M+381 else f'{value:.{nd}f}',x,y-17,9)
        y-=26
    text(c,f'本人 {sum(counts)} 候補 ／ 参照 {ref_count} 候補（2名分を集計）。角度は持ち手側を画像上で計測。',M,y-12,7,GRAY)
    section(c,'05','次の練習で試すこと',y-39)
    if ediff > 15:
        note='① 定点球を5球、いつもの振り方で打ち、台に入った数を記録しましょう。\n② 次の5球は、肘に少し余裕を持たせ、無理なく前に振ってみましょう。\n③ いつもの打ち方と交互に試し、返球数と振りやすさを比べましょう。'
    else:
        note='① ピーク腕速と肘の曲がり方を参考骨格と見比べ、定点球を5球。\n② 速さを増やす前に、同じ場所で安定して当てられるか確認しましょう。\n③ 腰の動きを大きくすることを目標にせず、楽に再現できる動きを探しましょう。'
    note = player.get('note', note)
    y=para(c,note,M,y-60,size=8.4,leading=14)
    text(c,'練習の仮説です。角度・速度の差だけで誤りや改善効果を判定しません。痛みが出る動きは避けてください。',M,y-3,6.8,GRAY)
    box(c,M,54,WIDTH,91,'#fff2e2')
    para(c,'測定・解釈について',M+10,128,WIDTH-20,8.8,12)
    para(c,f'・約240 fpsの原動画から4フレームごとに抽出し、元の時刻を使用。約0.12秒幅で平滑化しました。\n・動作時間は、手首の速さがピークの20％を下回る前後の時点で区切りました。\n・記録用紙は計{t1+t2}球、映像の腕速ピークは計{sum(counts)}回。成功率は記録用紙から計算し、各ピークと打球の対応は未確認です。\n・参照は経験者2名。カメラの角度や体の向き、姿勢推定の誤差も測定値に影響します。\n・数値は練習の目安です。自分の打ちやすさと返球の結果もあわせて確かめてください。',M+10,112,WIDTH-20,6.9,10)
    c.save();print(pdf)
    return pdf


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--id',required=True,help='场次配置中的参与者编号，例如 S03')
    p.add_argument('--config',type=Path,default=DEFAULT_CONFIG,help='场次 JSON 配置')
    p.add_argument('--person',type=Path,nargs=2,help='指定本人两组带时间戳的骨架缓存')
    p.add_argument('--reference',type=Path,nargs=4,help='按配置顺序指定两名参考对象的缓存')
    p.add_argument('--outdir',type=Path,help='覆盖配置中的报告输出目录')
    a=p.parse_args()
    try:
        report(a.id,a.person,a.reference,a.outdir,a.config)
    except (OSError, ValueError, KeyError, TypeError) as error:
        p.error(f'请核对配置和原始数据：{error}')


if __name__=='__main__':main()
