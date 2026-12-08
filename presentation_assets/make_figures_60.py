"""60 分组会发表用の図を生成する（実データのみ）。"""
import csv, json, math, subprocess, sys
from pathlib import Path
import cv2, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Polygon, Circle, Arc
from matplotlib.lines import Line2D
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
TEAL = "#0B5B56"
TEAL2 = "#3E8C85"
PALE = "#EAF3F1"
RUST = "#B4472E"
GOLD = "#C08A3E"
GRAY = "#6D7B7A"
INK = "#1B1B1B"

plt.rcParams.update({
    "font.family": "BIZ UDPGothic",
    "axes.unicode_minus": False,
    "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": "#B9C9C6", "xtick.color": GRAY, "ytick.color": GRAY,
    "figure.facecolor": "white", "axes.facecolor": "white",
})

def read_rows(p):
    with open(p, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def num(r, k):
    v = r.get(k, "")
    try: return float(v)
    except: return float("nan")

def skeleton_frame():
    rows = read_rows(ROOT / "analysis_outputs/raw_keypoints.csv")
    target = min(rows, key=lambda r: abs(int(r["frame_idx"]) - 1110))
    t = (int(target["frame_idx"]) - 1) / 60.0
    subprocess.run(["/opt/homebrew/bin/ffmpeg", "-nostdin", "-v", "error", "-ss", f"{t:.3f}",
                    "-i", str(ROOT / "video_samples/IMG_2092.MOV"), "-frames:v", "1",
                    "-y", "/tmp/render/frame_skel.png"], check=True)
    img = cv2.cvtColor(cv2.imread("/tmp/render/frame_skel.png"), cv2.COLOR_BGR2RGB)
    img = cv2.convertScaleAbs(img, alpha=1.28, beta=20)
    pts = {}
    for k in ("right_shoulder","right_elbow","right_wrist","left_shoulder","left_elbow","left_wrist",
              "right_hip","left_hip","right_knee","left_knee","right_ankle","left_ankle","right_foot","left_foot"):
        if target.get(f"{k}_valid") == "1":
            pts[k] = (num(target, f"{k}_x"), num(target, f"{k}_y"))
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=220)
    ax.imshow(img)
    ax.set_xlim(700, 1860); ax.set_ylim(1000, 60)
    ax.axis("off")
    chains = [
        ("right_shoulder","right_elbow","right_wrist",RUST,3.0),
        ("left_shoulder","left_elbow","left_wrist",TEAL,2.2),
        ("right_hip","right_knee","right_ankle","right_foot",TEAL,2.2),
        ("left_hip","left_knee","left_ankle","left_foot",TEAL,2.2),
        ("right_shoulder","left_shoulder",TEAL,2.0),
        ("right_hip","left_hip",TEAL,2.0),
        ("right_shoulder","right_hip",TEAL,2.0),
        ("left_shoulder","left_hip",TEAL,2.0),
    ]
    for *ch, col, lw in chains:
        for a,b in zip(ch, ch[1:]):
            if a in pts and b in pts:
                ax.plot([pts[a][0],pts[b][0]],[pts[a][1],pts[b][1]], color=col, lw=lw, zorder=4)
    for k,(x,y) in pts.items():
        col = RUST if k in ("right_elbow","right_wrist") else TEAL
        ax.scatter([x],[y], s=48, facecolor="white", edgecolor=col, linewidth=2.0, zorder=5)
    ax.text(0.02,0.94,"IMG_2092 / %.2f s" % t, transform=ax.transAxes, fontsize=9.5, color="white",
            bbox=dict(facecolor=TEAL, edgecolor="none", pad=3))
    fig.tight_layout(pad=0.1)
    fig.savefig(OUT/"skeleton_frame.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

def norm_diagram():
    fig, axes = plt.subplots(1,2,figsize=(9.2,3.7),dpi=220)
    for ax in axes: ax.set_xlim(0,10); ax.set_ylim(0,7); ax.axis("off")
    def body(ax,cx,cy,s,col=TEAL):
        P={"head":(cx,cy+2.0*s),"sh":(cx,cy+1.1*s),"hip":(cx,cy-0.2*s),
           "le":(cx-0.55*s,cy+0.3*s),"re":(cx+0.55*s,cy+0.3*s),
           "lk":(cx-0.28*s,cy-1.5*s),"rk":(cx+0.28*s,cy-1.5*s)}
        for a,b in (("head","sh"),("sh","hip"),("sh","le"),("sh","re"),("hip","lk"),("hip","rk")):
            ax.plot([P[a][0],P[b][0]],[P[a][1],P[b][1]],color=col,lw=2.4)
        for p in P.values(): ax.scatter([p[0]],[p[1]],s=22,color=col,zorder=4)
        return P
    ax=axes[0]
    body(ax,2.7,3.2,1.05); body(ax,7.0,3.2,0.62,TEAL2)
    ax.text(2.7,0.55,"近い",ha="center",fontsize=9.5,color=TEAL)
    ax.text(7.0,0.55,"遠い",ha="center",fontsize=9.5,color=TEAL2)
    ax.text(0.2,6.3,"Before：画素座標",fontsize=13,fontweight="bold",color=INK)
    ax=axes[1]
    P1=body(ax,3.0,3.2,1.0); P2=body(ax,7.2,3.2,1.0,TEAL2)
    for P in (P1,P2):
        c=((P["sh"][0]+P["hip"][0])/2,(P["sh"][1]+P["hip"][1])/2)
        ax.scatter([c[0]],[c[1]],s=95,facecolor=GOLD,edgecolor="white",linewidth=2,zorder=6)
        ax.annotate("",xy=(P["sh"][0],P["sh"][1]),xytext=(P["hip"][0],P["hip"][1]),
                    arrowprops=dict(arrowstyle="<->",color=GOLD,lw=1.4))
    ax.text(0.2,6.3,"After：身体相対座標",fontsize=13,fontweight="bold",color=INK)
    ax.text(3.0,0.55,"原点 center / 尺度 torso",ha="center",fontsize=9,color=GOLD)
    ax.text(7.2,0.55,"同じ座標系",ha="center",fontsize=9,color=GOLD)
    fig.tight_layout()
    fig.savefig(OUT/"norm_diagram.png",bbox_inches="tight",pad_inches=0.03)
    plt.close(fig)

def interp_smooth():
    rows=read_rows(ROOT/"analysis_outputs/raw_keypoints.csv")
    rows=[r for r in rows if 250<=int(r["frame_idx"])<=480]
    t=np.array([(int(r["frame_idx"])-1)/60 for r in rows])
    raw=np.array([num(r,"right_wrist_x") if r["right_wrist_valid"]=="1" else np.nan for r in rows])
    v=raw.copy(); n=len(v); i=0
    while i<n:
        if np.isfinite(v[i]): i+=1; continue
        s=i
        while i<n and not np.isfinite(v[i]): i+=1
        e=i
        if e-s<=5 and s>0 and e<n and np.isfinite(v[s-1]) and np.isfinite(v[e]):
            v[s:e]=np.linspace(v[s-1],v[e],e-s+2)[1:-1]
    sm=v.copy(); i=0
    while i<n:
        if not np.isfinite(sm[i]): i+=1; continue
        s=i
        while i<n and np.isfinite(sm[i]): i+=1
        seg=sm[s:i]
        if len(seg)>=13: sm[s:i]=savgol_filter(seg,13,2)
    fig,ax=plt.subplots(figsize=(9.2,4.0),dpi=220)
    ax.scatter(t,raw,s=16,color="#A9B8B6",label="raw（欠損は NaN）",zorder=2)
    ax.plot(t,v,color=TEAL2,lw=1.4,label="補間（≤5 frame）",zorder=3)
    ax.plot(t,sm,color=TEAL,lw=2.6,label="Savitzky–Golay（13, 2）",zorder=4)
    ax.set_xlabel("時間 [s]（IMG_2092・右手首 X）",fontsize=10)
    ax.set_ylabel("x [px]",fontsize=10)
    ax.grid(color="#E5EEEC",lw=0.8)
    for s in ("top","right"): ax.spines[s].set_visible(False)
    ax.legend(frameon=False,fontsize=9.5,ncol=3,loc="upper center",bbox_to_anchor=(0.5,1.13))
    fig.tight_layout()
    fig.savefig(OUT/"interp_smooth.png",bbox_inches="tight",pad_inches=0.03)
    plt.close(fig)

def com_figure():
    rows=read_rows(ROOT/"analysis_outputs/raw_keypoints.csv")
    target=min(rows,key=lambda r:abs(int(r["frame_idx"])-400))
    t=(int(target["frame_idx"])-1)/60
    subprocess.run(["/opt/homebrew/bin/ffmpeg","-nostdin","-v","error","-ss",f"{t:.3f}",
                    "-i",str(ROOT/"video_samples/IMG_2092.MOV"),"-frames:v","1","-y","/tmp/render/frame_com.png"],check=True)
    img=cv2.cvtColor(cv2.imread("/tmp/render/frame_com.png"),cv2.COLOR_BGR2RGB)
    pick=[r for r in rows if 500<=int(r["frame_idx"])<=830 and r["center_valid"]=="1"]
    tt=np.array([(int(r["frame_idx"])-1)/60 for r in pick])
    xs=np.array([num(r,"center_x") for r in pick]); ys=np.array([num(r,"center_y") for r in pick])
    fig=plt.figure(figsize=(9.0,4.4),dpi=220)
    gs=fig.add_gridspec(2,2,width_ratios=[1.15,1],wspace=0.28,hspace=0.18)
    ax=fig.add_subplot(gs[:,0]); ax.imshow(img); ax.set_xlim(650,1700); ax.set_ylim(980,150); ax.axis("off")
    ax.scatter([num(target,"center_x")],[num(target,"center_y")],s=110,facecolor=GOLD,edgecolor="white",linewidth=2.2,zorder=6)
    ax.annotate("重心",xy=(num(target,"center_x"),num(target,"center_y")),
                xytext=(num(target,"center_x")+130,num(target,"center_y")-90),color=GOLD,
                fontsize=10,fontweight="bold",arrowprops=dict(arrowstyle="->",color=GOLD,lw=1.4))
    for i,(key,lab) in enumerate((("center_x","X [px]"),("center_y","Y [px]"))):
        ax2=fig.add_subplot(gs[i,1])
        vals=xs if key=="center_x" else ys
        ax2.plot(tt,vals,color=GOLD if key=="center_x" else TEAL,lw=1.8)
        ax2.set_ylabel(lab,fontsize=9)
        ax2.grid(color="#E5EEEC",lw=0.7)
        for sp in ("top","right"): ax2.spines[sp].set_visible(False)
        if i==1: ax2.set_xlabel("時間 [s]",fontsize=9)
        else: ax2.set_xticklabels([])
    fig.tight_layout()
    fig.savefig(OUT/"com_traj.png",bbox_inches="tight",pad_inches=0.03); plt.close(fig)

def angle_def():
    fig,axes=plt.subplots(1,2,figsize=(8.8,3.4),dpi=220)
    for ax in axes:
        ax.set_xlim(0,10); ax.set_ylim(0,6); ax.axis("off"); ax.set_aspect("equal")
    ax=axes[0]
    A=np.array([2.0,1.2]); B=np.array([5.0,2.0]); C=np.array([6.8,4.6])
    ax.plot([A[0],B[0]],[A[1],B[1]],color=TEAL,lw=3)
    ax.plot([B[0],C[0]],[B[1],C[1]],color=TEAL,lw=3)
    ax.scatter([A[0],B[0],C[0]],[A[1],B[1],C[1]],s=40,color=TEAL,zorder=4)
    ax.text(B[0]-0.2,B[1]-0.7,"肘",fontsize=11,color=TEAL)
    ax.text(A[0]-0.1,A[1]-0.6,"肩",fontsize=11,color=TEAL)
    ax.text(C[0]+0.15,C[1],"手首",fontsize=11,color=TEAL)
    ax.add_patch(Arc(B,1.4,1.4,theta1=30,theta2=100,color=RUST,lw=2))
    ax.text(B[0]+0.6,B[1]+0.6,"θ",fontsize=13,color=RUST)
    ax.set_title("肘角（肩–肘–手首）",fontsize=12,color=INK)
    ax=axes[1]
    A=np.array([2.2,5.0]); B=np.array([4.8,3.2]); C=np.array([7.6,2.0])
    ax.plot([A[0],B[0]],[A[1],B[1]],color=TEAL,lw=3)
    ax.plot([B[0],C[0]],[B[1],C[1]],color=TEAL,lw=3)
    ax.scatter([A[0],B[0],C[0]],[A[1],B[1],C[1]],s=40,color=TEAL,zorder=4)
    ax.text(B[0]-0.2,B[1]+0.4,"膝",fontsize=11,color=TEAL)
    ax.text(A[0]-0.1,A[1]+0.2,"股",fontsize=11,color=TEAL)
    ax.text(C[0]+0.1,C[1]-0.1,"足首",fontsize=11,color=TEAL)
    ax.add_patch(Arc(B,1.5,1.5,theta1=215,theta2=300,color=RUST,lw=2))
    ax.text(B[0]+0.5,B[1]-0.8,"θ",fontsize=13,color=RUST)
    ax.set_title("膝角（股–膝–足首）",fontsize=12,color=INK)
    fig.text(0.5,0.02,r"$\theta=\arccos\left(\frac{(A-B)\cdot(C-B)}{\|A-B\|\,\|C-B\|}\right)$",ha="center",fontsize=13,color=INK)
    fig.tight_layout(rect=(0,0.08,1,1))
    fig.savefig(OUT/"angle_def.png",bbox_inches="tight",pad_inches=0.03); plt.close(fig)

def timing():
    labels=["YOLO 追跡","対象選択","MediaPipe","描画"]
    avg=[26.59,0.01,47.92,0.14]; p95=[26.24,0.01,49.37,0.26]
    fig,ax=plt.subplots(figsize=(8.8,3.6),dpi=220)
    y=np.arange(len(labels))
    ax.barh(y,avg,height=0.5,color=[TEAL,TEAL2,GOLD,TEAL2],label="平均")
    ax.scatter(p95,y,marker="|",s=180,color=INK,label="p95",zorder=4)
    for i,(a,p) in enumerate(zip(avg,p95)):
        ax.text(a+1.0,i,f"{a:.2f} ms (p95 {p:.2f})",va="center",fontsize=10,color=INK)
    ax.set_yticks(y,labels,fontsize=11); ax.invert_yaxis(); ax.set_xlim(0,62)
    ax.set_xlabel("1 フレームあたりの処理時間 [ms]",fontsize=10)
    ax.grid(axis="x",color="#E5EEEC",lw=0.8)
    for s in ("top","right","left"): ax.spines[s].set_visible(False)
    ax.tick_params(axis="y",length=0)
    ax.legend(frameon=False,fontsize=9.5,loc="lower right")
    fig.tight_layout(); fig.savefig(OUT/"timing.png",bbox_inches="tight",pad_inches=0.03); plt.close(fig)

def _calib_pairs():
    A=json.load(open('/tmp/board_1754_b.json'))['frames']
    B=json.load(open('/tmp/board_2094_b.json'))['frames']
    bt=[r['time'] for r in B]; off=-12.693; pairs=[]
    import bisect
    for r in A:
        exp=r['time']-off; i=bisect.bisect_left(bt,exp)
        cand=[j for j in (i-1,i) if 0<=j<len(B)]
        if not cand: continue
        j=min(cand,key=lambda j:abs(bt[j]-exp))
        if abs(bt[j]-exp)>0.09: continue
        common=sorted(set(r['ids'])&set(B[j]['ids']))
        if len(common)>=6: pairs.append((r,B[j],common))
    return A,B,pairs

def calib_stats():
    A,B,pairs=_calib_pairs()
    fig,axes=plt.subplots(1,2,figsize=(9.4,3.7),dpi=220,gridspec_kw={"width_ratios":[1.35,1]})
    ax=axes[0]
    ts=[p[0]['time'] for p in pairs]; cs=[len(p[2]) for p in pairs]
    ax.vlines(ts,0,cs,color=TEAL,lw=1.0,alpha=0.5)
    ax.scatter(ts,cs,s=22,color=TEAL,zorder=3)
    ax.axhline(6,color=RUST,lw=1.1,ls="--")
    ax.text(39.5,6.6,"必要 6 点",color=RUST,fontsize=8.5,ha="right")
    ax.set_xlim(-1,41); ax.set_ylim(0,23)
    ax.set_xlabel("iPad 側の時刻 [s]",fontsize=10)
    ax.set_ylabel("同時刻の共通角点",fontsize=10)
    ax.set_title("共通角点は 2 区間だけ",fontsize=11.5,color=INK,loc="left")
    ax.grid(color="#E5EEEC",lw=0.8)
    for sp in ("top","right"): ax.spines[sp].set_visible(False)
    ax.annotate("0–1.7 s",xy=(0.9,15),xytext=(4.0,20),fontsize=8.8,color=GRAY,
                arrowprops=dict(arrowstyle="-",color=GRAY,lw=0.7))
    ax.annotate("11.4–12.7 s",xy=(12.0,19),xytext=(17.0,21.5),fontsize=8.8,color=GRAY,
                arrowprops=dict(arrowstyle="-",color=GRAY,lw=0.7))
    # normals: deviation from each camera's mean
    ax=axes[1]
    board=cv2.aruco.CharucoBoard((5,7),0.030,0.022,cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    obj=board.getChessboardCorners(); K=np.array([[1100,0,960],[0,1100,540],[0,0,1]],float)
    for idx,col,lab in ((0,TEAL,"iPad"),(1,RUST,"iPhone")):
        ns=[]
        for p in pairs:
            r=p[idx]; ids=p[2]
            ip=np.array([r['corners'][str(i)] for i in ids],np.float32).reshape(-1,1,2)
            op=obj[ids].reshape(-1,1,3).astype(np.float32)
            ok,rv,tv=cv2.solvePnP(op,ip,K,None,flags=cv2.SOLVEPNP_IPPE)
            ns.append(cv2.Rodrigues(rv)[0][:,2])
        ns=np.array(ns); mean=ns.mean(0); mean/=np.linalg.norm(mean)
        ang=np.degrees(np.arccos(np.clip(ns@mean,-1,1)))
        keep=ang<30; drop=~keep
        ax.plot(np.arange(1,len(ang)+1)[keep],ang[keep],"-o",ms=3.5,color=col,lw=1.3,label=lab)
        if drop.any():
            ax.annotate("1 点は推定失敗",xy=(np.arange(1,len(ang)+1)[drop][0],20),xytext=(9,20),
                        fontsize=8,color=GRAY,arrowprops=dict(arrowstyle="-",color=GRAY,lw=0.6))
        print(lab,"max dev",round(ang[keep].max(),1),"mean",round(ang[keep].mean(),1))
    ax.set_ylim(0,22); ax.set_xlabel("同時観測の番号",fontsize=10)
    ax.set_ylabel("平均法線からの角度 [deg]",fontsize=10)
    ax.set_title("ボード姿勢のばらつき",fontsize=11.5,color=INK,loc="left")
    ax.legend(frameon=False,fontsize=8.5,loc="upper left")
    ax.grid(color="#E5EEEC",lw=0.8)
    for sp in ("top","right"): ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT/"calib_stats.png",bbox_inches="tight",pad_inches=0.03); plt.close(fig)

def calib_pair_img():
    board=cv2.aruco.CharucoBoard((5,7),0.030,0.022,cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    A=json.load(open('/tmp/board_1754_b.json'))['frames']; B=json.load(open('/tmp/board_2094_b.json'))['frames']
    ra=min(A,key=lambda r:abs(r['time']-12.18)); rb=min(B,key=lambda r:abs(r['time']-25.17))
    common=set(ra['ids'])&set(rb['ids'])
    frames=[]
    for vid,t in (("1754",12.18),("2094",25.17)):
        subprocess.run(["/opt/homebrew/bin/ffmpeg","-nostdin","-v","error","-ss",f"{t:.3f}",
                        "-i",str(ROOT/f"input/IMG_{vid}.MOV"),"-frames:v","1","-y",f"/tmp/render/p_{vid}.png"],check=True)
        frames.append(cv2.cvtColor(cv2.imread(f"/tmp/render/p_{vid}.png"),cv2.COLOR_BGR2RGB))
    fig,axes=plt.subplots(1,2,figsize=(9.2,4.0),dpi=220)
    for ax,img,row,title in ((axes[0],frames[0],ra,"iPad（IMG_1754）"),(axes[1],frames[1],rb,"iPhone 4K（IMG_2094）")):
        ax.imshow(img); ax.axis("off")
        for cid,(x,y) in row["corners"].items():
            c=int(cid); col=RUST if c in common else "#A9B8B6"
            ax.scatter([x],[y],s=22,facecolor="none",edgecolor=col,linewidth=1.5,zorder=5)
        xs=[p[0] for p in row["corners"].values()]; ys=[p[1] for p in row["corners"].values()]
        pad=40
        ax.set_xlim(min(xs)-pad,max(xs)+pad); ax.set_ylim(max(ys)+pad,min(ys)-pad)
        ax.set_title(f"{title}：{len(row['ids'])} 点",fontsize=10.5,color=INK,loc="left")
    fig.text(0.5,0.01,f"同時刻の共通角点 = {len(common)} 点（オレンジ）",ha="center",fontsize=10,color=RUST)
    fig.tight_layout(rect=(0,0.04,1,1))
    fig.savefig(OUT/"calib_pair.png",bbox_inches="tight",pad_inches=0.03); plt.close(fig)

def calib_geometry():
    fig,ax=plt.subplots(figsize=(6.6,4.4),dpi=220)
    ax.set_xlim(0,10); ax.set_ylim(0,7); ax.set_aspect("equal"); ax.axis("off")
    def cam(x,y,rot,label):
        ax.add_patch(Rectangle((x-0.28,y-0.18),0.56,0.36,angle=rot,facecolor=TEAL,edgecolor="white",lw=1,zorder=5))
        ax.text(x,y+0.45,label,ha="center",fontsize=9,color=TEAL)
    cam(1.2,1.0,0,"Camera 1"); cam(1.2,5.8,0,"Camera 2")
    ax.plot([1.5,8.2],[1.0,3.4],color=TEAL,lw=1,alpha=0.5)
    ax.plot([1.5,8.2],[5.8,3.4],color=TEAL,lw=1,alpha=0.5)
    ax.scatter([8.2],[3.4],s=50,color=INK,zorder=5); ax.text(8.35,3.5,"対象",fontsize=9)
    # board at 45 deg (visible to both)
    ax.plot([5.9,5.9],[2.0,4.4],color=RUST,lw=3)
    ax.text(6.05,4.55,"45°：両方に見える",fontsize=9,color=RUST)
    # board facing camera1 (edge-on to camera2)
    ax.plot([5.0,7.0],[5.0,5.0],color=GRAY,lw=3)
    ax.text(5.0,5.25,"正面：Camera 2 には Edge-on",fontsize=9,color=GRAY)
    ax.annotate("",xy=(1.6,4.2),xytext=(1.6,2.6),arrowprops=dict(arrowstyle="<->",color=GRAY,lw=1))
    ax.text(1.75,3.4,"約 90°",fontsize=9,color=GRAY,va="center")
    ax.text(0.2,6.6,"2 台が直交に近いと、共通して見える姿勢が限られる",fontsize=10.5,color=INK)
    fig.tight_layout(); fig.savefig(OUT/"calib_geometry.png",bbox_inches="tight",pad_inches=0.03); plt.close(fig)

if __name__=="__main__":
    skeleton_frame(); norm_diagram(); interp_smooth(); com_figure(); angle_def(); timing()
    calib_stats(); calib_pair_img(); calib_geometry()
    print("done")

def setup_simple():
    fig, ax = plt.subplots(figsize=(8.2, 4.3), dpi=240)
    ax.set_xlim(0, 10); ax.set_ylim(0, 5.4)
    ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Rectangle((3.95, 1.55), 3.5, 1.6, facecolor="#F2F7F6", edgecolor=TEAL, lw=1.6))
    ax.plot([5.7, 5.7], [1.55, 3.15], color=TEAL, lw=2.4)
    ax.text(5.7, 3.28, "ネット", ha="center", va="bottom", fontsize=12, color=TEAL)
    ax.text(5.7, 1.25, "競技面 2.74 × 1.525 m", ha="center", va="top", fontsize=12, color=GRAY)
    ax.add_patch(Rectangle((1.3, 0.95), 0.55, 0.34, facecolor=TEAL, edgecolor="none"))
    ax.add_patch(Rectangle((1.3, 3.85), 0.55, 0.34, facecolor=TEAL, edgecolor="none"))
    ax.plot([1.85, 5.7], [1.12, 2.25], color=TEAL2, lw=1.0, ls="--")
    ax.plot([1.85, 5.7], [4.02, 2.45], color=TEAL2, lw=1.0, ls="--")
    ax.text(1.25, 0.62, "iPad（後方）  4K / 60 fps", fontsize=12, color=TEAL, va="top")
    ax.text(1.25, 4.5, "iPhone（側方）  1080p / 60 fps", fontsize=12, color=TEAL, va="bottom")
    ax.annotate("", xy=(0.9, 1.12), xytext=(0.9, 4.02),
                arrowprops=dict(arrowstyle="<->", color=GRAY, lw=1.0))
    ax.text(0.72, 2.55, "≈ 3.0 m", rotation=90, ha="center", va="center", fontsize=11.5, color=GRAY)
    ax.text(2.75, 2.55, "約 90°", fontsize=11.5, color=GRAY)
    ax.scatter([6.25], [2.35], s=55, color=INK, zorder=5)
    ax.text(6.45, 2.42, "選手", fontsize=11.5, color=INK, va="center")
    fig.tight_layout(pad=0.1)
    fig.savefig(OUT / "setup_simple.png", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
