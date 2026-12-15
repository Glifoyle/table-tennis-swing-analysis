"""从已保存的 SOM 权重和命中记录重绘一次性分析图。"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager, colors, patches
import numpy as np

INK = '#132F47'
SUB = '#486377'
PALETTE = ['#1767A6', '#CC5926', '#018674', '#8255AE', '#BC3870']


def style():
    fonts = [Path('/System/Library/Fonts/STHeiti Medium.ttc'),
             Path.home()/'Library/Fonts/NotoSansSC[wght].ttf']
    for file in fonts:
        if file.exists():
            font_manager.fontManager.addfont(str(file))
            family = font_manager.FontProperties(fname=str(file)).get_name()
            break
    else:
        family = 'Noto Sans CJK SC'
    plt.rcParams.update({'font.family': ['DejaVu Sans', family], 'text.color': INK,
                         'axes.unicode_minus': False, 'axes.labelcolor': SUB,
                         'xtick.color': SUB, 'ytick.color': SUB})


def paint(ax, coords, fills):
    for pos, fill in zip(coords, fills):
        ax.add_patch(patches.RegularPolygon(pos, 6, radius=.566, facecolor=fill,
                                           edgecolor='white', linewidth=.8))
    ax.set(xlim=(coords[:,0].min()-.58,coords[:,0].max()+.58),
           ylim=(coords[:,1].min()-.62,coords[:,1].max()+.62))
    ax.set_aspect('equal'); ax.axis('off')


def put(fig, x, y, label, size=12, color=INK, **kwargs):
    fig.text(x,y,label,fontsize=size,color=color,va='center',**kwargs)


def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def render(out):
    style()
    run = json.loads((out/'run.json').read_text())
    d = np.load(out/'model.npz')
    coords, labels, counts = d['coords'], d['labels'], d['counts']
    size = run['primary']['size']
    colors_pid = PALETTE if len(labels)<=5 else plt.cm.tab20(np.linspace(0,1,len(labels)))
    fig=plt.figure(figsize=(15,9.4), facecolor='white')
    put(fig,.045,.945,'挥拍级 SOM   /   动作分布与个体差异',24)
    put(fig,.045,.889,f"{run['date']}   ·   {len(labels)} 人   /   {run['used']} 个动作候选   /   10 项标准化特征   /   {size} × {size} 六边形地图",13,SUB)
    put(fig,.045,.813,'01   每格有哪些人的挥拍？',16)
    put(fig,.389,.813,'02   邻近格子的动作差异',16)
    put(fig,.704,.813,'03   每个人的动作有多集中？',16)
    a=fig.add_axes([.04,.348,.315,.42]);paint(a,coords,['#EAF0F4']*len(coords))
    for pos,c in zip(coords,counts):
        total=c.sum()
        if not total: continue
        angle=90
        for j in np.flatnonzero(c):
            stop=angle+360*c[j]/total
            a.add_patch(patches.Wedge(pos,.425,angle,stop,facecolor=colors_pid[j]))
            angle=stop
        a.text(*pos,str(total),ha='center',va='center',fontsize=10,color='white',weight='bold')
    for j,lab in enumerate(labels):
        x=.048+j*(.32/len(labels))
        put(fig,x,.30,lab,11,colors_pid[j],weight='bold')
        put(fig,x,.272,f'{counts[:,j].sum()} 次',10,SUB)
    put(fig,.045,.205,'每个数字是落入该格的候选数。分色圆表示多人',11,SUB)
    put(fig,.045,.174,'共用一格，扇区面积按次数分配；空格未命中。',11,SUB)
    b=fig.add_axes([.383,.348,.301,.42]);u=d['u']
    cm=colors.LinearSegmentedColormap.from_list('ocean',['#E2F3EB','#6BB9B4','#207891','#142B50'])
    norm=colors.Normalize(vmin=0,vmax=u.max())
    paint(b,coords,cm(norm(u)))
    fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cm),cax=fig.add_axes([.406,.305,.25,.015]),orientation='horizontal').outline.set_visible(False)
    put(fig,.389,.205,'U 矩阵：每格与直接邻格的平均权重距离。',11,SUB)
    put(fig,.389,.174,'颜色越深，局部差异越大。位置与左图一一对应。',11,SUB)
    table=rows(out/'distances.csv');mat=np.array([float(v['mean_distance']) for v in table]).reshape(len(labels),-1)
    ax=fig.add_axes([.732,.355,.231,.396]);ax.imshow(mat,cmap=cm,vmin=0,vmax=mat.max())
    ax.set_xticks(range(len(labels)),labels);ax.set_yticks(range(len(labels)),labels)
    ax.xaxis.tick_top();ax.tick_params(length=0,pad=6)
    for j,lab in enumerate(labels):
        for texts in (ax.get_xticklabels(),ax.get_yticklabels()):
            texts[j].set_color(colors_pid[j]);texts[j].set_weight('bold')
    for (r,c),v in np.ndenumerate(mat):
        ax.text(c,r,f'{v:.2f}',ha='center',va='center',color='white' if v>mat.max()*.48 else INK,fontsize=11)
        ax.add_patch(patches.Rectangle((c-.5,r-.5),1,1,fill=False,edgecolor='white',lw=1.7))
    for spine in ax.spines.values(): spine.set_visible(False)
    put(fig,.705,.309,'对角线：同一人不同挥拍之间的平均距离。',11,SUB)
    put(fig,.705,.272,'其余格：两个人的挥拍两两比较的平均距离。',11,SUB)
    put(fig,.705,.205,'距离在标准化的十维输入空间中计算。',11,SUB)
    put(fig,.705,.174,'数值越小，动作特征越接近。',11,SUB)
    fig.add_artist(plt.Line2D([.045,.963],[.126,.126],transform=fig.transFigure,color='#CAD9E0'))
    put(fig,.045,.087,'读取限制   /   按腕速峰对齐，击球时刻与纸面球号需另行核对。地图方向没有技术含义，距离不代表水平高低。',11,SUB)
    put(fig,.045,.051,f"仅用运动学变量训练。编号仅用于训练后着色。主图选用 {len(run['seeds'])} 次训练中与其他结果平均秩相关最高的一次（种子 {run['primary']['seed']}）。",10,SUB)
    fig.savefig(out/'som_overview.png',dpi=175,metadata={'Author':'ClawsGO Science Agent'});plt.close(fig)

    fig=plt.figure(figsize=(15,8.5),facecolor='white')
    put(fig,.04,.938,'十项动作特征在同一张地图上的分布',23)
    put(fig,.04,.875,'位置与总览图相同。每格显示该神经元的标准化权重；蓝色低于样本均值，橙色高于样本均值。',12,SUB)
    cmap=colors.LinearSegmentedColormap.from_list('diverging',['#134D86','#79B5D9','#F4F3EC','#E8A16A','#A53C14'])
    scale=colors.Normalize(-2,2,clip=True)
    for j,f in enumerate(rows(out/'features.csv')):
        x=.033+.191*(j%5); y=.517-.367*(j//5)
        put(fig,x+.004,y+.282,f"{j+1:02d}   {f['label']}",13)
        ax=fig.add_axes([x,y,.17,.244]);paint(ax,coords,cmap(scale(d['weights'][:,j])))
    fig.colorbar(plt.cm.ScalarMappable(norm=scale,cmap=cmap),cax=fig.add_axes([.045,.077,.33,.019]),orientation='horizontal',ticks=[-2,-1,0,1,2],extend='both').outline.set_visible(False)
    put(fig,.415,.087,'统一色阶：标准差单位，超出 ±2 的权重以端点色显示。',11,SUB)
    put(fig,.415,.046,'峰时取手腕速度峰值帧，躯干倾角按画面向右为正。空单元也有模型权重。',11,SUB)
    fig.savefig(out/'som_planes.png',dpi=175,metadata={'Author':'ClawsGO Science Agent'});plt.close(fig)


if __name__=='__main__':
    import sys
    render(Path(sys.argv[1]))
