"""挥拍级 SOM：从场次的时间戳骨架缓存生成可审查的探索性地图。"""
import argparse
import csv
import json
import re
from importlib.metadata import version
from pathlib import Path

import numpy as np
from minisom import MiniSom
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.stats import rankdata

if __package__:
    from .feedback_analysis import DEFAULT_CONFIG, ROOT, analyse, xy
else:
    from feedback_analysis import DEFAULT_CONFIG, ROOT, analyse, xy

FEATURES = ('mean_speed', 'peak_speed', 't_forward', 't_total', 'elbow_T3',
            'knee_T3', 'lean_T3', 'pelvis_x_range', 'pelvis_y_range', 'wrist_path')
LABELS = ('峰前平均腕速', '峰值腕速', '峰前时长', '分析区间时长', '峰时肘角',
          '峰时膝角', '峰时躯干倾角', '骨盆水平幅度', '骨盆垂直幅度', '手腕路径长')
UNITS = ('躯干长/秒', '躯干长/秒', '秒', '秒', '度', '度', '度', '% 躯干长', '% 躯干长', '躯干长')


def write_table(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def quality(info, stroke, masks):
    a, p, b = (stroke[k] for k in ('T1', 'T3', 'T4'))
    t, speed = info['times'], info['speed']
    flags = []
    if not (speed[a] < .2*speed[p] and speed[b] < .2*speed[p]):
        flags.append('速度边界不全')
    if np.max(np.diff(t[a:b+1])) > .05:
        flags.append('时间戳缺口')
    for name, mask in masks.items():
        valid = mask[a:b+1]
        minimum = .85 if name.endswith(('knee', 'ankle')) else .90
        starts, ends = np.flatnonzero(np.diff(np.r_[True, valid, True])).reshape(-1, 2).T
        gaps = (ends-starts) / info['fps']
        if not mask[p] or valid.mean() < minimum or np.any(gaps > .0501):
            flags.append(name)
    return flags


def extract_rows(cfg, base):
    records, videos = [], set()
    for pid, player in cfg['players'].items():
        if not re.fullmatch(r'[A-Za-z0-9_-]+', pid):
            raise ValueError('参与者编号不合法')
        hand = player['hand']
        for block, spec in enumerate(player['blocks'], 1):
            label = f'{pid}_B{block:02d}'
            folder = base / 'pose_final' / label
            meta = json.loads((folder/'sampling.json').read_text())
            video = (ROOT / cfg['video_dir'] / spec['video']).resolve()
            if video in videos or (ROOT/meta['video']).resolve() != video or meta['roi'] != cfg['roi'] or meta['stride'] != 4:
                raise ValueError(f'{label} 原片重复或与缓存不符')
            videos.add(video)
            info = analyse(folder/'raw_keypoints.csv', window=spec['window'], hand=hand)
            rows = info['rows']
            if len(rows) != meta['frames'] or len(rows) != (meta['source_frames']+3)//4 or any(
                    int(r['source_frame_idx']) != 4*k+1 or r['video'] != meta['video'] for k,r in enumerate(rows)):
                raise ValueError(f'{label} 缓存不完整')
            names = [hand+'_'+part for part in ('wrist','elbow','knee','ankle')]
            names += [s+'_'+part for s in ('left','right') for part in ('hip','shoulder')]
            masks = {n: np.isfinite(xy(rows, n)).all(axis=1) for n in names}
            if not info['strokes']:
                raise ValueError(f'{label} 没有动作候选，请复核分析时段')
            for j, s in enumerate(info['strokes'], 1):
                a, p, b = (s[k] for k in ('T1','T3','T4'))
                values = {f: s[f] for f in FEATURES[:-1]}
                values['wrist_path'] = np.linalg.norm(np.diff(info['w'][a:b+1], axis=0), axis=1).sum()/info['torso']
                flags = quality(info, s, masks)
                if not np.isfinite(list(values.values())).all():
                    flags.append('非有限值')
                records.append(dict(pid=pid, block=block, candidate=j, video=video.name,
                    peak_frame=int(rows[p]['source_frame_idx']), peak_s=info['times'][p],
                    start_s=info['times'][a], end_s=info['times'][b], qc=';'.join(flags) or '通过',
                    decision='pending', **values))
    return records


def apply_review(records, review=None, confirmed_only=False):
    def key(r):
        return r['pid'], int(r['block']), r['video'], int(r['peak_frame'])
    indexed = {key(r): r for r in records}
    seen = set()
    if review:
        with review.open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                k = key(row)
                if k not in indexed or k in seen or row['decision'] not in ('pending','keep','drop'):
                    raise ValueError(f'复核行不匹配、重复或标记无效：{k}')
                seen.add(k)
                indexed[k]['decision'] = row['decision']
    for r in records:
        r['included'] = int(r['qc']=='通过' and r['decision'] in (('keep',) if confirmed_only else ('keep','pending')))
    return [r for r in records if r['included']]


def standardize(x):
    mu, sd = x.mean(0), x.std(0)
    if not np.isfinite(x).all() or (sd < 1e-10).any():
        raise ValueError('特征含缺失或常量，无法标准化')
    return (x-mu)/sd, mu, sd


def fit(z, size, seed, steps):
    net = MiniSom(size, size, z.shape[1], sigma=2., learning_rate=.5,
                  topology='hexagonal', neighborhood_function='gaussian', random_seed=seed)
    net.pca_weights_init(z)
    net.train_random(z, steps)
    w = net.get_weights().reshape(size*size, -1)
    coords = np.column_stack([v.ravel() for v in net.get_euclidean_coordinates()])
    dist = cdist(z, w)
    first, second = np.argsort(dist, axis=1)[:, :2].T
    qe = dist[np.arange(len(z)), first].mean()
    te = 1 - np.isclose(np.linalg.norm(coords[first]-coords[second], axis=1), 1).mean()
    empty = 1 - len(np.unique(first))/len(w)
    return dict(size=size, seed=seed, qe=qe, te=te, empty=empty), first, w, coords


def stability(assignments, coords):
    # 每对挥拍的最佳匹配单元间直线距离；秩相关不依赖地图旋转或镜像。
    d = np.stack([pdist(coords[bmu]) for bmu in assignments])
    ranks = rankdata(d, axis=1)
    if (ranks.std(axis=1)==0).any():
        raise ValueError('地图坍缩，不能评估稳定性')
    r = np.corrcoef(ranks)
    return (r.sum(axis=1)-1)/(len(r)-1)


def compare(z, sizes, seeds, steps, primary):
    runs, summary, chosen = [], [], None
    for size in sizes:
        models = [fit(z, size, seed, steps) for seed in seeds]
        scores = stability([m[1] for m in models], models[0][3])
        for model, rho in zip(models, scores):
            model[0]['stability'] = rho
            runs.append(model[0])
        typical = models[int(np.argmax(scores))]
        if size == primary:
            chosen = typical
        row = dict(size=size, representative_seed=typical[0]['seed'])
        for key in ('qe','te','empty','stability'):
            values = [m[0][key] for m in models]
            row[key] = np.mean(values)
            row[key+'_sd'] = np.std(values, ddof=1)
        summary.append(row)
        print(f"{size}×{size}：QE {row['qe']:.3f}，TE {row['te']:.3f}，空单元 {row['empty']:.1%}，稳定性 {row['stability']:.3f}", flush=True)
    return runs, summary, chosen


def group_distances(z, pids):
    labels = np.unique(pids)
    d = squareform(pdist(z))
    results = []
    for a in labels:
        for b in labels:
            sub = d[np.ix_(pids==a, pids==b)]
            distances = sub[np.triu_indices(len(sub),1)] if a == b else sub.ravel()
            results.append(dict(pid_a=a, pid_b=b, mean_distance=distances.mean() if len(distances) else '',
                                pairs=len(distances)))
    return results


def run(args):
    cfg = json.loads(args.config.read_text(encoding='utf-8-sig'))
    records = extract_rows(cfg, args.config.parent)
    kept = apply_review(records, args.review, args.confirmed_only)
    out = args.outdir
    if out.exists() and any(out.iterdir()):
        raise ValueError('请用新输出目录，保留已有的复核记录')
    out.mkdir(exist_ok=True, parents=True)
    write_table(out/'review.csv', [{k:r[k] for k in ('pid','block','candidate','video','peak_frame','peak_s','start_s','end_s','qc','decision')} for r in records])
    x = np.array([[r[k] for k in FEATURES] for r in kept], dtype=float)
    pids = np.array([r['pid'] for r in kept])
    labels, counts = np.unique(pids, return_counts=True)
    if len(labels)<2 or min(counts)<2:
        raise ValueError('至少需要两位参与者各两次合格动作；复核表已导出')
    z, mu, sd = standardize(x)
    print(f'输入 {len(records)} 个腕速峰候选，纳入 {len(z)}，参与者 {len(labels)} 人', flush=True)
    seeds = range(args.seed, args.seed+args.repeats)
    runs, summary, model = compare(z, args.sizes, seeds, args.steps, args.primary)
    metrics, bmu, w, coords = model
    adjacency = np.isclose(cdist(coords, coords), 1.)
    u = (cdist(w,w)*adjacency).sum(1)/adjacency.sum(1)
    for row in records:
        row.update(bmu_x='', bmu_y='', error='')
    for row, node, error in zip(kept, bmu, np.linalg.norm(z-w[bmu],axis=1)):
        row.update(bmu_x=node//args.primary, bmu_y=node%args.primary, error=error)
    write_table(out/'strokes.csv', records)
    write_table(out/'training_runs.csv', runs)
    write_table(out/'map_sizes.csv', summary)
    write_table(out/'distances.csv', group_distances(z,pids))
    # 分组结果沿用全局标准化参数，保留两组之间的尺度差。
    blocks = np.array([r['block'] for r in kept])
    by_block = []
    for block in np.unique(blocks):
        mask = blocks == block
        by_block.extend(dict(block=block, **row) for row in group_distances(z[mask], pids[mask]))
    write_table(out/'distances_by_block.csv', by_block)
    write_table(out/'features.csv', [dict(feature=f, label=name, unit=unit, mean=m, sd=s)
        for f,name,unit,m,s in zip(FEATURES,LABELS,UNITS,mu,sd)])
    write_table(out/'correlation.csv', [dict(feature=k, **dict(zip(FEATURES, row))) for k,row in zip(FEATURES,np.corrcoef(x.T))])
    counts_by_node = np.stack([np.bincount(bmu[pids==pid], minlength=len(w)) for pid in labels],axis=1)
    write_table(out/'nodes.csv', [dict(bmu_x=n//args.primary,bmu_y=n%args.primary,u=u[n],hits=c.sum(),
        **dict(zip(labels,c)),**dict(zip(FEATURES,w[n]*sd+mu))) for n,c in enumerate(counts_by_node)])
    np.savez_compressed(out/'model.npz', weights=w, coords=coords, features=FEATURES, mean=mu, sd=sd,
                        z=z, bmu=bmu, pids=pids, u=u, counts=counts_by_node, labels=labels)
    # 辅助分析：移除与峰速、总时长高度相关的峰前均速与峰前时长。
    reduced = np.delete(z,[0,2],axis=1)
    write_table(out/'distances_8d.csv',group_distances(reduced,pids))
    base_d = pdist(coords[bmu])
    alt = []
    for seed in seeds:
        _, other, _, _ = fit(reduced, args.primary, seed, args.steps)
        alt.append(np.corrcoef(rankdata(base_d),rankdata(pdist(coords[other])))[0,1])
    # 可选：去掉某位参与者后重新拟合标准化及 SOM，只比较共同样本。
    sensitivity = {'reduced_8d_rho_median':float(np.median(alt))}
    if args.omit_check:
        mask = pids != args.omit_check
        if mask.all() or len(set(pids[mask])) < 2:
            raise ValueError('--omit-check 需为已有参与者，且移除后至少剩两人')
        partial, _, _ = standardize(x[mask])
        before = rankdata(pdist(coords[bmu[mask]]))
        scores = []
        for seed in seeds:
            _, other, _, _ = fit(partial, args.primary, seed, args.steps)
            scores.append(np.corrcoef(before,rankdata(pdist(coords[other])))[0,1])
        sensitivity.update(omitted=args.omit_check, omit_rho_median=float(np.median(scores)))
    result = dict(date=cfg['date'], candidates=len(records), used=len(kept), participants=dict(zip(labels,counts.tolist())),
                  minisom=version('minisom'), steps=args.steps, seeds=list(seeds), sizes=args.sizes, primary=metrics,
                  sensitivity=sensitivity, confirmed_only=args.confirmed_only, config=cfg)
    (out/'run.json').write_text(json.dumps(result, ensure_ascii=False,indent=2),encoding='utf-8')
    print(metrics,sensitivity,flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--outdir',type=Path,default=ROOT/'analysis_outputs/stroke_som_20261211')
    parser.add_argument('--sizes',nargs='+',type=int,default=[4,5,6,8,10])
    parser.add_argument('--primary',type=int,default=8)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--repeats',type=int,default=30)
    parser.add_argument('--steps',type=int,default=10000)
    parser.add_argument('--review',type=Path,help='从 review.csv 读取 keep / drop / pending')
    parser.add_argument('--confirmed-only',action='store_true',help='只纳入人工标记 keep 的合格候选')
    parser.add_argument('--omit-check',help='另做移除指定参与者的敏感性检查')
    args=parser.parse_args()
    if args.primary not in args.sizes or min(args.sizes)<2 or args.repeats<2 or args.steps<1:
        parser.error('主图需在候选地图中；边长和重复次数至少为 2，更新次数为正')
    if args.confirmed_only and not args.review:
        parser.error('--confirmed-only 需要 --review')
    try:
        out = run(args)
        if __package__:
            from .stroke_som_plots import render
        else:
            from stroke_som_plots import render
        render(out)
    except (KeyError, ValueError, OSError) as e:
        parser.error(str(e))


if __name__ == '__main__':
    main()
