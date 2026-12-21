#!/usr/bin/env python3
"""Audit stored fit outputs using Eqs. 7 to 12. No GPU fits or simulations.
The reference columns transcribe the frozen manuscript, supplement and run
reports. Only the observed columns are calculated from individual NPZ records.
"""
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
import csv
import hashlib
import json
import math
import re
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACKAGED = (ROOT / 'data/battery1').is_dir()
DATA = ROOT / ('data' if PACKAGED else 'inputs') / 'battery1'
OUT = ROOT / ('reproduced' if PACKAGED else 'out')
MTS = [i/20 for i in range(7)]
SIZES = [(40,75),(40,150),(40,300),(40,600),(20,300),(80,300)]
EXPECTED = dict(battery2=217, rep=113, final=73, canary=50, mixdrift=50,
                anchor=49, diag=16, calib=6)
SCRIPTS = dict(battery2='battery2', rep='mt_replicates', final='final_curve',
               canary='phase_canary', mixdrift='phase_mixdrift', anchor='anchor_test',
               diag='drift_bias_mp', calib='step_calib')
OK, LAST, BAD, NA = '一致','末位舍入差异','不一致','无法从 npz 重算'


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def inventory():
    files = {p.relative_to(DATA).as_posix():digest(p) for p in sorted(DATA.rglob('*')) if p.is_file()}
    counts = Counter(Path(k).suffix for k in files)
    axes = Counter(Path(k).parent.name[4:] for k in files if k.endswith('.npz'))
    assert axes == EXPECTED and counts['.npz']==574, axes
    src = ROOT/'code' if PACKAGED else DATA
    names = sorted(p.name for p in src.glob('*.py') if p.stem not in ('verify_from_npz','make_figures_v3'))
    assert len(names)==11 and counts=={'.npz':574,'.py':11,'.log':12,'.png':7,'.txt':7,'.md':1}
    # The two download-root lists are outside the distribution. These are the
    # recorded results of the source audit, checked again in the source tree.
    origin={'SHA256SUMS':dict(lines=25,hits=[]),'ALL_SHA256.txt':dict(lines=36,hits=[])}
    baseline='BASELINE_battery1_SOURCE_SHA256.txt'
    fingerprint='2fbc2449121604976de05b3bcc7855d536a5479a848f3a066a044e54da25c418'
    rebuilt=''.join(f'{h}  ./{k}\n' for k,h in sorted(files.items())).encode()
    assert hashlib.sha256(rebuilt).hexdigest()==fingerprint
    if PACKAGED:
        check = ROOT/'SHA256SUMS.txt'
        parent = ROOT
        assert all(digest(src/name)==files[name] for name in names)
    else:
        check = ROOT/'logs'/baseline
        parent = DATA
        assert rebuilt==check.read_bytes()
        for name in origin:
            lines = (DATA.parent/'checksum_root'/name).read_text().splitlines()
            hits = [s for s in lines if 'battery1' in s.lower() or Path(s.split()[-1]).name in {Path(k).name for k in files}]
            assert origin[name]==dict(lines=len(lines),hits=hits)
    sums = {str(Path(k)):h for h,k in (s.split(maxsplit=1) for s in check.read_text().splitlines())}
    if not PACKAGED:
        assert sums.keys()==files.keys()
    else:
        assert all('data/battery1/'+k in sums for k in files)
    errors=[k for k,h in sums.items() if digest(parent/k)!=h]
    assert not errors,errors
    print(f'{check.name}: {len(sums)} OK')
    return dict(files=files, counts=counts, axes=axes, scripts=names, checklist=baseline,
                checked=len(files), errors=errors, original=origin, baseline_sha256=fingerprint,
                original_scope="Download-root audit at packaging, independent of the release manifest.")


def design_checks():
    """Inspect literal settings without importing the original GPU environment."""
    import ast
    code=ROOT/'code' if PACKAGED else DATA
    env={}
    files=['tvw_common.py','phase_canary.py','phase_mixdrift.py','battery2.py']
    for name in files:
        tree=ast.parse((code/name).read_text(encoding='utf-8'))
        for st in tree.body:
            if not isinstance(st,ast.Assign):continue
            t=st.targets[0]
            val=st.value
            if isinstance(t,ast.Name) and t.id=='PRESETS' and name=='phase_mixdrift.py':
                args=val.values[[k.value for k in val.keys].index('canary')]
                env.update({kw.arg:ast.literal_eval(kw.value) for kw in args.keywords})
                continue
            if isinstance(val,ast.Call) and ast.unparse(val.func)=='np.array':
                val=val.args[0]
            try:v=ast.literal_eval(val)
            except (TypeError,ValueError):continue
            if isinstance(t,ast.Name):env[t.id]=v
            if isinstance(t,ast.Tuple):env.update(dict(zip([a.id for a in t.elts],v)))
    for f,terms in [('phase_mixdrift.py',['0.45 + mt * s_t + rng.normal(0, 0.02, B), 0.05, 0.95']),
                    ('phase_canary.py',['sigma=1.0','0.6 * cfg["steps"]','0.05','*= 0.3','0.0, 20000','1e-3']),
                    ('tvw_common.py',['align_corners=True','max(n_it, 2)','if it % 10 == 9'])]:
        text=(code/f).read_text()
        assert all(term in text for term in terms)
    call=next(x for x in ast.walk(tree) if isinstance(x,ast.Call) and ast.unparse(x.func)=='eps_schedule')
    kw={k.arg:ast.literal_eval(k.value) for k in call.keywords if k.arg!='blur'}
    scale=1.
    pre=0
    while scale>env['BLUR']:
        pre+=1
        scale*=kw['factor']
    A=np.array(env['A_FAR'])
    A=A+(np.array(env['A_NEAR'])-A)*env['T_OV']
    width=np.array([env['AGE_MAX']-env['AGE_MIN'],env['HF_MAX']-env['HF_MIN']])
    bins=np.array([env['NA'],env['NH']])
    radius=width*env['BLUR']
    values=[]
    def record(label,ref,obs):
        for k,d,v in zip(label.split(),ref.split(),obs,strict=True):
            values.append(dict(item=k,reported=d,recomputed=float(v),status=OK if np.isclose(float(d),v,rtol=0,atol=.5*10**(-len(d.split('.')[1])) if '.' in d else 0) else BAD))
    record('年龄格 Hf格 额外样本 重叠度 重启 训练步数 平滑罚 漂移罚 检查阈值 最大追加轮次','64 16 12 0.30 6 500 0.00001 0 0.005 300',
           [env[k] for k in 'NA NH B_test T_OV RESTARTS STEPS LAM_SMOOTH LAM EVAL_TOL EVAL_EXTRA'.split()])
    record('A年龄 A_Hf B年龄 B_Hf 年龄SD Hf_SD','705 2.7 1850 -8 60 3',(*A,*env['B_CENTER'],env['SIG_AGE'],env['SIG_HF']))
    record('年龄格宽 Hf格宽 年龄半跨度 Hf半跨度 年龄半径 Hf半径 半径年龄格 半径Hf格 年龄核SD Hf核SD',
           '46.875 2.8125 1500 22.5 60 0.9 1.28 0.32 42.43 0.636',
           (*width/bins,*width/2,*radius,*radius/(width/bins),*radius/math.sqrt(2)))
    record('blur ε 缩放因子 初始阶段 最末轮次 交叉轮次 自势步数 学习率降档 更新后速率','0.02 0.0004 0.75 14 30 44 58 300 0.015',
           (env['BLUR'],env['BLUR']**2,kw['factor'],pre,kw['n_last'],pre+kw['n_last'],2*pre+kw['n_last'],int(.6*env['STEPS']),.05*.3))
    return dict(sources=files,location='表1 / S1 / S2',items=values)


def load():
    batches=defaultdict(list)
    merged={}
    keys={}
    for p in sorted(DATA.glob('out_*/*.npz')):
        src=p.relative_to(DATA).as_posix()
        tag=p.parent.name[4:]
        with np.load(p,allow_pickle=False) as z:
            keys[src]={k:[str(z[k].dtype),list(z[k].shape)] for k in z}
            if p.name.endswith('_result.npz'):
                merged[tag]=dict(z)
                continue
            v={k:z[k].item() for k in z}
        delta=v.get('delta',v.get('drift',v.get('drift_true',400)))
        r=dict(source=src,driver=SCRIPTS[tag]+'.py',delta=delta,b=40,g=300,
               restarts=dict(battery2=6,canary=3,final=v.get('rest')).get(tag,2),
               lam=0 if tag in ('battery2','final') else .0005,steps=500,t_ov=.30,rep=0,
               R=16 if tag=='rep' else 12 if tag in ('anchor','final','battery2') else 1)
        r.update(v)
        if tag in ('canary','mixdrift'):
            i,j=v['i'],v['j']
            r.update(seed=(1000 if tag=='canary' else 2000)+100*i+j,mt=v.get('mt',.15))
            assert np.isclose(delta,400*j/6) and np.isclose(r['t_ov'],.05+.15*i if tag=='canary' else .3)
            assert np.isclose(r['mt'],.15 if tag=='canary' else i*.05)
            assert np.isclose(v['drift_rel'],abs(v['delta_est']+delta)/max(delta,40))
            if tag=='canary':
                assert v['identifiable']==(v['drift_rel']<=.35 and v['werr_gain']>=.10)
                assert np.isclose(v['sep'],(v['ho_d0']-v['ho_full'])/max(1e-9,v['ho_full']))
        elif tag in ('calib','diag'):
            r['seed']=777
        else:
            q=90000+1000*MTS.index(v['mt'])+7*v['rep']
            if tag=='battery2' and (delta,r['b'],r['g'])!=(400,40,300):
                q+=round(delta)*13+r['b']*101+r['g']*7
            assert q==v['seed'],src
        r['seed_origin']='stored' if 'seed' in v else 'driver'
        r['FULL_seeds']=[r['seed']+100*k for k in range(r['restarts'])]
        if 'werr_gain' in v:
            r['DRIFT0_seeds']=[s+50 for s in r['FULL_seeds']]
            assert v['werr_gain']==(v['werr_d0']-v['werr_full'])/max(v['werr_d0'],1e-6),src
        if 'ratio' in v:
            if delta:
                assert v['ratio']==v['delta_est']/(-delta),src
            else:
                assert math.isnan(v['ratio'])
                r['ratio']=None
        batches[tag].append(r)
    assert len(keys)==574 and len(merged)==6
    return batches,merged,keys


def pick(rows,**terms):
    return [r for r in rows if all(r[k]==v for k,v in terms.items())]


def vector(rows,k='ratio'):
    v=np.array([r[k] for r in rows],float)
    assert v.size and np.isfinite(v).all()
    return v


def stat(v):
    return v.mean(),v.std(ddof=1)/np.sqrt(v.size)


def robust(v):
    m=np.median(v)
    return m,1.253*1.4826*np.median(np.abs(v-m))/np.sqrt(v.size)


def diff(a,b):
    return a[0]-b[0],np.hypot(a[1],b[1])


def triple(a):
    return (*a,a[0]/a[1])


def legacy_precision(mix,cache,si):
    """Secondary S6 calculation. Do not change the primary full-precision checks."""
    cells={(r['i'],r['j']):r for r in mix}
    assert len(cells)==len(mix)==49
    log=(DATA/'mix.log').read_text(encoding='utf-8')
    assert 'preset=canary world=4 cells=49 restarts=2' in log
    printed=re.findall(r'cell\((\d+),(\d+)\).*?wgain=([+-]\d+\.\d{2})$',log,re.M)
    logged={(int(i),int(j)):value for i,j,value in printed}
    assert len(printed)==49 and logged.keys()==cells.keys()
    raw=np.empty((7,7))
    rounded=np.empty_like(raw)
    for (i,j),r in cells.items():
        assert r['source']==f'out_mixdrift/cell_{i:02d}_{j:02d}.npz'
        raw[i,j]=r['werr_gain']
        assert logged[i,j]==f'{raw[i,j]:+.2f}'
        rounded[i,j]=float(logged[i,j])
    assert np.array_equal(raw,cache['werr_gain'])
    def summarize(matrix):
        avg=matrix.mean(axis=0)
        effect,se,z=triple(diff(stat(matrix[:,-1]),stat(matrix[:,0])))
        return dict(means=avg.tolist(),at_3dp=[f'{x:+.3f}' for x in avg],
                    contrast_400_minus_0=effect,independent_se=se,multiple=z,
                    paired_se_by_trend=stat(matrix[:,-1]-matrix[:,0])[1])
    full,display=summarize(raw),summarize(rounded)
    report=(DATA/'out_mixdrift/mixdrift_report.txt').read_text(encoding='utf-8')
    assert re.findall(r'mean werr_gain = ([+-]\d+\.\d+)',report)==full['at_3dp']
    return dict(sources=['phase_mixdrift.py','out_mixdrift/cell_*.npz',
                          'out_mixdrift/mixdrift_result.npz','mix.log','out_mixdrift/mixdrift_report.txt'],
                cells_matched=len(logged),full=full,log_2dp=display,logged_grid=rounded.tolist(),
                table_s3=si,all_log_means_match=display['at_3dp']==si,
                note='两位日志可复现表 S3。端点按两列独立合成 SE 是可复现的假设，历史计算步骤没有直接记录。')


def benchmark(rows):
    result={}
    for d,b,n in [(d,40,300) for d in (0,100,200)]+[(400,*c) for c in SIZES]:
        g=pick(rows,delta=d,b=b,g=n)
        t=[pick(g,mt=m) for m in (0,.15)]
        assert len(g)==24 and all(sorted(r['rep'] for r in x)==list(range(12)) for x in t)
        y=vector(g,'werr_gain')
        stats=dict(gain=triple(stat(y)),median_gain=np.median(y),full=robust(vector(g,'werr_full')),
                   static=robust(vector(g,'werr_d0')),trend_gain=[stat(vector(x,'werr_gain')) for x in t])
        if d:
            stats['ratio']=[stat(vector(x)) for x in t]
            stats['gap']=triple(diff(*stats['ratio']))
        result[d,b,n]=(g,stats)
    return result


def curves(batches):
    anchors=batches['anchor']
    new=[r for r in anchors if r['cond'][0] in 'CD']+pick(batches['final'],kind='curve')
    groups=[pick(new,mt=m) for m in MTS]
    old=[pick(batches['rep'],mt=m) for m in MTS]
    sat=pick(batches['final'],kind='sat')
    for x in groups+old+[sat]:
        assert len(x)==x[0]['R'] and sorted(r['rep'] for r in x)==list(range(len(x)))
    assert all(r['restarts']==6 and r['lam']==0 for r in new)
    assert all(r['restarts']==12 and r['mt']==0 for r in sat)
    return groups,old,sat


def reconcile(batches,merged,bench,groups,old,sat):
    """Compare all cached arrays. Unlabelled vectors need not use replicate order."""
    checks={}
    for tag,z in merged.items():
        for k,a in z.items():
            unordered=False
            if tag in ('canary','mixdrift'):
                rows=batches[tag]
                if k=='preset':
                    assert a.item()=='canary'
                    checks[tag+'/'+k]=True
                    continue
                if k=='go':
                    v=0<sum(r['identifiable'] for r in rows)<49
                elif k=='mt_ax':v=MTS
                elif k=='dr_ax':v=np.linspace(0,400,7)
                else:
                    v=np.full((7,7),np.nan)
                    for r in rows:v[r['i'],r['j']]=r[k]
            elif k=='mts':v=MTS
            elif k=='deltas':v=[100,200,400]
            elif k=='nconfigs':v=[(20,300),(80,300),(40,150),(40,600)]
            else:
                unordered=True
                col='ratio'
                if tag=='anchor':
                    sub=old[0][:12] if k=='baseline' else pick(batches[tag],cond=k)
                elif tag=='rep':sub=old[int(k[-1])]
                elif tag=='final':sub=sat if k=='sat' else groups[int(k[-1])]
                else:
                    parts=k.split('_')
                    cfg=(int(parts[1]),40,300) if k.startswith('d') else (400,int(parts[1]),int(parts[2]))
                    sub=pick(bench[cfg][0],mt=float(parts[-2]))
                    if parts[-1]=='gain':col='werr_gain'
                v=vector(sub,col)
            if unordered:a,v=np.sort(a),np.sort(v)
            checks[tag+'/'+k]=bool(a.shape==np.shape(v) and np.allclose(a,v,rtol=0,atol=1e-12,equal_nan=True))
    return checks


def audit():
    inv=inventory()
    batches,merged,keys=load()
    b2=batches['battery2']
    bench=benchmark(b2)
    groups,old,sat=curves(batches)
    cache=reconcile(batches,merged,bench,groups,old,sat)
    checks=[]
    points=[]
    refs={}
    def add(loc,item,ref,obs,rows,note='',flag=None):
        ref=str(ref)
        if obs is None:status=NA
        elif isinstance(obs,str):status=OK if ref==obs else BAD
        else:
            obs=float(obs)
            digits=len(ref.split('.')[1]) if '.' in ref else 0
            status=OK if float(f'{obs:.{digits}f}')==float(ref) else BAD
        if status==BAD and flag:status=flag
        if isinstance(rows,str):sources=rows.split()
        else:sources=sorted({r['source'] for r in rows})
        idx=refs.setdefault(tuple(sources),f'G{len(refs)+1:03d}')
        checks.append(dict(location=loc,item=item,reported=ref,recomputed=obs,
                           sources=sources,group=idx,status=status,note=note))
    def multi(loc,item,labels,exp,values,rows):
        for k,e,v in zip(labels.split(),exp.split(),values,strict=True):
            add(loc,item+' '+k,e,v,rows)
    def scatter(fig,rows,key):
        for r in rows:
            points.append(dict(figure=fig,metric=key,value=r[key],
                **{k:r[k] for k in ('delta','mt','b','g','R','rep','seed','restarts','lam','steps','source')}))
    gain_refs=['+0.017 0.016 1.1','+0.180 0.040 4.5','+0.447 0.047 9.5','+0.638 0.059 10.9']
    ratio_refs=['0.763 0.066 0.611 0.018 +0.152 0.068 2.2','0.843 0.047 0.565 0.028 +0.279 0.055 5.1',
                '0.851 0.030 0.501 0.018 +0.351 0.035 10.0']
    for i,d in enumerate([0,100,200,400]):
        g,s=bench[d,40,300]
        multi('表3a / §3.1 / S6 / Fig 3',f'δ={d}','gain SE 倍数',gain_refs[i],s['gain'],g)
        scatter(3,g,'werr_gain')
        if d:
            multi('表3b / §3.3.2 / Fig 5',f'δ={d}','mt0 SE0 mt15 SE15 gap SEgap 倍数',
                  ratio_refs[i-1],(*s['ratio'][0],*s['ratio'][1],*s['gap']),g)
            scatter(5,g,'ratio')
        else:
            for m,a,e in zip([0,.15],s['trend_gain'],['+0.017 0.028','+0.017 0.015']):
                multi('§3.3.1',f'mt={m}','gain SE',e,a,pick(g,mt=m))
            add('表2 / S3','零位移','FLOOR-CLEAN','FLOOR-CLEAN' if abs(s['gain'][2])<=3 else 'FAIL',g)
    positives=[bench[d,40,300] for d in (100,200,400)]
    add('表2 / S3','位移','DELTA-SCOPE-LIMITED','DELTA-SCOPE-LIMITED' if
        [x[1]['gap'][2]>3 for x in positives]==[False,True,True] and all(x[1]['gain'][2]>3 for x in positives) else 'CHECK',
        sum([x[0] for x in positives],[]))
    for d in (100,200):
        g=pick(bench[d,40,300][0],mt=0)
        add('§3.3.2',f'δ={d} 恢复率超过 1','有','有' if max(vector(g))>1 else '无',g,f'计 {sum(vector(g)>1)} 条')
    new_refs=['0.855 0.030','0.574 0.032','0.479 0.021','0.500 0.018','0.502 0.011','0.510 0.016','0.517 0.014']
    old_refs=['0.669 0.170 0.042','0.477 0.102 0.025','0.437 0.057 0.014','0.455 0.041 0.010',
              '0.446 0.052 0.013','0.464 0.057 0.014','0.473 0.041 0.010']
    mu,se=np.array([stat(vector(g)) for g in groups]).T
    for i,m in enumerate(MTS):
        scatter(4,groups[i],'ratio')
        multi('表3c / §3.2 / Fig 4',f'mt={m}','ratio SE',new_refs[i],(mu[i],se[i]),groups[i])
        v=vector(old[i])
        multi('表S2 / rep_report.txt',f'mt={m}','ratio SD SE_报告',old_refs[i],(v.mean(),v.std(ddof=1),stat(v)[1]),old[i])
    v=vector(old[0])
    multi('S5','mt=0','中位数 大于0.85','0.661 2',(np.median(v),sum(v>.85)),old[0])
    eff=triple(diff(stat(v),stat(vector(old[-1]))))
    multi('rep_report.txt','旧端点','差 SE 倍数','+0.196 0.044 4.5',eff,old[0]+old[-1])
    add('S3','旧端点','PARTIAL','PARTIAL' if eff[2]>3 and v.mean()<.85 else 'CHECK',old[0]+old[-1])
    multi('§3.2 / S4 / Fig 4','12 重启','均值 SE','0.867 0.031',stat(vector(sat)),sat)
    add('§3.2 / S4','12 减 6','+0.012',vector(sat).mean()-mu[0],sat+groups[0])
    add('§3.2 / S4','新减旧全组','+0.186',mu[0]-v.mean(),groups[0]+old[0])
    add('摘要 / §3.2','低估比例 %','15',100*(1-mu[0]),groups[0],'原文约数')
    improve=mu[1:]-np.array([vector(g).mean() for g in old[1:]])
    multi('§3.2','正趋势增量约数','下限 上限','0.04 0.10',(improve.min(),improve.max()),sum(groups[1:]+old[1:],[]))
    best=1+np.argmax(mu[1:])
    gap=triple(diff((mu[0],se[0]),(mu[best],se[best])))
    multi('§3.2 / S3','与最高正趋势比较','mt gap SE 倍数','0.05 +0.281 0.043 6.5',(MTS[best],*gap),sum(groups,[]))
    x=np.array(MTS[1:]); c=(x-x.mean())/np.sum((x-x.mean())**2)
    slope=triple((c@mu[1:],np.linalg.norm(c*se[1:])))
    multi('§3.2 / S3','正趋势','斜率 SE t','-0.108 0.109 -1.0',slope,sum(groups[1:],[]))
    add('表2 / S3','趋势判据','THRESHOLD-CONFIRMED','THRESHOLD-CONFIRMED' if gap[2]>3 and abs(slope[2])<2 else 'CHECK',sum(groups,[]))
    for j,i in enumerate([0,3]):
        g=pick(bench[400,40,300][0],mt=MTS[i])
        assert set(r['seed'] for r in g)==set(r['seed'] for r in groups[i])
        a=triple(diff(stat(vector(g)),(mu[i],se[i])))
        add('§3.3.2 / S8',f'mt={MTS[i]} 基准减锚点',['-0.003','+0.000'][j],a[0],g+groups[i],f'同种子族。组均值差 / 合并 SE = {a[2]:.6f}，不先舍入。')
    base=sorted(old[0],key=lambda r:r['seed'])[:12]
    add('S4','配对基线','0.698',vector(base).mean(),base)
    for i,key in enumerate(['A_lam0_r2','B_lam5e4_r6','C_lam0_r6','D_mt15_r6']):
        g=sorted(pick(batches['anchor'],cond=key),key=lambda r:r['seed'])
        v=vector(g)
        multi('S4 / anchor_report.txt',key,'均值 SD SE',['0.743 0.187 0.054','0.810 0.097 0.028','0.855 0.102 0.030','0.500 0.064 0.018'][i],
              (v.mean(),v.std(ddof=1),stat(v)[1]),g)
        if i<3:
            assert [r['seed'] for r in g]==[r['seed'] for r in base]
            multi('表S1 / anchor_report.txt',key,'增量 配对SE_报告 倍数',['+0.045 0.004 11.0','+0.111 0.042 2.7','+0.157 0.041 3.8'][i],
                  triple(stat(v-vector(base))),g+base)
    add('表2 / S3','锚点 C','ANCHOR-RECOVERED','ANCHOR-RECOVERED' if mu[0]>=.85 else 'CHECK',groups[0])
    refs4=['+0.609 0.046 13.4 +0.057 0.049 1.2','+0.578 0.053 11.0 +0.310 0.047 6.6',
           '+0.638 0.059 10.9 +0.351 0.035 10.0','+0.554 0.058 9.5 +0.253 0.055 4.6',
           '+0.495 0.063 7.9 +0.244 0.068 3.6','+0.639 0.058 11.0 +0.385 0.017 23.2']
    medrefs=['0.0559 0.0045 0.2096 0.0103 +0.702','0.1088 0.0295 0.2674 0.0173 +0.545',
             '0.1065 0.0317 0.3472 0.0103 +0.726','0.2062 0.0187 0.3694 0.0086 +0.388',
             '0.2048 0.0216 0.3560 0.0162 +0.373','0.1115 0.0320 0.3280 0.0148 +0.655']
    data={cfg:bench[400,*cfg][0] for cfg in SIZES}
    stats={cfg:bench[400,*cfg][1] for cfg in SIZES}
    for i,cfg in enumerate(SIZES):
        b,n=cfg
        g,s=data[cfg],stats[cfg]
        name=f'{b}×{n}'
        multi('表4a / Fig 6 / analysis_report.txt',name,'gain SE 倍数 gap SEgap gap倍数',refs4[i],(*s['gain'],*s['gap']),g)
        multi('表4脚注 / 表5 / S7' if i==2 else 'analysis_report.txt §5',name,
              'FULL SE_F DRIFT0 SE_D 中位gain',medrefs[i],(*s['full'],*s['static'],s['median_gain']),g)
        if b==40:
            db=math.sqrt(2*.45*.55/(math.pi*n))
            m=s['full'][0]
            multi('表5 / §4',name,'FULL d_bin',['0.056 0.046','0.109 0.032','0.1065 0.023','0.206 0.016'][i],(m,db),g)
            add('表5',name+' 中位数/参考',['1.22','3.36','4.65','12.7'][i],m/db,g,
                f'式11以 w=0.45 计算。先将 FULL 舍至四位再除得 {round(m,4)/db:.8f}。' if i==2 else '',LAST if i==2 else None)
        if n==300 and b!=40:
            multi('§4 / Fig 6c',name,'FULL DRIFT0','0.205 0.356' if b==20 else '0.111 0.328',(s['full'][0],s['static'][0]),g)
    add('表2 / S3','采样检测','N-ALL-DETECTED','N-ALL-DETECTED' if all(s['gain'][2]>3 for s in stats.values()) else 'FAIL',sum(data.values(),[]))
    def compare(i,j,k):
        a,b=SIZES[i],SIZES[j]
        return triple(diff(stats[a][k],stats[b][k])),data[a]+data[b]
    for i,ref in enumerate(['+0.253 0.068 3.7','+0.041 0.059 0.7','-0.098 0.065 1.5']):
        a,g=compare(i+1,i,'gap')
        multi('表4b / analysis_report.txt §2b',f'n={SIZES[i][1]} 至 {SIZES[i+1][1]}','Δgap SE 绝对倍数',ref,(*a[:2],abs(a[2])),g)
    a,g=compare(2,4,'gain')
    multi('表4b','B=20 至 40','Δgain z p','+0.143 1.66 0.10',(a[0],a[2],math.erfc(abs(a[2])/math.sqrt(2))),g)
    for k,ref in [('full','2.6'),('static','0.5')]:
        a,g=compare(4,2,k)
        add('§4 / Fig 6c','B=20 至 40 '+k+' 降幅/SE',ref,a[2],g)
    for k,i,ref in [('full',2,'48'),('static',5,'8')]:
        add('§4 / Fig 6c',f'{k} 降幅 %',ref,100*(1-stats[SIZES[i]][k][0]/stats[20,300][k][0]),data[20,300]+data[SIZES[i]],'原文约数')
    for k,ref in [('gap','+0.034 0.039 0.9'),('gain','+0.000 0.083 0.0')]:
        a,g=compare(5,2,k)
        multi('表4b / S7','B=40 至 80 '+k,'变化 SE 倍数',ref,a,g)
    add('S7 早期比较','B=40 至 80 Δgain','+0.001',a[0],g,'按三位显示均值相减为 0.639 - 0.638 = 0.001，完整精度差舍至三位为 0.000。',LAST)
    for sign,ref in [(-1,'-0.161'),(1,'+0.163')]:
        add('S7 早期比较','95% CI '+('下限' if sign<0 else '上限'),ref,a[0]+sign*1.96*a[1],g,
            '按独立样本及 1.96 复算供比较。旧算法未明，若中心先取 0.001 可得原文端点。',LAST)
    ds=[]; both=[]
    for i,j,ref in [(1,4,'+0.083 0.082 1.0'),(5,3,'+0.085 0.082 1.0')]:
        a,g=compare(i,j,'gain')
        multi('表4c / S7',str(math.prod(SIZES[i])),'Δgain SE 倍数',ref,a,g)
        ds.append(a); both+=g
    m,e,_=np.array(ds).T
    w=1/e**2
    a=triple((w@m/w.sum(),1/math.sqrt(w.sum())))
    multi('表4c / S7','逆方差合并','Δgain SE z p','+0.084 0.058 1.45 0.15',(*a,math.erfc(abs(a[2])/math.sqrt(2))),both)
    for i,ref in [(0,'-0.029 -0.151 +0.094'),(1,'-0.060 -0.190 +0.070'),(3,'-0.085 -0.221 +0.052')]:
        (d,e,_),g=compare(i,2,'gain')
        low,high=d-1.645*e,d+1.645*e
        name=f'n={SIZES[i][1]} 减 300'
        multi('表4d / S7 / analysis_report.txt',name,'Δgain 下限 上限',ref,(d,low,high),g)
        add('表4d',name+' 等效','未确立','确立' if low>-.1 and high<.1 else '未确立',g)
    seeds={c:{r['seed'] for r in g} for c,g in data.items()}
    assert all(len(s)==24 for s in seeds.values())
    add('S7','读取记录','216',len(b2),b2,f'式 S1 全部逐条复核。不同种子 {len(set(r["seed"] for r in b2))} 个。')
    multi('S7','种子','最大重复偏移 趋势差','77 3000',(max(r['rep'] for r in b2)*7,1000*MTS.index(.15)),b2)
    offsets={}
    for cfg,g in data.items():
        off={r['seed']-90000-1000*MTS.index(r['mt'])-7*r['rep'] for r in g}
        assert len(off)==1
        offsets[cfg]=off.pop()
    for cfg,ref in zip(SIZES,[9765,10290,0,13440,9320,15380]):
        add('表S4 / S7',str(cfg)+' 种子偏移',ref,offsets[cfg],data[cfg])
    for a,b,ref in [((40,150),(20,300),970),((80,300),(40,600),1940)]:
        add('表S4',str(math.prod(a))+' 偏移差',ref,offsets[a]-offsets[b],data[a]+data[b])
    for a,b in combinations(sorted(data),2):
        if (a,b)==tuple(sorted(data)[:2]) or math.prod(a)==math.prod(b):
            add('S7',str(a)+' 与 '+str(b)+' 种子交集','0',len(seeds[a]&seeds[b]),data[a]+data[b],
                '两组各 24 个唯一种子。'+('等计数另验。' if math.prod(a)==math.prod(b) else '复现原程序首对。'))
    mix=batches['mixdrift']
    si=['-0.006','+0.046','+0.106','+0.136','+0.343','+0.510','+0.403']
    published=['-0.005','+0.045','+0.106','+0.136','+0.342','+0.509','+0.402']
    legacy=[]
    for j in range(7):
        g=pick(mix,j=j)
        v=vector(g,'werr_gain'); legacy.append(v)
        add('表S3',f'j={j} δ',['0','66.67','133.33','200','266.67','333.33','400'][j],g[0]['drift'],g)
        add('表S3 / S6',f'j={j} 平均 gain',si[j],v.mean(),g,
            '正式报告为 '+published[j]+'。先按日志逐格取两位再平均可得 SI 值。' if published[j]!=si[j] else '')
        add('mixdrift_report.txt',f'j={j} 平均 gain',published[j],v.mean(),g)
        h=[r for r in pick(mix,i=j) if r['delta']>0]
        add('S6 / mixdrift_report.txt' if j in (0,6) else 'mixdrift_report.txt',f'mt={MTS[j]} 平均 ratio',
            ['0.645','0.557','0.504','0.487','0.483','0.493','0.433'][j],vector(h).mean(),h)
    g=pick(mix,j=0)+pick(mix,j=6)
    a=triple(diff(stat(legacy[-1]),stat(legacy[0])))
    precision=legacy_precision(mix,merged['mixdrift'],si)
    add('S6','端点差','+0.409',a[0],g,'用两端各 7 个原值分别求均值再作差。换用日志两位值可得 +0.409。')
    for ref,k,val in [('0.090','SE',a[1]),('4.6','倍数',a[2])]:
        add('S6','早期端点'+k,ref,None,g,f'未记录推导。假设按两列独立样本计算，{k} 为 {val:.9f}。列内跨趋势，不能据此认定原算法。')
    means=[vector([r for r in pick(mix,i=i) if r["delta"]>0]).mean() for i in (0,6)]
    add('S3 / S6','旧网格','REVIEW','CONFIRMED' if means[0]>.85 and means[0]-means[1]>.2 and a[0]>.1 else 'REVIEW',mix)
    can=batches['canary']
    rho=vector(can,'rho')
    multi('S6 / phase_report.txt','重叠网格','格数 满足联合判据 最小ρ 最大ρ','49 4 0.089 0.494',
          (len(can),sum(r['identifiable'] for r in can),rho.min(),rho.max()),can)
    for r,ref in zip(batches['calib'],['0.948','0.974','0.972','0.545','0.566','0.584'],strict=True):
        add('S3 / calib.log',f"mt={r['mt']} steps={r['steps']}",ref,r['ratio'],[r])
    diag=batches['diag']
    for r,ref in zip(diag,'0.542 0.534 0.533 0.519 0.508 0.488 0.438 0.270 0.577 0.556 0.524 0.477 1.037 1.041 0.577 0.556'.split(),strict=True):
        add('diagmp.log',f"task {r['id']} {r['group']} ρ参数={r['t_ov']}",ref,r['ratio'],[r])
    for i,ref in enumerate('0.538 0.526 0.498 0.354 0.566 0.501 1.039 0.567'.split()):
        g=diag[i*2:i*2+2];r=g[0]
        add('diagmp.log',f"{r['group']} λ={r['lam']} steps={r['steps']} mt={r['mt']}",ref,vector(g).mean(),g)
    multi('表1 / S10','基准配置','B n R 总数','40 300 12 24',(b2[0]['b'],b2[0]['g'],len(pick(bench[400,40,300][0],mt=0)),len(bench[400,40,300][0])),bench[400,40,300][0])
    multi('表1 / S4','重启次数','常规 检查','6 12',(groups[0][0]['restarts'],sat[0]['rest']),groups[0]+sat)
    for loc,item,ref,source,reason in [
        ('表1 / S1','网格与平滑','64×16，0 至 3000，-30 至 15，SD 1，底值 1e-12','tvw_common.py phase_canary.py','参数在代码中，未保存直方图'),
        ('表1 / S1','训练','500 步，6 重启，λsm=1e-5，λdr=0，学习率 0.05 至 0.015','battery2.py phase_canary.py out_battery2/battery2_report.txt','仅有设定与选中解，缺训练轨迹'),
        ('S1','输运','blur=0.02，ε=0.0004，14+30 轮，自势 58 步，阈值 0.005','tvw_common.py phase_canary.py','缺各轮势与收敛记录'),
        ('表1 / S2','源与抽样','K=2，A(705,2.7)，B(1850,-8)，SD(60,3)，额外 12，截距 0.45，噪声 0.02，限幅 0.05 至 0.95','phase_canary.py phase_mixdrift.py','配置来自生成器，缺逐粒样本'),
        ('S2 / S3','先导','S0 至 S2，-150 Ma，600 步，3/2 重启，NO-GO','', '无先导记录'),
        ('式6 / S10','按层绝对误差','FULL 与 DRIFT0','battery2.py','仅存每次拟合的平均绝对误差，无逐层真值和估计值'),
        ('S6','经验年龄边际距离','每源 20000 粒','phase_canary.py','仅存 ρ，无原始边际分布'),
        ('S9','设备和耗时','4 × L20，约 31 h，先导 2.4.1 / 12.4 / 3.12','*.log','日志含中断和汇总重跑，无法推断全程耗时与逐作业环境')]:
        add(loc,item,ref,None,source,reason)
    add('S10','NPZ 文件数','574',len(keys),' '.join(keys),'含 6 个汇总。逐文件目录见 JSON 的 keys。')
    assert Counter(x['figure'] for x in points)=={3:96,4:84,5:72}
    return dict(inventory=inv,design=design_checks(),keys=keys,records=batches,aggregates=cache,counts=Counter(c['status'] for c in checks),s6_precision=precision,
                checks=checks,groups={v:list(k) for k,v in refs.items()},benchmark={str(k):s for k,(g,s) in bench.items()},
                seed_intersections={str((a,b)):sorted(seeds[a]&seeds[b]) for a,b in combinations(sorted(data),2)}),sorted(points,key=lambda p:p['figure'])


def precision_lines(a):
    p=a['s6_precision']
    full,log=p['full'],p['log_2dp']
    lines=['### S6 与表 S3 的第二次核对','',
           '表 S3 对应 out_mixdrift 的单种子 7×7 网格。phase_mixdrift.py 按行取七档 mt，按列取 δ = 400j/6 Ma，每格种子按 2000 + 100i + j 推算，每个模型重启两次。out_final 存的是另一组 FULL 拟合，不能提供此处的两模型 gain。','',
           '逐格从两个误差重算 gain，49 格都与分片及 mixdrift_result.npz 相同。正式报告按全精度逐列求均值。另从 mix.log 按 (i,j) 读取 49 个 wgain，逐一与脚本格式 +.2f 对照，全部相符。先把每格取至两位小数再按列平均，七列均能复现表 S3。','',
           '|δ (Ma)|NPZ 列均值|正式报告|日志两位值的列均值|SI|','|---:|---:|---:|---:|---:|']
    for j in range(7):
        lines.append(f"|{j*400/6:.2f}|{full['means'][j]:+.9f}|{full['at_3dp'][j]}|{log['means'][j]:+.9f}|{p['table_s3'][j]}|")
    lines+=['','两端各含七种不同趋势。为检验一个可能的计算过程，取 400 Ma 列均值减 0 Ma 列均值，将两列视作独立，按 √[(s²₄₀₀ + s²₀)/7] 合成 SE，s 为样本标准差。倍数用未再舍入的差与 SE 相除。','',
            '|取值|端点差|合成 SE|倍数|按 mt 配对的 SE（对照）|','|---|---:|---:|---:|---:|']
    for name,v in [('NPZ 全精度',full),('日志逐格两位',log)]:
        lines.append(f"|{name}|{v['contrast_400_minus_0']:+.9f}|{v['independent_se']:.9f}|{v['multiple']:.9f}|{v['paired_se_by_trend']:.9f}|")
    return lines+['','日志口径得到 +0.409 ± 0.090（4.6 SE），与 S6 显示精度相符。全精度得到 +0.406 ± 0.090（4.5 SE）。这些数值支持中间舍入的解释，但没有记录能证实原作者当时的计算步骤。每列内七个趋势条件不同，不能视作同一条件下的七次重复。主核验仍按原始精度判定，五个均值和端点差计入不一致，历史 SE 与倍数仍列为无法由 NPZ 单独确定。','']


def markdown(a):
    inv=a['inventory']
    lines=['# 原始 NPZ 数字核验','',
           '核验从每次拟合保存的数值开始，未重新训练模型。表 3、表 4 的主估计和两项主要判据均可复现。表 5、S6 和 S7 的例外逐项列在下方。未改写稿件中的科学结论或数字。','',
           '## 文件与来源','']
    lines += ['归档前已查下载根目录，ALL_SHA256.txt 共 36 行，SHA256SUMS 共 25 行，两者均未命中 battery1 目录或文件名。原始下载未附带 battery1 的校验清单。根清单未随包分发。','',
              f"将 {inv['checked']} 项的路径和文件 SHA-256 排序重建清单，与下载后另建的 {inv['checklist']} 摘要一致。源目录运行还逐条核对该基线，解压运行另查包内 SHA256SUMS.txt。文件统计为 {dict(inv['counts'])}。",
              '', '正式源脚本实际 11 个（含共用模块），另有本次两个新脚本。','、'.join(inv['scripts']), '',
              '|目录|NPZ|单次|生成脚本|','|---|---:|---:|---|']
    for tag,n in inv['axes'].items():
        lines.append(f"|out_{tag}|{n}|{len(a['records'][tag])}|{SCRIPTS[tag]}.py|")
    lines+=['',f"共 568 个单次记录，6 个汇总文件不重复计数。汇总文件 {len(a['aggregates'])} 个键中 {sum(a['aggregates'].values())} 个与单次记录或配置相符。矩阵逐格比，无标签向量排序比，容差 1e-12。battery2_result 的 nconfigs 仅列常规四档，低粒数单列，零位移直接从分片读取。",
            '', 'Fig 3 用 out_battery2 的 96 个 gain。Fig 5a 使用其中正位移的 72 个 ratio。Fig 4 的 84 点来自 out_anchor 的 C、D（24）和 out_final 的 curve（60）。out_final 的 sat（12）仅画菱形均值及 SE。out_rep 的 112 个旧配置结果仅画七个均值。S6 单种子网格来自 out_mixdrift。分组依据见 final_curve.py 和 phase_mixdrift.py。',
            '', 'JSON 的 keys 列出全部键名、类型和形状，records 逐文件提供原值及配置。用 keys 判断哪些参数原本存储。缺项按生成脚本和正式报告补注，非逐次观测。b、g、lam 对应 B、n、λ_dr。诊断和步数标定用固定种子 777，两个网格依行列公式推断种子，其他记录逐条验证保存种子。每个条件 R 表示实现数，诊断的两种重叠条件不是重复实现。',
            '', 'out_battery2 共 216 条，9 个配置各 24 条。低粒数与零位移来自 floor 批，采样比较并入 delta 批的 40×300 基准一次。六个采样配置的 15 对交集见 JSON。原脚本仅检查排序首对。种子互异不能证明独立性。anchor.log 和 b2_n.log 含早期报错或中断，核对依据为现存分片、汇总和正式报告。',
            '', '逐条核对 (DRIFT0 - FULL) / max(DRIFT0, 1e-6) 与存储 gain、delta_est / (-δ) 与正位移 ratio，零位移 ratio 缺失。werr_tv 和 werr_static 对应 werr_full 和 werr_d0。SE 用样本标准差除以样本量平方根，差值 SE 平方相加后开方，表 S1 先同种子作差。中位数 SE 用 1.253 × 1.4826 × MAD / √m。斜率按式 12，TOST 用 1.645。比较时仅在最终显示位舍入，JSON 保留完整精度。',
            '', '参照列逐项转录自 V2 主稿、V1 补充及标注的正式报告或日志。相同数字在摘要、讨论和结论等处重复时合并列示。补充材料有 S1 至 S10 十节，实际只有表 S1 至 S4。外部文献数字不属拟合输出。','',
            '## 判定与例外','', '、'.join(f'{k} {n} 项' for k,n in a['counts'].items())+'。计数包括正式报告和日志对照，不能当作独立实验数。','',
            '表 5 与 S7 的早期比较可用中间舍入解释，无法确定原计算步骤。B 从 40 至 80 的完整精度变化仍支持主表所列的 +0.000。','']
    lines+=precision_lines(a)
    for title,entries in [('例外明细',[c for c in a['checks'] if c['status']!=OK]),('逐项核对',a['checks'])]:
        lines += ['### '+title,'','|位置|项目|原文或报告|重算|来源组|判定|说明|','|---|---|---:|---:|---|---|---|']
        for c in entries:
            v=c['recomputed']
            val='未存或不足' if v is None else f'{v:.10g}' if isinstance(v,float) else v
            lines.append('|'+ '|'.join([c['location'],c['item'],c['reported'],val,c['group'],c['status'],c['note']])+'|')
        lines.append('')
    lines+=['## 表 1、S1、S2 的配置与公式复核','',
            '下列核查从源代码读取常量或据此推导。它们不能证明每次运行都实际执行到指定轮数，故不计入 NPZ 判定总数。来源为 '+ '、'.join(a['design']['sources'])+'。','',
            '|项目|原文|按代码核算|判定|','|---|---:|---:|---|']
    for d in a['design']['items']:
        lines.append(f"|{d['item']}|{d['reported']}|{d['recomputed']:.10g}|{d['status']}|")
    lines+=['','## 来源组索引' ,'', '以下路径相对于 battery1，代码按文件名查找。每个组列首末路径和总数，组内可不连续。精确文件清单逐项内嵌于 verification_summary.json 的 checks[].sources 及 groups。','']
    for gid,files in a['groups'].items():
        lines.append(f'- {gid}（{len(files)}）'+('，…，'.join([files[0],files[-1]]) if len(files)>2 else '、'.join(files) or '无对应输入'))
    return '\n'.join(lines)+'\n'


def main():
    a,points=audit()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'realization_values_fig345.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=points[0],lineterminator='\n')
        w.writeheader()
        w.writerows(points)
    (OUT/'verification_summary.json').write_text(json.dumps(a,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')
    (OUT/'REPORT_VERIFICATION_NPZ_ZH.md').write_text(markdown(a),encoding='utf-8')
    print('NPZ:',len(a['keys']),'checks:',a['counts'],'points:',Counter(p['figure'] for p in points))
    assert all(a['aggregates'].values()) and all(d['status']==OK for d in a['design']['items'])


if __name__=='__main__':
    main()
