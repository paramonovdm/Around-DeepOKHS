"""Paired summaries and checks from noise_comparison.py runs."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from noise_comparison import OUT, METHODS, JOBS, LEVELS, write, CASES

LABELS=['Deep OKHS','Исходная Deep OKHS','OKHS','Kernel DMD','DMD','EDMD',
        'DMD по истории','EDMD по истории','Ridge','Ядерная регрессия RBF']
NAMES=['Линейная','Логистическая','Квадратичная','Лотка–Вольтерра','Маятник','Ван дер Поль','Стюарт–Ландау']


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def summary(out):
    rows=read(out/'primary.csv')
    assert len(rows)==len(JOBS)*len(METHODS)*12
    data={(r['case'],int(r['seed']),r['kind'],float(r['pct']),r['method']):
          [float(r[k]) for k in ['shift','rmse','p95_shift']] for r in rows}
    def extract(kind,pct):
        return np.array([[data[c,s,kind,pct,k] for c,s in JOBS] for k in METHODS])
    def per_case(a):
        return np.median(a.reshape(len(METHODS),len(CASES),3,-1),axis=2)
    clean=extract('all',0)
    summary,systems=[],[]
    for kind in ('all','ar90','bias','spike'):
        for pct in (LEVELS if kind=='all' else (1.,5.)):
            a=extract(kind,pct)
            b=per_case(a)
            for j,name in enumerate(METHODS):
                shift,err,p95=np.median(a[j],axis=0)
                win=(a[0]<a[j]).sum(0)
                cw=(b[0]<b[j]).sum(0)
                summary.append(dict(kind=kind,pct=pct,method=name,shift=shift,rmse=err,
                    delta=np.median(a[j,:,1]-clean[j,:,1]),p95_shift=p95,
                    deep_lower_shift=win[0],deep_lower_error=win[1],
                    systems_deep_lower_shift=cw[0],systems_deep_lower_error=cw[1]))
                for i,c in enumerate(CASES):
                    systems.append(dict(case=c,kind=kind,pct=pct,method=name,
                                        shift=b[j,i,0],rmse=b[j,i,1],p95_shift=b[j,i,2]))
    write(out/'summary.csv',summary)
    write(out/'systems.csv',systems)
    # Each resampled trajectory carries all 32 draws and all methods with it.
    rng=np.random.default_rng(270126)
    boot=[]
    for c,s in JOBS:
        with np.load(out/'runs'/f'primary-{c}-{s}.npz') as f:
            sq=np.array([f[f'{key}_all_1'] for key in METHODS])
        weights=rng.multinomial(256,np.full(256,1/256),size=2000)/256
        boot.append(100*np.sqrt(weights@sq.reshape(-1,256).T).reshape(2000,len(METHODS),2))
    boot=np.array(boot)
    v=extract('all',1.)
    diff=np.median(v[0]-v,axis=1)
    lo,hi=np.quantile(np.median(boot[:,:,:1]-boot,axis=0),[.025,.975],axis=0)
    write(out/'paired.csv',[dict(method=name,metric=key,deep_minus_method=diff[j,k],
        lo=lo[j,k],hi=hi[j,k]) for j,name in enumerate(METHODS) if j
          for k,key in enumerate(('shift','rmse'))])
    return extract,per_case(v)


def extra(out):
    rows=read(out/'training.csv')
    vals={(r['case'],int(r['seed']),r['method'],float(r['train']),float(r['pct'])):
          float(r['rmse']) for r in rows}
    result=[]
    for key in dict.fromkeys(r['method'] for r in rows):
        def errors(train,pct):
            return np.array([vals[c,s,key,train,pct] for c,s in JOBS])
        for train in (0,1,5):
            for pct in (0,1,5):
                a=errors(train,pct)
                ref=errors(0,pct)
                result.append(dict(method=key,train=train,test=pct,rmse=np.median(a),
                          ratio=np.median(a/ref),delta=np.median(a-ref),improved=int(sum(a<ref))))
    write(out/'training_summary.csv',result)
    groups={}
    for row in read(out/'external.csv'):
        k=tuple(row[i] for i in ('case','split','h','pct','method'))
        groups.setdefault(k,[]).append([float(row[x]) for x in ('shift','rmse')])
    output=[]
    for (c,z,h,p,m),v in groups.items():
        assert len(v)==3
        a,b=np.median(v,axis=0)
        output.append(dict(case=c,split=z,h=h,pct=p,method=m,shift=a,rmse=b,
                           failed=sum(not np.isfinite(t) for _,t in v)))
    write(out/'external_summary.csv',output)


def plots(out,extract,b):
    ink='#1a344b'
    plt.rcParams.update({'font.size':11,'text.color':ink,'axes.labelcolor':ink,
        'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,
        'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,
        'xtick.major.size':0,'ytick.major.size':0})
    colors=['#00786C','#788FA6','#788FA6','#788FA6','#788FA6','#788FA6',
            '#788FA6','#788FA6','#788FA6','#BA5119']
    fig,ax=plt.subplots(1,2,figsize=(11.2,5.55))
    fig.subplots_adjust(left=.235,right=.975,top=.78,bottom=.11,wspace=.12)
    fig.text(.025,.925,'Шум 1% во всей истории, включая первое измерение',fontsize=16,weight='bold')
    fig.text(.025,.866,'Медианы по 21 запуску  ·  % масштаба данных  ·  меньше — лучше  ·  логарифмические шкалы')
    med=np.median(extract('all',1),axis=1)
    idx=np.argsort(med[:,1])
    for j,a in enumerate(ax):
        a.set_xscale('log')
        a.grid(axis='x',color='#DEE5EB')
        a.set_title(['Изменение прогноза','Ошибка относительно будущего'][j],
                    fontsize=12,weight='bold',loc='left',pad=11)
        a.set_ylim(9.6,-.6)
        a.set_yticks(range(10),[LABELS[i] for i in idx] if j==0 else ['']*10)
        x=med[:,j]
        a.set_xlim(x.min()*.7,x.max()*3.4)
        for n,i in enumerate(idx):
            a.scatter(x[i],n,c=colors[i],s=70,zorder=3)
            a.annotate(f'{x[i]:.3g}'.replace('.',','),(x[i],n),(8,0),va='center',
                       textcoords='offset points',weight='bold',color=ink if colors[i]=='#788FA6' else colors[i])
            if not j and i in (0,9):
                a.get_yticklabels()[n].set(weight='bold',color=colors[i])
        a.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'.replace('.',',')))
        a.minorticks_off()
    fig.savefig(out/'comparison.png',dpi=155)
    plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11.3,4.95))
    fig.subplots_adjust(left=.155,right=.97,top=.77,bottom=.14,wspace=.25)
    fig.text(.025,.92,'Deep OKHS и регрессия RBF по одной и той же истории',fontsize=15,weight='bold')
    fig.text(.025,.855,'Независимый шум 1%  ·  медианы трёх запусков на систему  ·  логарифмические шкалы')
    for j,a in enumerate(ax):
        a.set_xscale('log')
        a.grid(axis='x',color='#DEE5EB')
        a.set_title(['Изменение прогноза, %','Ошибка относительно будущего, %'][j],fontsize=11.5,weight='bold',loc='left')
        a.set_yticks(range(7),NAMES if j==0 else ['']*7)
        a.set_ylim(6.5,-.5)
        a.hlines(range(7),b[0,:,j],b[-1,:,j],color='#CBD7DF',lw=2)
        for i,marker in [(0,'o'),(-1,'D')]:
            a.scatter(b[i,:,j],range(7),c=colors[i],marker=marker,s=112 if i==0 else 40,label=LABELS[i],zorder=3,
                      edgecolor='white',linewidth=.6)
        a.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'.replace('.',',')))
        a.minorticks_off()
    ax[0].legend(ncol=2,loc='upper left',bbox_to_anchor=(.18,-.09),frameon=False)
    fig.savefig(out/'systems.png',dpi=155)
    plt.close(fig)


    fig,axes=plt.subplots(1,2,figsize=(11.2,5))
    fig.subplots_adjust(left=.08,right=.98,top=.74,bottom=.19,wspace=.19)
    fig.text(.02,.92,'Как растёт ошибка при усилении шума',fontsize=15,weight='bold')
    fig.text(.02,.85,'По горизонтали — стандартное отклонение шума, % масштаба канала. Обе шкалы логарифмические.')
    levels=np.array(LEVELS[1:])
    values=np.array([np.median(extract('all',p),axis=1) for p in levels])
    for j,a in enumerate(axes):
        for i,color,marker in [(0,'#00786C','o'),(9,'#BA5119','D'),(4,'#5D7497','s'),(5,'#925498','^'),(2,'#897736','v')]:
            a.loglog(levels,values[:,i,j],color=color,marker=marker,lw=2 if i in (0,9) else 1.4,
                     label=LABELS[i],ms=5)
        a.set_title(['Изменение прогноза, %','Ошибка относительно будущего, %'][j],fontsize=12,weight='bold')
        a.grid(color='#DFE7EA')
        a.set_xticks(levels,['0,1','1','5','10','20'])
        a.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'.replace('.',',')))
        a.minorticks_off()
    axes[0].legend(ncol=5,loc='lower left',bbox_to_anchor=(.02,-.356),frameon=False,columnspacing=1.25)
    fig.savefig(out/'levels.png',dpi=155)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    out=parser.parse_args().out
    extra(out)
    plots(out,*summary(out))
