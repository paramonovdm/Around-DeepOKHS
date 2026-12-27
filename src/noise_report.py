"""Rebuild summary, conditional bootstrap and figures from saved experiments."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from noise_fit import DEFAULT, CASES, LEVELS,FIT_LEVELS
from bench_score import write

LABELS = ('Линейное','Логистическое','Квадратичное','Лотка–Вольтерра','Маятник',
          'Ван дер Поль','Стюарт–Ландау')
COLORS = ('#2c6aab','#b13b1f','#8d55b9','#118178','#c6840f','#596574','#c34179')
BLUE,RED,TEAL = COLORS[0],COLORS[1],COLORS[3]


def read(root,name):
    with (root/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def values(rows,col,**sel):
    return np.array([float(r[col]) for r in rows if all(
        (r[k]==v if isinstance(v,str) else float(r[k])==v) for k,v in sel.items())])


def summary(root):
    rows = read(root,'archive')
    result = []
    rng = np.random.default_rng(97203)
    for case in CASES:
        counts = rng.multinomial(256,np.full(256,1/256),size=(3,1000))
        for pct in LEVELS:
            errors = np.stack([np.load(root/'draws'/f'archive-{case}-{s}.npz')[
                               f'errors_0_{pct:g}'] for s in (41,53,67)])
            # Resample entire trajectories, keeping all +/- draws and all times paired.
            boot = np.median(100*np.sqrt((counts@errors.swapaxes(1,2))/256),axis=0)
            r = dict(case=case,pct=pct)
            for i,k in enumerate(['shift','rmse']):
                v = values(rows,k,case=case,pct=pct,kind='all')
                np.testing.assert_allclose(v,100*np.sqrt(errors[:,i].mean(1)),atol=1e-11)
                r[k] = np.median(v)
                r[k+'_min'],r[k+'_max'] = min(v),max(v)
                r[k+'_lo'],r[k+'_hi'] = np.quantile(boot[:,i],[.025,.975])
            for key in ('good_steps','p95_shift','over10','bad'):
                r[key] = np.median(values(rows,key,case=case,pct=pct,kind='all'))
            result.append(r)
    write(root/'summary.csv',result)
    return result


def draw(root):
    s = summary(root)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                        'axes.edgecolor':'#afbac7','axes.titleweight':'bold','axes.axisbelow':True})
    fig,ax = plt.subplots(1,2,figsize=(12.8,5.4),layout='constrained')
    levels = LEVELS[1:]
    for i,c in enumerate(CASES):
        ax[0].plot(levels,values(s,'shift',case=c)[1:]/levels,'o-',ms=4,
                   label=LABELS[i],color=COLORS[i])
    ax[0].set(xscale='log',ylim=(-.04,1.35),xlabel='Шум в истории, % масштаба данных',
              ylabel='Изменение прогноза / уровень шума',title='Насколько усиливается шум')
    ax[0].set_xticks(levels,['0,001','0,01','0,1','1','5','10','20'])
    ax[0].axhline(1,ls=':',color='black',lw=1)
    ax[0].grid(alpha=.2)
    ax[0].legend(loc='upper center',bbox_to_anchor=(.5,-.16),ncol=3,framealpha=.94,fontsize=8)
    y = np.arange(len(CASES))
    for j,(p,col) in enumerate([(0,BLUE),(1,TEAL),(5,RED)]):
        v = values(s,'rmse',pct=p)
        bars = ax[1].barh(y+.23*(j-1),v,.22,color=col,label=f'Шум {p}%')
        ax[1].bar_label(bars,labels=[f'{z:.2f}'.replace('.',',') if z>=.01 else '<0,01' for z in v],
                        padding=3,fontsize=8)
    ax[1].set(yticks=y,yticklabels=LABELS,xlim=(0,18.5),xlabel='Нормированная RMSE, %',
              title='Ошибка относительно истинного решения')
    ax[1].invert_yaxis()
    ax[1].legend(frameon=False,loc='upper right')
    ax[1].grid(axis='x',alpha=.22)
    fig.savefig(root/'noise.png',dpi=165)
    plt.close(fig)
    e = read(root,'external')
    b = read(root,'boundary')
    fig,ax = plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    for k,label,col,ls in [('adaptive','Повторный выбор пары',RED,'-'),
                          ('fixed','Исходная пара',TEAL,'--'),('full','Полная модель',BLUE,'-')]:
        ax[0].plot(values(b,'step'),values(b,k),ls,color=col,label=label,lw=2)
    ax[0].set(yscale='log',xlabel='Число делений отрезка между стартами пополам',
              ylabel='Расстояние между прогнозами, %',title='Лоренц  ·  граница выбора пары')
    ax[0].legend(frameon=False,fontsize=9)
    for j,(m,label,col) in enumerate([('full','Полная модель',BLUE),
                                     ('omit_leading','Без растущей моды',RED)]):
        v = [np.median(values(e,'native_mse',case='pendulum',method=m,h=h,pct=1)) for h in (50,200)]
        bars = ax[1].bar(np.arange(2)+(j-.5)*.32,v,.32,label=label,color=col)
        ax[1].bar_label(bars,labels=[f'{z:,.3g}'.replace(',',' ').replace('.',',') if z<1e4
                                     else f'{z:,.0f}'.replace(',',' ') for z in v],padding=4)
    ax[1].set(yscale='log',xticks=[0,1],xticklabels=['50 шагов','200 шагов'],
              ylim=(.1,5e6),ylabel='MSE в исходных единицах',title='Маятник  ·  шум в старте 1%')
    ax[1].legend(frameon=False,loc='upper left',fontsize=9)
    for a in ax:
        a.grid(axis='y',alpha=.22)
    fig.savefig(root/'modes.png',dpi=165)
    plt.close(fig)
    a = read(root,'history')
    fig,axs = plt.subplots(1,2,figsize=(11.5,4.5),layout='constrained')
    for axis,cols,label in zip(axs,[(0,.1,1,5,20)]*2,
                          ['По отношению к чистому обучению','По отношению к чистому тесту']):
        mat = []
        for train in FIT_LEVELS:
            row = []
            for test in cols:
                ref = dict(train=0,pct=test) if axis is axs[0] else dict(train=train,pct=0)
                v = values(a,'rmse',train=train,pct=test)/values(a,'rmse',**ref)
                row.append(np.median(v))
            mat.append(row)
        img = axis.imshow(np.log2(mat),vmin=-2,vmax=2,cmap='RdBu_r',aspect='auto')
        for (i,j),u in np.ndenumerate(mat):
            axis.text(j,i,f'{u:.2f}×'.replace('.',','),ha='center',va='center',
                      color='white' if abs(np.log2(u))>1.25 else '#1c2f42')
        ticks = ['0','0,1','1','5','20']
        axis.set(xticks=range(5),yticks=range(5),xticklabels=ticks,yticklabels=ticks,
                 title=label,xlabel='Шум при прогнозировании, %',ylabel='Шум при обучении, %')
    fig.savefig(root/'training.png',dpi=165)
    plt.close(fig)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    draw(p.parse_args().root)
