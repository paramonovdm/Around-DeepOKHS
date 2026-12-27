"""Aggregate all repetitions and plot the four primary tasks."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from bench_score import write
from primary_fit import DEFAULT, BUDGETS

BLUE,ORANGE,TEAL,GREY = '#2555a0','#bb4a19','#007c71','#626e80'


def read(root,name):
    with (root/f'{name}.csv').open() as f:
        return list(csv.DictReader(f))


def summary(root):
    result = []
    for task in ('ode','noise','drop','dojo','ham','mg','modes'):
        rows = read(root,task)
        stats = dict(ode=['success'],noise=['success'],drop=['success'],dojo=['benchmark_mse'],
                     ham=['mse','drift'],mg=['smape'],modes=['mse'])[task]
        groups = defaultdict(list)
        for r in rows:
            case = 'all' if task in ('ode','noise','drop','mg') else r['case']
            method = r['method'] if task!='modes' else r['choice']+r['rank']
            for metric in stats:
                groups[case,r.get('split','test'),int(r['h']),method,metric].append(r)
        for (case,split,h,method,metric),group in groups.items():
            if metric=='success':
                seeds = sorted(set(r['seed'] for r in group))
                vals = [sum(int(r[metric]) for r in group if r['seed']==s) for s in seeds]
                assert len(group)==63*len(seeds)
            else:
                vals = [float(r[metric]) for r in group]
            result.append(dict(task=task,case=case,split=split,h=h,method=method,metric=metric,
                               runs=len(vals),mean=np.mean(vals),median=np.median(vals),
                               minimum=min(vals),maximum=max(vals),
                               failures=sum(int(r['failed']) for r in group),total=len(group)))
    write(root/'summary.csv',result)
    return {(r['task'],r['case'],r['split'],r['h'],r['method'],r['metric']):
            r['mean' if r['task']=='mg' else 'median'] for r in result}


def draw(root):
    val = summary(root)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.titleweight':'bold','axes.axisbelow':True,'axes.edgecolor':'#bdc7d4'})
    fig,ax = plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    x = np.arange(3)
    for j,(m,c) in enumerate([('Deep',BLUE),('DMD',GREY),('EDMD',TEAL),('SINDy',ORANGE)]):
        y = [val[g,'all','test',149,m,'success'] for g in ('ode','noise','drop')]
        bars = ax[0].bar(x+(j-1.5)*.2,y,.18,color=c,label='Deep OKHS' if m=='Deep' else m)
        ax[0].bar_label(bars,fontsize=9,padding=2,fmt='%g')
    ax[0].set(xticks=x,xticklabels=['Чистые','Шум 5%','Пропуски 50%'],ylim=(0,30),
              ylabel='Систем с R² > 0,9 из 63',title='ODEBench  ·  новый старт')
    ax[0].legend(loc='upper center',ncol=4,fontsize=9,frameon=False)
    ax[0].grid(axis='y',alpha=.2)
    for j,(m,c) in enumerate([('Deep',BLUE),('mean',GREY),('ESN',TEAL),('LSTM',ORANGE)]):
        y = [val['mg','all','test',h,m,'smape'] for h in (10,75,750)]
        bars = ax[1].bar(x+(j-1.5)*.2,y,.18,color=c,
                         label={'Deep':'Deep OKHS','mean':'Среднее'}.get(m,m))
        ax[1].bar_label(bars,fontsize=8,padding=2,fmt='%.1f')
    ax[1].set(xticks=x,xticklabels=['10 шагов','75 шагов','750 шагов'],
              ylabel='Средняя sMAPE, %',title='Mackey–Glass  ·  без подсказок')
    ax[1].set_ylim(0,ax[1].get_ylim()[1]*1.2)
    ax[1].legend(loc='upper center',ncol=4,fontsize=9,frameon=False)
    ax[1].grid(axis='y',alpha=.2)
    fig.savefig(root/'transfer.png',dpi=160)
    plt.close(fig)
    fig,axs = plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for j,(case,label) in enumerate([('lds','Линейная система'),('lorenz','Лоренц'),('lv','Лотка–Вольтерра')]):
        a = axs[0,j]
        for method,split,c,ls in [('Deep','id',BLUE,'-'),('Deep','ood',ORANGE,'-'),
                                   ('DMD','id',GREY,'--'),('DMD','ood',TEAL,'--')]:
            y = [val['dojo',case+'_'+str(n),split,39,method,'benchmark_mse'] for n in BUDGETS]
            a.plot(range(5),y,ls+'o',color=c,ms=4,label=('Deep OKHS' if method=='Deep' else method)+
                   (' внутри' if split=='id' else ' вне'))
        a.set(yscale='log',xticks=range(5),xticklabels=BUDGETS,xlabel='Траекторий для обучения',title=label)
        if j==0:
            a.set_ylabel('DynaDojo   ·   MSE')
        if j==2:
            y = [val['dojo',f'lv_{n}','continuous',39,'Deep','benchmark_mse'] for n in BUDGETS]
            line, = a.plot(range(5),y,'D:',ms=4,color='#803c94')
            a.legend([line],['Deep OKHS без округления'],loc='lower left',fontsize=8)
        a.grid(alpha=.22)
    axs[0,0].legend(ncol=2,fontsize=8,loc='upper right',framealpha=.92)
    for j,(case,label) in enumerate([('spring','Пружина'),('pendulum','Маятник'),('double','Двойной маятник')]):
        a = axs[1,j]
        for m,c in [('Deep',BLUE),('DMD',GREY),('EDMD',TEAL),('last',ORANGE)]:
            y = [val['ham',case,'test',h,m,'mse'] for h in (10,50,200)]
            a.plot(range(3),y,'o-',ms=4,color=c,label={'Deep':'Deep OKHS','last':'Старт'}.get(m,m))
        a.set(yscale='log',xticks=range(3),xticklabels=['10','50','200'],xlabel='Шагов прогноза',title=label)
        if j==0:
            a.set_ylabel('Механика   ·   MSE')
            a.legend(fontsize=8,ncol=2,loc='center',framealpha=.92)
        a.grid(alpha=.22)
    fig.savefig(root/'dynamics.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    draw(p.parse_args().root)
