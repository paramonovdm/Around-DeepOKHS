"""Plots of actual test errors and learning progress, using saved CSV files."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from papers_dk import DEFAULT,CASES

INK,GRAY,BLUE,DEEP,ALT = '#17344b','#62788b','#3165a0','#008478','#c0522b'
plt.rcParams.update({'font.size':11,'text.color':INK,'axes.edgecolor':'#c0cbd3','axes.labelcolor':INK,
                     'xtick.color':INK,'ytick.color':INK,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.axisbelow':True,'axes.titleweight':'bold','axes.titlepad':11})


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(root,name,fig):
    fig.savefig(root/(name+'.png'),bbox_inches='tight',pad_inches=.2,dpi=165)
    plt.close(fig)


def koopman(root):
    d = rows(root/'koopman.csv')[1:]
    fig,ax = plt.subplots(figsize=(9,4.5))
    x = np.arange(3)
    for offset,key,label,col,mark in [(-.10,'original','До калибровки',GRAY,'o'),
                                       (0,'author_mse','DeepKoopman',ALT,'s'),
                                       (.10,'deep','Полная Deep OKHS',DEEP,'D')]:
        ax.scatter(x+offset,[float(r[key]) for r in d],color=col,s=65,label=label,marker=mark,zorder=4)
    for j,r in enumerate(d):
        a,b = float(r['author_mse']),float(r['deep'])
        ax.annotate('',(j+.1,b),(j,a),arrowprops=dict(arrowstyle='->',color=INK,alpha=.6))
        ax.text(j+.145,np.sqrt(a*b),f"{round(a/b):,}×".replace(',',' '),color=DEEP,weight='bold')
    ax.set(yscale='log',xticks=x,xticklabels=['Маятник','Поток на аттракторе','Поток вне аттрактора'],
           ylabel='MSE первых 30 шагов',xlim=(-.43,2.52),ylim=(2e-9,3e-4))
    ax.grid(axis='y',alpha=.22)
    ax.set_title('Во сколько раз снизилась ошибка относительно DeepKoopman',loc='left')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.12),frameon=False,ncol=3)
    save(root,'koopman',fig)


def filter_plot(root):
    fig,axes = plt.subplots(1,2,figsize=(10,4.5),sharey=True)
    for task,ax,title in zip(('Reconstruction','Extrapolation'),axes,['Новые начальные состояния','Прогноз за пределы обучения']):
        options = [(f,l,c) for f,l,c in [('filter','Deep OKHS, q = 0,8',DEEP),('matched','Deep OKHS, q от NFDE',BLUE),
                                         ('NFDE','NFDE авторов',ALT),('ordinary','Deep OKHS, q = 1',GRAY)]]
        for j,(f,label,col) in enumerate(options):
            if f=='NFDE':
                results = [float(rows(root/'input'/'logs'/f'FDELowPassFilter{task}_without_time'/f'FDE_{s}.csv')[99]['test']) for s in (0,8,42,98)]
            else:
                results = [float(r['mse']) for r in rows(root/(f+'_seeds.csv')) if r['task']==task]
            ax.scatter(j+np.linspace(-.12,.12,4),results,color=col,s=34,alpha=.69)
            ax.hlines(np.mean(results),j-.28,j+.28,color=col,lw=3.0,label=label)
        ax.set_xticks(range(4),['Наш метод\nq = 0,8','Наш метод\nq от NFDE','NFDE','Наш метод\nq = 1'],fontsize=9.5)
        ax.set_title(title,fontsize=12)
        ax.set_yscale('log')
        ax.set_xlim(-.5,3.5)
        ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('MSE на тесте')
    fig.text(.5,-.045,'Точки показывают четыре запуска, черта — среднюю ошибку. Ниже — лучше.',ha='center',fontsize=10)
    save(root,'filter',fig)


def training(root):
    fig,axes = plt.subplots(1,2,figsize=(10.3,4.5))
    for name,title,col in zip(CASES,['Дискретный спектр','Маятник','Поток на аттракторе','Поток вне аттрактора'],[GRAY,BLUE,DEEP,ALT]):
        for ax,part,step in zip(axes,['encoder','joint'],['epoch','iteration']):
            d = rows(root/'dk'/name/part/'history.csv')
            y = np.array([float(r['validation_mse']) for r in d])
            x = np.array([int(r[step]) for r in d])
            if part=='joint':
                y = y/y[0]
            ax.plot(x,y,label=title,color=col,marker='.',lw=1.6)
            ax.scatter(x[y.argmin()],y.min(),s=48,facecolor='white',edgecolor=col,zorder=3)
            ax.grid(alpha=.14)
    axes[0].set(yscale='log',ylabel='MSE на валидации',xlabel='Эпоха')
    axes[0].set_title('Обучение энкодера',loc='left')
    axes[1].set(yscale='log',ylabel='MSE относительно шага 0',xlabel='Шаг оптимизатора')
    axes[1].set_title('После калибровки',loc='left')
    fig.subplots_adjust(wspace=.30)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,-.04),frameon=False,ncol=2,fontsize=10)
    save(root,'training',fig)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    root = p.parse_args().root
    koopman(root)
    filter_plot(root)
    training(root)
