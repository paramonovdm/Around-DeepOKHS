"""Render diagnostics from the saved M4 and ETTh test scores."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from extra_fit import DEFAULT,ETT,HORIZONS
from extra_score import MODEL

INK = '#182f47'
DEEP = '#bc4125'
SEA = '#007c77'
GRAY = '#687e90'
plt.rcParams.update({'font.size':11,'text.color':INK,'axes.labelcolor':INK,'axes.edgecolor':'#bdc9d4',
                     'xtick.color':INK,'ytick.color':INK,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.titleweight':'bold','axes.titlepad':13,'axes.axisbelow':True})


def rows(root,name):
    with (root/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def save(root,name,fig):
    fig.savefig(root/(name+'.png'),bbox_inches='tight',pad_inches=.21,dpi=160)
    plt.close(fig)


def ett_plot(root):
    scores = rows(root,'ett')
    fig,axes = plt.subplots(1,2,figsize=(10.4,4.65))
    x = np.arange(4)
    for ax,name in zip(axes,ETT):
        for m,color,label,marker in [(MODEL,DEEP,MODEL,'o'),('daily',GRAY,'Повтор суток','s'),
                                     ('iTransformer',SEA,'iTransformer','D')]:
            series = {int(r['horizon']):float(r['mse']) for r in scores if r['dataset']==name and r['model']==m}
            y = [series[h] for h in HORIZONS]
            ax.plot(x,y,marker=marker,ms=6,lw=2.2,color=color,label=label)
        ax.set_xticks(x,[str(h) for h in HORIZONS])
        ax.set_xlabel('Горизонт, часы')
        ax.set_title(name+('   ·   логарифмическая шкала' if name==ETT[1] else ''),fontsize=12,loc='left')
        ax.set_ylabel('MSE')
        ax.grid(alpha=.2)
        if name==ETT[1]:
            ax.set_yscale('log')
            ax.set_ylim(.16,7e6)
        else:
            ax.set_ylim(0,3.2)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,-.065))
    fig.subplots_adjust(wspace=.30,bottom=.18)
    save(root,'ett',fig)


def competition(root):
    rows_all = sorted(rows(root,'m4'),key=lambda r:float(r['owa']))
    names = {'118':'ES-RNN (№ 118)','sNaive':'Повтор суток','Naive':'Последнее значение'}
    fig,ax = plt.subplots(figsize=(8.5,4.7))
    vals = [float(r['owa']) for r in rows_all]
    colors = [DEEP if r['model']==MODEL else GRAY if r['model']=='Naive2' else SEA for r in rows_all]
    bars = ax.barh(range(len(vals)),vals,height=.6,color=colors)
    ax.set_yticks(range(len(vals)),[names.get(r['model'],r['model']) for r in rows_all])
    ax.bar_label(bars,fmt='%.3f',padding=5,fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0,1.14*max(vals))
    ax.set_xlabel('OWA   ·   меньше — лучше')
    ax.set_title('M4 Hourly   ·   414 рядов, прогноз на 48 часов',loc='left')
    ax.axvline(1,color=INK,lw=1,ls='--')
    ax.grid(axis='x',alpha=.15)
    save(root,'m4',fig)
    tab = {(r['case'],r['model']):float(r['smape']) for r in rows(root,'m4_detail')}
    fig,axes = plt.subplots(1,2,figsize=(9.6,4.55))
    for ax,m,title in zip(axes,['sNaive','118'],['Повтор суток','ES-RNN']):
        x = np.array([tab[f'H{i}',m] for i in range(1,415)])
        y = np.array([tab[f'H{i}',MODEL] for i in range(1,415)])
        limit = max(x.max(),y.max())*1.06
        ax.plot([0,limit],[0,limit],lw=1,c=INK,ls='--')
        for mask,color in [(y>=x,GRAY),(y<x,SEA)]:
            ax.scatter(x[mask],y[mask],s=15,c=color,edgecolor='none',alpha=.68)
        ax.set(xlim=(0,limit),ylim=(0,limit),xlabel=title+' · sMAPE, %',ylabel='Deep OKHS · sMAPE, %')
        ax.set_title(f'Побед Deep OKHS — {sum(y<x)} из 414',loc='left',fontsize=11)
        ax.grid(alpha=.15)
    fig.subplots_adjust(wspace=.32)
    save(root,'paired',fig)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--ett-only',action='store_true')
    args = p.parse_args()
    ett_plot(args.root)
    if not args.ett_only:
        competition(args.root)
