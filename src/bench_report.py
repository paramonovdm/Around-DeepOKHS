"""Render benchmark plots and the full paired comparison from the saved scores."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from bench_fit import DEFAULT
from bench_score import STAGES,LOCAL

INK = '#142d42'
OURS = '#c74528'
TEAL = '#087b76'
GRAY = '#657a90'
BLUE = '#3864a6'
NAMES = {'joint':'Deep OKHS · полный','calibrated':'После калибровки','original':'До калибровки',
         'recursive':'Блоки по 30','mean':'Среднее прошлого','last':'Последнее значение',
         'NBEATSModel':'N-BEATS','NHiTSModel':'N-HiTS','RNNModel':'RNN','TransformerModel':'Transformer',
         'LinearRegressionModel':'Линейная регрессия','RandomForest':'Random Forest'}
plt.rcParams.update({'font.size':11,'text.color':INK,'axes.labelcolor':INK,'axes.edgecolor':'#cbd4db',
                     'xtick.color':INK,'ytick.color':INK,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.titleweight':'bold','axes.titlepad':13,'axes.axisbelow':True})


def rows(root,name):
    with (root/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def save(fig,root,name):
    fig.savefig(root/(name+'.png'),dpi=160,bbox_inches='tight',pad_inches=.21)
    plt.close(fig)


def compare(root,summary):
    lines = ['# dysts · 200 шагов','',
             'Меньше sMAPE — лучше. В последней колонке сначала число побед полной Deep OKHS, затем ничьи и поражения. Для каждой строки используем общие системы. Варианты Deep OKHS представлены медианой трёх запусков.','']
    for group,title in [('all','Все доступные системы'),('no_pca','Без PCA'),('common','Одни и те же системы для всех моделей')]:
        s = sorted([v for v in summary if v['group']==group and v['horizon']=='200'],key=lambda v:float(v['median']))
        lines.extend(['## '+title,'','| Модель | Источник | Систем | Медиана | Среднее | Медиана полной на тех же системах | В / Н / П |',
                      '|---|---|---:|---:|---:|---:|---:|'])
        for v in s:
            m = v['model']
            name = NAMES.get(m,m)
            origin = 'наш запуск' if m in LOCAL+STAGES else 'архив dysts'
            counts = ' / '.join(v[k] for k in ('joint_wins','ties','joint_losses')) if m!='joint' else '—'
            lines.append(f"| {name} | {origin} | {v['n']} | {float(v['median']):.2f} | {float(v['mean']):.2f} | {float(v['joint_median']):.2f} | {counts} |")
        lines.append('')
    (root/'TABLES.md').write_text('\n'.join(lines))
    selected = ['NBEATSModel','NHiTSModel','RNNModel','NVAR','VAR','EDMD','ESN','joint','DMD','calibrated','last','mean']
    s = sorted([v for v in summary if v['group']=='all' and v['horizon']=='200' and v['model'] in selected],
               key=lambda v:float(v['median']))
    fig,ax = plt.subplots(figsize=(9,5.3))
    vals = [float(v['median']) for v in s]
    colors = [OURS if v['model']=='joint' else GRAY if v['model'] in LOCAL+STAGES else TEAL for v in s]
    b = ax.barh(range(len(s)),vals,color=colors,height=.64)
    ax.set_yticks(range(len(s)),[NAMES.get(v['model'],v['model']) for v in s])
    ax.bar_label(b,fmt='%.2f',padding=5,fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0,147)
    ax.grid(axis='x',alpha=.2)
    ax.set_title('dysts  ·  133 системы, прогноз на 200 шагов',loc='left')
    ax.set_xlabel('Медиана sMAPE, %    ·    меньше — лучше')
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c,label=l) for c,l in [(TEAL,'Архив dysts'),(GRAY,'Наши контрольные модели'),(OURS,'Полная Deep OKHS')]],
              ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.46,-.14),fontsize=10)
    save(fig,root,'comparison')


def horizons(root,summary):
    fig,ax = plt.subplots(figsize=(9.5,5.1))
    for m,color,style in [('original',GRAY,'--'),('joint',OURS,'-'),('VAR',BLUE,'-'),
                          ('NVAR','#75529b','-'),('NBEATSModel',TEAL,'-')]:
        s = [v for v in summary if v['group']=='all' and v['model']==m]
        ax.plot([int(v['horizon']) for v in s],[float(v['median']) for v in s],style,marker='o',ms=4,
                color=color,lw=2.5 if m=='joint' else 1.8,label=NAMES.get(m,m))
    ax.axvline(30,color=INK,lw=1,ls=':')
    ax.text(33,113,'Горизонт обучения',fontsize=10)
    ax.set(xlim=(0,202),ylim=(0,123),xticks=[1,10,20,30,50,75,100,125,150,175,200],
           xlabel='Сколько первых шагов прогноза включено в оценку',ylabel='Медиана sMAPE, %')
    ax.grid(alpha=.19)
    ax.legend(frameon=False,ncol=2,loc='lower right',fontsize=10)
    ax.set_title('dysts  ·  преимущество над исходной версией сокращается',loc='left')
    save(fig,root,'horizons')


def laser_plot(root):
    d = next(v for v in rows(root,'laser') if v['selected']=='True' and v['model']=='joint')
    with np.load(root/'controls'/'SantaFe.npz') as f:
        t = np.arange(1,101)
        fig,ax = plt.subplots(figsize=(10,4.5))
        ax.plot(t,f['truth'][:,0],color=INK,lw=1.8,label='Измерения')
        ax.plot(t,f['VAR'][:,0],color=TEAL,lw=1.6,label='Авторегрессия')
        ax.plot(t,f[d['input']+'_joint_41'][:,0],color=OURS,lw=2.2,label='Deep OKHS, запуск 41')
        ax.set(xlim=(1,100),xticks=[1,10,20,30,40,50,60,70,80,90,100],xlabel='Шаг прогноза',ylabel='Интенсивность лазера')
        ax.legend(frameon=False,loc='upper right',fontsize=10)
        ax.set_title('Santa Fe A  ·  Deep OKHS пропускает всплески сигнала',loc='left')
        ax.grid(alpha=.17)
        save(fig,root,'laser')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    root = p.parse_args().root
    summary = rows(root,'summary')
    compare(root,summary)
    horizons(root,summary)
    laser_plot(root)
