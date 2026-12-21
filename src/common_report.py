"""Tables and figures for the paired 2+2 study. Does not refit or tune any model."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from report import NAMES
from common_base import DEFAULT, JOBS, FRESH, CASES
from common_score import LABELS, SPLITS

TITLES = dict(common='2+2',limited='Общая проекция joint4',post='Частая пара после обучения',
              free='Свободная четвёрка',same_post='Та же пара после свободного обучения',
              fixed='Одно дополнение при тех же весах',single='Отдельно обученная четвёрка',
              masked='2+2 со старой невязкой',unrestricted='Свободная четвёрка с новой невязкой',
              full='Полная совместная модель',calibrated='После калибровки',original='Исходный Deep OKHS',
              reference='Одна кубическая опора',oracle='Лучшее дополнение при известном ответе')
CASES_NL = [c for c in CASES if c!='linear']
COLORS = ['#1967a4','#bd551f','#138471','#784f9e']


def load(root):
    with (root/'scores.csv').open() as f:
        rows = list(csv.DictReader(f))
    lookup = {(r['case'],int(r['seed']),r['split'],r['method']):r for r in rows}
    if len(lookup)!=len(rows) or len(rows)!=len(JOBS)*len(SPLITS)*len(LABELS):
        raise ValueError('Invalid size or duplicate scores')
    for c,s in JOBS:
        for b in SPLITS:
            with np.load(root/c/str(s)/(b+'.npz')) as raw:
                for m in LABELS:
                    np.testing.assert_allclose(float(lookup[c,s,b,m]['mse']),raw[m].mean(),
                                               rtol=1e-12,atol=0)
                np.testing.assert_array_equal(raw['oracle'],raw['per_candidate'].min(0))
    return lookup


def values(d,g,m,split='new',field='mse'):
    return np.array([float(d[c,s,split,m][field]) for c,s in g])


def compare(d,g,m,b='new',field='mse'):
    ratio = values(d,g,'common',b,field)/values(d,g,m,b,field)
    return f'{np.median(ratio):.5g} | {sum(ratio<1-1e-9)} / {sum(abs(ratio-1)<=1e-9)} / {sum(ratio>1+1e-9)}'


def tables(root,d):
    lines = ['# Сравнения по одним и тем же начальным условиям','',
             'В числителе всегда ошибка «2+2». Отношение меньше единицы означает преимущество «2+2». '
             'Сначала делим средние ошибки одной модели на 512 стартах, затем берём медиану по моделям. '
             'В тройках указаны победы, равенства и поражения «2+2» с допуском 10⁻⁹ для отношения. '
             'Строка с известным ответом даёт только нижнюю границу ошибки среди доступных дополнений.','']
    for label,title in [('fresh','Новые обучения'),('archive','Прежние модели с тем же словарём'),
                        ('expanded','Прежние модели с расширенным словарём')]:
        group = [(c,s) for c,s in JOBS if c!='linear' and d[c,s,'new','common']['group']==label]
        lines += [f'## {title}, {len(group)} нелинейных моделей','',
                  '| С чем сравниваем | MSE | В / Р / П | MSE при повторе | В / Р / П |',
                  '|---|---:|---:|---:|---:|']
        for m,title in TITLES.items():
            if m!='common':
                lines.append(f'| {title} | {compare(d,group,m)} | {compare(d,group,m,"repeat")} |')
        lines += ['','Нормированная интегральная невязка на первой выборке. Чем меньше, тем лучше.','',
                  '| С чем сравниваем | Отношение невязок | В / Р / П |','|---|---:|---:|']
        for m in ('masked','free','unrestricted','post','limited','single'):
            lines.append(f'| {TITLES[m]} | {compare(d,group,m,field="defect")} |')
        lines.append('')
    lines += ['## Какие координаты общие','',
              'Нумерация внутри модели с нуля. В столбце «Выбор» приведено число использованных дополнений '
              'и число допустимых. Последний столбец показывает число четвёрок без ограничения.','',
              '| Система | Seed | Ранг | Общая пара | Собственные числа после обучения | Выбор | Без пары |',
              '|---|---:|---:|---|---|---:|---:|']
    for c,s in sorted(JOBS):
        r = d[c,s,'new','common']
        with np.load(root/c/str(s)/'new.npz') as f:
            a,b = f['eigenvalues']
            text = f'{a.real:.4g} ± {abs(a.imag):.4g}i' if a.imag else f'{a.real:.4g}, {b.real:.4g}'
        lines.append(f'| {NAMES[c]} | {s} | {r["rank"]} | {r["core"]} | {text} | '
                     f'{r["distinct"]} / {r["nsets"]} | {d[c,s,"new","free"]["nsets"]} |')
    for b,title in [('new','Первое испытание'),('repeat','Повтор на других стартах')]:
        lines += ['',f'## {title}. Абсолютные MSE','',
                  '| Система | Seed | 2+2 | Проекция | Пара после обучения | Одно дополнение | Полная | Минимум с ответом |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|']
        for c,s in sorted(JOBS):
            nums = [float(d[c,s,b,m]['mse']) for m in ('common','limited','post','fixed','full','oracle')]
            lines.append(f'| {NAMES[c]} | {s} | '+' | '.join(f'{v:.5g}' for v in nums)+' |')
    (root/'TABLES.md').write_text('\n'.join(lines)+'\n')


def comparison(root,d):
    fig,axs = plt.subplots(1,3,figsize=(13,5.1),sharey=True)
    for ax,m,title in zip(axs,('limited','post','fixed'),('Общая проекция','Пара после обучения','Одно дополнение')):
        ax.axvline(1,color='#465566',ls='--',lw=1.2)
        for i,s in enumerate(FRESH):
            g = [(c,s) for c in CASES_NL]
            x = values(d,g,'common')/values(d,g,m)
            ax.scatter(x,np.arange(len(g))+(i-1)*.18,s=52,c=COLORS[i],label=f'seed {s}',zorder=4)
        ax.set_xscale('log')
        ticks = [.1,.25,.5,1,2,4,8] if m!='fixed' else [.01,.03,.1,.3,1,3]
        ax.set_xticks(ticks,labels=[str(t).replace('.',',') for t in ticks])
        ax.set_xlim((.008,4) if m=='fixed' else (.085,9))
        ax.minorticks_off()
        ax.set_yticks(range(len(CASES_NL)),[NAMES[c] for c in CASES_NL])
        ax.set_title(title,fontsize=12,pad=12)
        ax.grid(axis='y',color='#dce3e9')
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7)
    axs[0].invert_yaxis()
    fig.suptitle('Ошибка «2+2» относительно трёх способов прогноза',fontsize=16,weight='bold',y=.97)
    fig.text(.5,.875,'Левее единицы точнее «2+2», правее — метод в заголовке. Одна точка соответствует одному обучению.',ha='center')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
    fig.subplots_adjust(left=.17,bottom=.17,top=.75,right=.98,wspace=.15)
    fig.savefig(root/'comparison.png',dpi=160)
    plt.close(fig)


def switches(root):
    fig,axes = plt.subplots(2,2,figsize=(11,8.6),sharex='col',sharey='col')
    for j,c in enumerate(('van_der_pol','pendulum')):
        with np.load(root/c/'109'/'new.npz') as raw:
            x,y = raw['x0'].T
            idx = raw['ids_common']
            fixed = raw['ids_fixed'][0]
            core = raw['core']
            a,b = axes[:,j]
            for color,k in zip(COLORS,sorted(np.unique(idx),key=lambda i:i!=fixed)):
                other = sorted(set(raw['candidates'][k])-set(core))
                mask = idx==k
                label = f'{other[0]}, {other[1]}' + (' *' if k==fixed else '')
                a.scatter(x[mask],y[mask],color=color,s=15,label=label)
            a.set_title(f'{NAMES[c]}  ·  общие {core[0]}, {core[1]}',fontsize=12,pad=10)
            a.legend(loc='upper center',bbox_to_anchor=(.5,-.015),frameon=False,ncol=4,
                     fontsize=9,handletextpad=.15,columnspacing=.9)
            delta = raw['common']-raw['fixed']
            for mask,color,name in [(idx==fixed,'#c7d1db','Без замены'),
                                    ((idx!=fixed)&(delta<=0),'#087d69','Не хуже'),
                                    (delta>0,'#cb432d','Хуже')]:
                b.scatter(x[mask],y[mask],s=12 if name=='Без замены' else 21,
                          color=color,label=f'{name} ({mask.sum()})')
            b.legend(loc='upper center',bbox_to_anchor=(.5,-.2),frameon=False,ncol=3,
                     fontsize=9,handletextpad=.2,columnspacing=.9)
            b.set_xlabel('Первая координата начального состояния')
            for ax in (a,b):
                ax.spines[['top','right']].set_visible(False)
                ax.set_ylabel('Вторая координата')
    fig.suptitle('Какие две координаты добавляет модель и помогает ли замена?',fontsize=15,weight='bold',y=.98)
    fig.text(.5,.926,'Вверху цвет обозначает дополнение. Звёздочкой отмечен один общий вариант по валидации.',ha='center')
    fig.text(.5,.484,'Внизу сравниваем с этим вариантом на тех же весах. Каждая точка — одна из 512 траекторий, seed 109.',ha='center')
    fig.subplots_adjust(hspace=.51,wspace=.23,top=.87,left=.08,right=.98,bottom=.13)
    fig.savefig(root/'choices.png',dpi=160)
    plt.close(fig)


def learning(root):
    fig,axes = plt.subplots(2,3,figsize=(12,6.5),sharex=True)
    for ax,c in zip(axes.flat,CASES_NL):
        for color,s in zip(COLORS,FRESH):
            data = np.genfromtxt(root/c/str(s)/'common'/'history.csv',names=True,delimiter=',')
            x,y = data['iteration'],data['validation_mse']
            ax.semilogy(x,y,c=color,label=f'seed {s}')
            i = y.argmin()
            ax.scatter(x[i],y[i],s=38,color=color,zorder=4)
        ax.set_title(NAMES[c],fontsize=11)
        ax.set_xticks([0,20,40,60,80])
        ax.grid(alpha=.23)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Как менялась ошибка прогноза на валидации',fontsize=15,weight='bold')
    fig.text(.5,.915,'Точка показывает сохранённый минимум MSE. Шаг 0 соответствует модели до дообучения.',ha='center')
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
    fig.subplots_adjust(left=.08,right=.98,top=.82,bottom=.14,hspace=.38,wspace=.31)
    fig.savefig(root/'learning.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    root = p.parse_args().root
    d = load(root)
    tables(root,d)
    comparison(root,d)
    switches(root)
    learning(root)
