"""Build the amplitude comparison from saved per-start results."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from amplitude_trial import DEFAULT, BANKS, CASES, JOBS, OLD, Q, data, four_bank, trajectories
from report import NAMES

NAMES_METHOD = dict(amplitude='Амплитуда',initial='Начальный вклад',energy='Энергия',
                    rms='Нормированная амплитуда',rescaled='Амплитуда в других единицах',
                    spectral='По собственным числам',fixed='Один набор',proxy='По опорному прогнозу',
                    random='Среднее по всем наборам',oracle='Минимум с ответом',
                    encoder='Амплитуда энкодера',decoder='Вклад через общий декодер',
                    propagated='Энергия через общий декодер')
BANK_NAMES = dict(common='Две общие координаты и две индивидуальные',
                  free='Свободная четвёрка после дообучения',
                  neutral='Свободная четвёрка до дообучения',pair='Пара по начальному состоянию')


def read(root):
    with (root/'scores.csv').open() as f:
        rows = list(csv.DictReader(f))
    d = {(r['bank'],r['case'],int(r['seed']),r['split'],r['method']):r for r in rows}
    if len(d)!=len(rows) or len(d)!=3696:
        raise ValueError('Missing or duplicate experiments')
    return d


def group(d,kind):
    return [(kind,c,s) for c,s in JOBS if (s in OLD if kind=='pair' else c!='linear')
            and int(d[kind,c,s,'new','proxy']['candidates'])>1]


def stats(d,g,key,split):
    rows = [d[*i,split,key] for i in g]
    ratio = np.array([float(r['mse'])/float(d[*i,split,'proxy']['mse']) for r,i in zip(rows,g)])
    near = sum(int(r['near']) for r in rows)/sum(int(r['n']) for r in rows)
    wins = int(sum(ratio<1-1e-9))
    ties = int(sum(abs(ratio-1)<=1e-9))
    return np.median(ratio),near*100,f'{wins}/{ties}/{len(g)-wins-ties}'


def tables(d,root):
    out = ['# Выбор по амплитуде. Подробные результаты','',
           'Отношение равно MSE метода, делённой на MSE выбора по опоре для той же модели. '
           'Указана медиана отношений. Меньше единицы означает выигрыш. В тройках указаны победы, '
           'равенства и поражения с допуском 10⁻⁹ для отношения. «Близко» означает MSE в пределах '
           '10% от наименьшей среди кандидатов данной траектории. Для случайного выбора сначала '
           'усредняем ошибки по всем допустимым вариантам.','']
    for kind,title in BANK_NAMES.items():
        g = group(d,kind)
        out.extend([f'## {title}, {len(g)} моделей','',
                    '| Правило | Отношение | В/Р/П | Близко | Повтор | В/Р/П | Близко |',
                    '|---|---:|---:|---:|---:|---:|---:|'])
        for key,label in NAMES_METHOD.items():
            if (*g[0],'new',key) not in d:
                continue
            row = f'| {label} |'
            for split in ('new','repeat'):
                ratio,near,wins = stats(d,g,key,split)
                row += f' {ratio:.5g} | {wins} | {near:.2f}% |'
            out.append(row)
        out.append('')
    for split,name in [('new','Основная проверка'),('repeat','Повтор')]:
        out.extend([f'## {name}. Абсолютные MSE «2+2»','',
                    '| Система | Seed | Дополнений | Амплитуда | Начальный вклад | Энергия | Один набор | Опора | Минимум |',
                    '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for c,s in sorted(JOBS):
            g = 'common',c,s,split
            n = d[*g,'proxy']['candidates']
            values = [float(d[*g,k]['mse']) for k in ['amplitude','initial','energy','fixed','proxy','oracle']]
            out.append(f'| {NAMES[c]} | {s} | {n} | '+' | '.join(f'{v:.5g}' for v in values)+' |')
        out.append('')
    (root/'TABLES.md').write_text('\n'.join(out)+'\n')


def comparison(d,root):
    keys = ['proxy','fixed','energy','initial','rms','spectral','amplitude']
    labels = [NAMES_METHOD[k] for k in keys]
    fig,axs = plt.subplots(1,2,figsize=(12,5.2),sharey=True)
    y = np.arange(len(keys))
    g = group(d,'common')
    for step,split in enumerate(('new','repeat')):
        vals = [stats(d,g,k,split) for k in keys]
        for j,ax in enumerate(axs):
            x = np.array([v[j] for v in vals])
            if step==0:
                ax.barh(y,x,color=['#118372','#5e7386']+['#4275ab']*5,height=.6)
                for i,v in enumerate(x):
                    text = f'{v:.2f}×' if j==0 else f'{v:.1f}%'
                    rightmost = max(v,stats(d,g,keys[i],'repeat')[j])
                    ax.text(rightmost+(.34 if j==0 else 1.65),i,text.replace('.',','),va='center',fontsize=10)
            else:
                ax.scatter(x,y,zorder=4,c='#df8136',marker='D',s=29,edgecolor='white',lw=.7)
    axs[0].set_yticks(y,labels)
    axs[0].invert_yaxis()
    axs[0].axvline(1,color='#263749',lw=1,ls='--')
    axs[0].set_xlim(0,16)
    axs[1].set_xlim(0,111)
    for j,ax in enumerate(axs):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis='x',alpha=.23)
        ax.set_title(['Медиана отношений MSE к методу с опорой\nМеньше — лучше',
                      'Доля прогнозов в пределах 10% от минимума\nБольше — лучше'][j],fontsize=11,pad=12)
    fig.suptitle('Как меняется точность «2+2» при замене правила выбора',fontsize=16,weight='bold',y=.97)
    fig.text(.55,.045,'Столбцы — первая выборка, ромбы — повтор. В каждой выборке 36 моделей по 512 прогнозов.',ha='center')
    fig.subplots_adjust(left=.235,right=.985,top=.75,bottom=.15,wspace=.13)
    fig.savefig(root/'comparison.png',dpi=160)
    plt.close(fig)


def example(root):
    c,s = 'lotka',109
    x,v,t = data(c,s,BANKS)
    n = int(sum(t<=CASES[c][1]+1e-12))
    bank = four_bank(c,s,'common',x,v,t,n)
    with np.load(root/'common'/c/str(s)/'new.npz') as f:
        truth = trajectories(c,f['x0'][:1],t,Q,4)
        forecasts,vals = bank.run(truth[:,:n])
        ids = {key:int(f[key][0]) for key in ('amplitude','initial','energy','proxy')}
        np.testing.assert_allclose(((forecasts[:,0]-truth[0,n:])**2).mean((1,2)),f['mse'][:,0])
        rows = []
        for i,cols in enumerate(bank.ids):
            rows.append(dict(extra=' '.join(map(str,cols[bank.keep[i]])),norm=vals['amplitude'][i,0]**.5,
                             initial=vals['initial'][i,0]**.5,energy=vals['energy'][i,0],mse=f['mse'][i,0]))
    with (root/'example.csv').open('w') as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    fig,axes = plt.subplots(1,2,figsize=(12,5.3))
    for j,ax in enumerate(axes):
        ax.axvspan(0,t[n-1],color='#e5ecf2')
        ax.plot(t,truth[0,:,j],color='#212d38',lw=2.8,label='Истинная траектория')
        for key,color in zip(ids,('#b64237','#9664ae','#c67b07','#108578')):
            a = ids[key]
            ax.plot(t[n:],forecasts[a,0,:,j],color=color,lw=2,ls='--' if key=='proxy' else '-',
                    label=NAMES_METHOD[key]+' ('+rows[a]['extra'].replace(' ',', ')+')')
        ax.set_title(['Первая координата','Вторая координата'][j],fontsize=11)
        ax.set_xlabel('Время')
        ax.set_xlim(0,t[-1])
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.2)
    fig.suptitle('Лотка–Вольтерра. Как выбор дополнения меняет прогноз',fontsize=15,weight='bold',y=.97)
    fig.text(.5,.87,'Серым выделен известный отрезок до t = 2. Общие координаты 12 и 13, в скобках — дополнение.',ha='center')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,fontsize=10)
    fig.subplots_adjust(top=.77,bottom=.23,left=.07,right=.98,wspace=.18)
    fig.savefig(root/'example.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=DEFAULT)
    root = parser.parse_args().root
    d = read(root)
    tables(d,root)
    comparison(d,root)
    example(root)
