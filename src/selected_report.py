"""Rebuild tables and scientific figures from the saved paired experiments."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from dynamics import CASES
from report import NAMES
from run import ROOT

SPLITS = ('new','repeat','archive')
LABELS = {'original':'Исходное воспроизведение','calibrated':'Калибровка','full':'Полная совместная',
          'limited':'Прежняя проекция','reference':'Опорный прогноз','start':'Общий набор до обучения',
          'before':'Выбор до обучения','posthoc':'Выбор после полной донастройки',
          'maps':'Только линейные карты','utility':'Полезность набора','global':'Общий набор после обучения',
          'loo':'Исключение по одному','spectral':'По спектру','random':'Случайный выбор',
          'loo_reselect':'Исключение → новый выбор','spectral_reselect':'Спектр → новый выбор',
          'random_reselect':'Случайный → новый выбор','oracle_before':'Минимум до обучения',
          'oracle_utility':'Минимум после обучения'}


class Results:
    def __init__(self,root):
        self.root = root
        with (root/'scores.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.lookup = {(int(r['k']),r['case'],int(r['seed']),r['split'],r['method']):r for r in rows}
        assert len(self.lookup)==len(rows)==37*3*len(LABELS)

    def pairs(self,k):
        return [(c,s) for c in CASES for s in (41,53,67) if (k,c,s,'new','utility') in self.lookup]

    def values(self,k,m,split='new',field='mse',case=None):
        return np.array([float(self.lookup[k,c,s,split,m][field]) for c,s in self.pairs(k)
                         if (c!='linear' if case is None else case==c)])

    def ratio(self,k,m,split='new',field='mse'):
        return self.values(k,'utility',split,field)/self.values(k,m,split,field)

    def tables(self):
        lines = ['# Прогноз при ограничении числа активных мод','',
                 'R — медиана парных отношений MSE нового метода к MSE указанного варианта. '
                 'R < 1 означает преимущество нового метода. В счёте побед, ничьих и поражений '
                 'допуск для отношения равен 10⁻⁹. Линейная задача исключена из парных сводок.','']
        for k in (2,4):
            lines += [f'## {k} координаты','',
                      '| С чем сравниваем | R основной | Лучше / равно / хуже | R повтор | R архив |',
                      '|---|---:|---:|---:|---:|']
            for key,name in LABELS.items():
                ratios = [self.ratio(k,key,sp) for sp in SPLITS]
                a = ratios[0]
                win,loss = (a<1-1e-9).sum(),(a>1+1e-9).sum()
                r,p,t = map(np.median,ratios)
                lines.append(f'| {name} | {r:.5g} | {win} / {len(a)-win-loss} / {loss} | {p:.5g} | {t:.5g} |')
            for group in [('original','calibrated','full','limited','before','utility'),
                          ('spectral','random','loo','maps','global','utility','oracle_utility')]:
                lines += ['','Медианы MSE по доступным запускам каждой системы на основном тесте.','',
                          '| Система | n | '+' | '.join(LABELS[m] for m in group)+' |',
                          '|---|'+'---:|'*(1+len(group))]
                for c in CASES:
                    vals = [self.values(k,m,case=c) for m in group]
                    if len(vals[0]):
                        lines.append(f'| {NAMES[c]} | {len(vals[0])} | '+
                                     ' | '.join(f'{np.median(v):.4g}' for v in vals)+' |')
            lines += ['','Нормированная интегральная невязка выбранных подпространств.','',
                      '| База | Медиана отношений невязок | Меньше невязка | Лучше оба показателя |',
                      '|---|---:|---:|---:|']
            for m in ('before','limited','maps','posthoc','spectral','random','loo'):
                r = self.ratio(k,m,field='defect')
                wins = r<1-1e-9
                lines.append(f'| {LABELS[m]} | {np.median(r):.4g} | {wins.sum()}/{len(r)} | '
                             f'{(wins & (self.ratio(k,m)<1-1e-9)).sum()}/{len(r)} |')
            lines.append('')
        lines += ['## Устойчивость выбора при четырёх координатах','',
                  'В каждой модели определили допустимую пару, которая чаще других входила в выбранные '
                  'четвёрки на валидации. Эту же пару проверили на остальных стартах. '
                  'Указаны спектр пары в четырёхмерном прогнозе и число включений из 512. '
                  'При равенстве частот берётся первая допустимая пара.','',
                  '| Система | Seed | Наборов до → после | Собственные числа пары | Основной | Повтор | Архив | MSE с парой / без ограничения, основной | Повтор |',
                  '|---|---:|---:|---|---:|---:|---:|---:|---:|']
        with (self.root/'core.csv').open() as f:
            for r in csv.DictReader(f):
                lines.append(f"| {NAMES[r['case']]} | {r['seed']} | {r['available']} → {r['remaining']} | "
                             f"{r['roots']} | {r['new']} | {r['repeat']} | {r['archive']} | "
                             f"{float(r['new_ratio']):.4g} | {float(r['repeat_ratio']):.4g} |")
        (self.root/'TABLES.md').write_text('\n'.join(lines)+'\n')

    def plots(self):
        plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,
                             'font.size':10,'axes.titleweight':'bold'})
        fig,axes = plt.subplots(1,2,figsize=(12,5.7),layout='constrained')
        cases = list(CASES)[1:]
        for k,ax in zip((2,4),axes):
            for i,c in enumerate(cases):
                for split,offset,color,mark in [('new',-.10,'#006b72','o'),('repeat',.10,'#cc5b30','s')]:
                    r = self.values(k,'utility',split,case=c)/self.values(k,'limited',split,case=c)
                    ax.scatter(r,i+offset+np.linspace(-.055,.055,len(r)),marker=mark,
                               color=color,s=43,alpha=.85,label=None if i else
                               ('Основной тест' if split=='new' else 'Повтор'))
            ax.set_xscale('log')
            ax.set_xlim(.18,22)
            ax.set_xticks([.25,.5,1,2,4,8,16],['0,25','0,5','1','2','4','8','16'])
            ax.axvline(1,color='#223748',lw=1.2)
            ax.axvspan(.18,1,color='#e6f4f1',zorder=-1)
            ax.set_yticks(range(6),[NAMES[c] for c in cases] if k==2 else [])
            ax.set_ylim(5.55,-.55)
            ax.set_title(f'{k} координаты')
            ax.set_xlabel('MSE нового метода / MSE прежней проекции')
            ax.grid(axis='x',alpha=.18)
            ax.legend(loc='lower left',fontsize=9)
        fig.suptitle('Выбор для каждого старта и одна обученная проекция\n'
                     'В зелёной области индивидуальный выбор точнее. Каждая точка — одна модель.',fontsize=14)
        fig.savefig(self.root/'comparison.png',dpi=165)
        plt.close(fig)
        fig,axes = plt.subplots(1,2,figsize=(12,5.3),layout='constrained')
        for ax,(c,s) in zip(axes,[('van_der_pol',41),('pendulum',53)]):
            path = self.root/c/str(s)
            with np.load(path/'4'/'new.npz') as f:
                x,ix = f['x0'],f['ids_utility']
                ratio = f['utility'].mean()/f['global'].mean()
            order = np.argsort(-np.bincount(ix))[:3]
            for j,color in enumerate(('#036d77','#e68d2e','#7658ad','#a9b7c5')):
                take = ix==order[j] if j<3 else ~np.isin(ix,order)
                label = f'Набор {order[j]}  ·  {take.sum()}' if j<3 else f'Остальные  ·  {take.sum()}'
                ax.scatter(*x[take].T,color=color,s=15,alpha=.88,linewidths=0,label=label)
            ax.set_title(f'{NAMES[c]}, seed {s}\nMSE к общему набору той же модели  ×{ratio:.2f}')
            ax.set_xlabel('Первая координата старта')
            ax.set_ylabel('Вторая координата старта')
            ax.legend(ncol=2,fontsize=9,loc='upper center',bbox_to_anchor=(.5,-.16))
        fig.suptitle('Как меняется выбор четырёх координат для 512 начальных состояний',fontsize=14)
        fig.savefig(self.root/'choices.png',dpi=165)
        plt.close(fig)
        fig,axes = plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
        for ax,(case,s,k) in zip(axes,[('lotka',41,2),('van_der_pol',41,4)]):
            for rule,col in [('utility','#006b72'),('maps','#7462b1'),('loo','#c46e28'),
                             ('spectral','#c23f50'),('random','#627585')]:
                h = np.genfromtxt(self.root/case/str(s)/str(k)/rule/'history.csv',names=True,delimiter=',')
                j = h['validation_mse'].argmin()
                ax.semilogy(h['iteration'],h['validation_mse'],color=col,label=LABELS[rule])
                ax.scatter(h['iteration'][j],h['validation_mse'][j],color=col,s=28)
            ax.set_title(f'{NAMES[case]}, k = {k}, seed {s}')
            ax.set_xlabel('Бюджет итераций L-BFGS')
            ax.set_ylabel('MSE на валидации')
            ax.grid(alpha=.2)
        axes[0].legend(fontsize=8,loc='center right')
        fig.suptitle('Ход дообучения. Точками отмечены сохранённые веса',fontsize=14)
        fig.savefig(self.root/'learning.png',dpi=165)
        plt.close(fig)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=ROOT/'results'/'selected')
    result = Results(parser.parse_args().root)
    result.tables()
    result.plots()
