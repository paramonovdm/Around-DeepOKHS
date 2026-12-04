"""Render summary figures from the saved, paired evaluations."""
import csv
from ast import literal_eval
from itertools import combinations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle, Patch
from report import NAMES

ROOT = Path(__file__).resolve().parents[1]


def calibration(folder):
    with (ROOT/'results/calibration/forecast-aware-final/matched.csv').open() as f:
        rows = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(9.6, 4.8), layout='constrained')
    cases = ['linear','logistic','quadratic','lotka','pendulum','van_der_pol','stuart_landau']
    for i,case in enumerate(cases):
        group = [r for r in rows if r['case']==case]
        medians = [np.median([float(r[k]) for r in group]) for k in
                   ('original','calibrated','refined')]
        ax.plot(medians,[i]*3,color='#b1b9bf',lw=2,zorder=1)
        for value, marker, color, name in zip(medians,['o','s','D'],
                 ['#495969','#dc801c','#087560'],['Исходный Deep OKHS','Признаки и W','Настроено восстановление']):
            ax.scatter(value,i,marker=marker,color=color,label=name if i==0 else None,s=47,zorder=2)
    ax.set_xscale('log')
    ax.set_yticks(range(len(cases)),[NAMES[c] for c in cases])
    ax.invert_yaxis()
    ax.grid(axis='x',alpha=.18)
    ax.set_xlabel('Медианная тестовая MSE · меньше — лучше')
    ax.set_title('Как менялась ошибка прогноза на семи системах',loc='left')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.17),ncol=3,frameon=False)
    fig.savefig(folder/'calibration.png',dpi=160)
    plt.close(fig)


def selection(folder):
    """Per-model cost of ranking by the real part of the generator eigenvalues."""
    with (ROOT/'results/space-selection/confirmation/choices.csv').open() as source:
        rows = [row for row in csv.DictReader(source)
                if row['goal'] == 'forecast' and int(row['n']) > 1 and row['case'] in NAMES]
    by_rule = {(row['case'], row['seed'], row['rule']): float(row['future']) for row in rows}
    cases = ['linear', 'logistic', 'quadratic', 'lotka', 'pendulum', 'van_der_pol', 'stuart_landau']
    fig, ax = plt.subplots(figsize=(9.0, 4.9), layout='constrained')
    for model, marker, color in zip(['41', '53', '67'], ['o', 's', '^'], ['#146a64', '#c26a29', '#5f5594']):
        points = [(i, by_rule[case, model, 'trace']/by_rule[case, model, 'cv'])
                  for i, case in enumerate(cases) if (case, model, 'cv') in by_rule]
        ax.scatter([r for _, r in points], [i + (['41','53','67'].index(model)-1)*.12 for i, _ in points],
                   s=42, marker=marker, color=color, label=f'Обучение {model}', zorder=3)
    ax.set_xscale('log')
    ax.set_xticks([1, 3, 10, 30, 100, 300, 1000, 3000],
                  ['1', '3', '10', '30', '100', '300', '1000', '3000'])
    ax.set_xlim(.8, 3800)
    ax.axvline(1, ls='--', lw=1, color='#646464')
    ax.grid(axis='x', alpha=.18)
    ax.set_yticks(range(len(cases)), [NAMES[c] for c in cases])
    ax.invert_yaxis()
    ax.set_title('Выбор общей пары по собственным числам на семи системах диплома', loc='left')
    ax.set_xlabel('Во сколько раз выше ошибка прогноза, чем при выборе по историческим траекториям')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.16), ncol=3, frameon=False)
    fig.savefig(folder/'selection.png', dpi=160)
    plt.close(fig)


MODE_LABELS = ['−0,2', '−0,45', '−1,2', '−2,5']


def pair_errors(folder):
    with (ROOT/'results/space-selection/confirmation/candidates.csv').open() as source:
        rows = [row for row in csv.DictReader(source) if row['goal'] == 'forecast']
    pairs = list(combinations(range(4), 2))
    cases = ['balanced_energy', 'fast_energy']
    medians = np.array([[np.median([float(row['future']) for row in rows if row['case'] == case
                                    and literal_eval(row['pair']) == pair])
                         for pair in pairs] for case in cases])
    fig, ax = plt.subplots(figsize=(9.6, 3.2), layout='constrained')
    cmap = plt.get_cmap('Blues')
    norm = LogNorm(vmin=medians.min(), vmax=medians.max())
    ax.imshow(medians, aspect='auto', norm=norm, cmap=cmap)
    for i, values in enumerate(medians):
        for j, value in enumerate(values):
            ax.text(j, i, f'{value:.3f}'.replace('.', ','), ha='center', va='center',
                    color='white' if norm(value) > .64 else '#102d41',
                    fontweight='bold' if j == values.argmin() else 'normal')
        ax.add_patch(Rectangle((values.argmin()-.48, i-.48), .96, .96, fill=False,
                               edgecolor='#bf6119', lw=2.5))
    ax.set_xticks(range(len(pairs)), [f'{MODE_LABELS[i]}\n{MODE_LABELS[j]}' for i,j in pairs])
    ax.set_yticks([0, 1], ['Равный разброс\nначальных амплитуд', 'Разброс быстрых мод\nувеличен в 80 раз'])
    ax.set_xlabel('Собственные числа двух сохранённых мод')
    ax.set_title('Ошибка дальнего прогноза для каждой из шести пар', loc='left', pad=12)
    ax.tick_params(length=0, pad=6)
    fig.savefig(folder/'pair-errors.png', dpi=170)
    plt.close(fig)


def switching(folder):
    with (ROOT/'results/cheap-modes/amplitude.csv').open() as source:
        rows = list(csv.DictReader(source))
    scales = sorted({int(row['scale']) for row in rows})
    colors = {'0 1':'#35746c', '0 2':'#d39645', '2 3':'#605b95'}
    names = ['Две медленные', 'Медленная и быстрая', 'Две быстрые']
    fig, ax = plt.subplots(figsize=(10, 3.3), layout='constrained')
    for x, scale in enumerate(scales):
        group = [row for row in rows if int(row['scale']) == scale]
        for y, key in enumerate(['rule', 'oracle']):
            counts = [sum(row[key] == pair for row in group) for pair in colors]
            if sum(counts) != len(group):
                raise ValueError('Unexpected winning pair in amplitude series')
            bottom = y - .36
            for count, color in zip(counts, colors.values()):
                height = .72 * count / len(group)
                ax.add_patch(Rectangle((x-.43, bottom), .86, height, facecolor=color))
                bottom += height
            if y and len(set(row[key] for row in group)) > 1:
                ax.text(x, y+.57, f'{max(counts)}/{len(group)}', ha='center', va='center', fontsize=9)
    ax.set(xlim=(-.55, len(scales)-.45), ylim=(1.76,-.57))
    ax.set_xticks(range(len(scales)), scales)
    ax.set_yticks([0,1], ['Выбор по формуле', 'Лучшие пары\nна тесте'])
    ax.set_xlabel('Во сколько раз увеличен разброс начальных амплитуд двух быстрых мод')
    ax.set_title('Когда выгодно перейти от медленных мод к быстрым', loc='left')
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(handles=[Patch(color=c, label=n) for c,n in zip(colors.values(), names)],
              ncol=3, frameon=False, loc='upper center', bbox_to_anchor=(.5, -.29))
    fig.savefig(folder/'winning-pair.png', dpi=170)
    plt.close(fig)


if __name__=='__main__':
    folder = ROOT/'reports/figures'
    folder.mkdir(parents=True, exist_ok=True)
    calibration(folder)
    selection(folder)
    pair_errors(folder)
    switching(folder)
