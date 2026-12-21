"""Aggregate paired trials without treating trajectories as independent model fits."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from spectral_trial import ROOT, SEEDS, METHODS


def interval(ratios):
    draws = np.random.default_rng(276).choice(ratios,(10000,len(ratios)))
    return np.percentile(np.median(draws,axis=1),[2.5,97.5])


def main(folder):
    def load(file):
        return np.genfromtxt(file,delimiter=',',names=True,dtype=None,encoding='utf-8')
    data = np.concatenate([load(folder/'scores.csv'),load(folder/'validation-pairs'/'scores.csv')])
    lines = ['# Когда выгодно искать медленные моды', '',
             'Сравните поиск по невязке (closure) с предпочтением медленных (slow) или быстрых (fast) мод. Чем меньше MSE, тем точнее прогноз. Угол и ошибку λ измеряем относительно истинного медленного пространства. Невязку по известному генератору считаем только для проверки. В таблицах даны медианы 24 повторов.']
    fig,axes = plt.subplots(2,2,figsize=(9,7),layout='constrained')
    for i,q in enumerate([.8,1.]):
        series = {}
        lines += ['',f'## Порядок {q}','',
                  '| Метод | Макс. угол, ° | Макс. ошибка λ | Отн. невязка | MSE ранняя | MSE дальняя | MSE быстрых координат, дальняя |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for m in METHODS+['validation_pairs']:
            g = np.sort(data[(data['q']==q)&(data['method']==m)],order='seed')
            np.testing.assert_array_equal(g['seed'],list(SEEDS))
            series[m] = g
            vals = [np.median(g[k]) for k in ['angle_deg','eig_max_error','closure','early','late','fast_output']]
            lines.append('| '+m+' | '+' | '.join(f'{v:.5g}' for v in vals)+' |')
        lines += ['', 'Для каждого повтора делим ошибку первого метода на ошибку второго. Ниже — медиана отношений и 95%-й интервал по 10 000 парных бутстреп-выборок.', '']
        for key,num,den in [('late','slow','closure'),('fast_output','slow','closure'),('fast_output','fast','slow'),('late','validation_pairs','slow')]:
            ratios = series[num][key]/series[den][key]
            lo,hi = interval(ratios)
            lines.append(f'- {"Всё состояние" if key=="late" else "Быстрые координаты"}, {num}/{den} — {np.median(ratios):.5g} [{lo:.5g}, {hi:.5g}]. Первый точнее в {sum(ratios<1)}/24.')
        for j,key in enumerate(['late','angle_deg']):
            ax = axes[i,j]
            for u,v in zip(series['closure'][key],series['slow'][key]):
                ax.plot([0,1],[u,v],'-o',ms=2,alpha=.45,color='#276c8d')
            ax.set_xticks([0,1],['Только невязка','Медленные моды'])
            ax.set_yscale('log')
            ax.set_title(f'q = {q} · '+('Дальняя MSE' if j==0 else 'Угол, градусы'))
    lines += ['', 'Для обоих порядков сравниваем дальние прогнозы на интервале от 4 до 8. Метод eigh использует спектр оценённой матрицы, oracle знает точное медленное пространство и генератор, validation_pairs выбирает по валидации лучшую из 15 пар оценённых собственных векторов. Состояние во всех вариантах восстанавливаем одинаково.']
    fig.savefig(folder/'paired.png',dpi=150)
    plt.close(fig)
    (folder/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,default=ROOT/'results'/'spectral-trial')
    main(p.parse_args().folder)
