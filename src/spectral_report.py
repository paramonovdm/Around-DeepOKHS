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
    lines = ['# Проверка предпочтения медленных мод', '',
             'В таблицах приведены медианы по 24 повторам. Угол и спектральная ошибка всегда измерены до целевого медленного пространства. Невязка вычислена по истинному генератору только для оценки.','']
    fig,axes = plt.subplots(2,2,figsize=(9,7),layout='constrained')
    for i,q in enumerate([.8,1.]):
        series = {}
        lines += [f'## Порядок {q}','',
                  '| Метод | Макс. угол, ° | Макс. ошибка λ | Отн. невязка | MSE ранняя | MSE дальняя | MSE быстрых координат, дальняя |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for m in METHODS+['validation_pairs']:
            g = np.sort(data[(data['q']==q)&(data['method']==m)],order='seed')
            np.testing.assert_array_equal(g['seed'],list(SEEDS))
            series[m] = g
            vals = [np.median(g[k]) for k in ['angle_deg','eig_max_error','closure','early','late','fast_output']]
            lines.append('| '+m+' | '+' | '.join(f'{v:.5g}' for v in vals)+' |')
        lines += ['','Отношения ошибок рассчитаны внутри каждого повтора, затем взята медиана. Интервалы — парный процентильный bootstrap (10 000 выборок).','']
        for key,num,den in [('late','slow','closure'),('fast_output','slow','closure'),('fast_output','fast','slow'),('late','validation_pairs','slow')]:
            ratios = series[num][key]/series[den][key]
            lo,hi = interval(ratios)
            lines.append(f'- {key}, {num}/{den}: {np.median(ratios):.5g}, 95% [{lo:.5g}, {hi:.5g}], числитель меньше в {sum(ratios<1)}/24.')
        for j,key in enumerate(['late','angle_deg']):
            ax = axes[i,j]
            for u,v in zip(series['closure'][key],series['slow'][key]):
                ax.plot([0,1],[u,v],'-o',ms=2,alpha=.45,color='#276c8d')
            ax.set_xticks([0,1],['Только невязка','Медленные моды'])
            ax.set_yscale('log')
            ax.set_title(f'q = {q} · '+('Дальняя MSE' if j==0 else 'Угол, градусы'))
    lines += ['','closure минимизирует невязку. slow и fast добавляют спектральное предпочтение. eigh использует прямое разложение оценки генератора, oracle знает истинное медленное пространство и генератор. Дополнительный контроль validation_pairs перебирает все 15 пар собственных векторов оценённой матрицы с выбором по дальнему прогнозу на валидации. Для всех вариантов используется одинаковая процедура восстановления.']
    fig.savefig(folder/'paired.png',dpi=150)
    plt.close(fig)
    (folder/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,default=ROOT/'results'/'spectral-trial')
    main(p.parse_args().folder)
