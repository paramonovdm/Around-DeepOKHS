import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from deep_spectral import ROOT,SEEDS


def main(folder):
    rows = np.genfromtxt(folder/'scores.csv',names=True,delimiter=',',dtype=None,encoding='utf8')
    rng = np.random.default_rng(715)
    bootstrap = rng.integers(0,len(SEEDS),(10000,len(SEEDS)))
    lines = ['# Помогает ли нейросети предпочтение медленных мод?','',
             'Сравните нейросеть без предпочтения (mlp-closure) и со штрафом за быстрое затухание (mlp-slow). Ориентир true-slow использует известные медленные функции. Меньший угол означает более близкое пространство, меньшая MSE — лучший прогноз. Приведены медианы 12 повторов. Веса выбирали по валидации.','',
             '| Метод | Дальняя MSE | Ближняя MSE | MSE быстрого выхода | Угол, ° | Ошибка λ |',
             '|---|---:|---:|---:|---:|---:|']
    series = {}
    for method in ['linear-closure','linear-slow','mlp-closure','mlp-slow','true-slow']:
        g = np.sort(rows[rows['method']==method],order='seed')
        np.testing.assert_array_equal(g['seed'],list(SEEDS))
        series[method]=g
        for row in g:
            if method=='true-slow':
                continue
            seedfolder = folder/f"seed-{row['seed']}"
            with np.load(seedfolder/'test.npz') as d, np.load(seedfolder/method/'forecasts.npz') as f:
                mask = d['time']>=4
                np.testing.assert_allclose(np.mean((f['prediction'][:,mask]-d['truth'][:,mask])**2),
                                           row['late'],rtol=1e-12)
        lines.append('| '+method+' | '+' | '.join(f'{np.median(g[key]):.6g}' for key in ['late','early','fast','angle','eig_error'])+' |')
    fig,axes = plt.subplots(1,2,figsize=(8,3.5),layout='constrained')
    for ax,metric in zip(axes,['late','angle']):
        a,b = series['mlp-closure'][metric],series['mlp-slow'][metric]
        effect = b/a if metric=='late' else b-a
        lo,hi = np.percentile(np.median(effect[bootstrap],axis=1),[2.5,97.5])
        lines += ['',f'{"Отношение дальних MSE (mlp-slow / mlp-closure)" if metric=="late" else "Изменение угла, ° (mlp-slow − mlp-closure)"}. Медиана {np.median(effect):.5g}, 95%-й интервал [{lo:.5g}, {hi:.5g}]. Улучшение в {sum(b<a)} из 12 повторов.']
        for x,y in zip(a,b):
            ax.plot([0,1],[x,y],'-o',alpha=.55,ms=3)
        ax.set_xticks([0,1],['Базовая MLP','MLP + предпочтение'])
        ax.set_ylabel('Дальняя MSE' if metric=='late' else 'Угол, °')
    fig.savefig(folder/'paired.png',dpi=150)
    plt.close(fig)
    (folder/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,default=ROOT/'results'/'deep-spectral')
    main(p.parse_args().folder)
