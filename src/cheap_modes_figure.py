"""Generate the amplitude crossover figure from the paired experiment."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot(folder):
    with (folder/'amplitude.csv').open() as source:
        rows = list(csv.DictReader(source))
    gain = np.fromstring(rows[0]['gains'], sep=' ')
    scales = sorted({int(row['scale']) for row in rows})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained')
    grid = np.geomspace(1, 80)
    for i, label in enumerate(['−0.2', '−0.45', '−1.2', '−2.5']):
        score = gain[i] * (grid**2 if i >= 2 else np.ones_like(grid))
        axes[0].loglog(grid, score, label=f'λ = {label}', lw=2)
    for threshold in [np.sqrt(gain[1]/gain[2]), np.sqrt(gain[0]/gain[3])]:
        axes[0].axvline(threshold, linestyle=':', color='0.4', lw=1)
    axes[0].set(ylabel='Средний квадрат вклада моды', title='Какие две моды дают больший вклад')
    axes[0].legend(fontsize=9)
    colors = ['#217560', '#db912a', '#5364a0']
    for pair, label, color in zip(['0 1', '0 2', '2 3'], ['две медленные', 'медленная и быстрая', 'две быстрые'], colors):
        share = [np.mean([row['oracle'] == pair for row in rows if int(row['scale']) == s]) for s in scales]
        axes[1].semilogx(scales, share, marker='o', color=color, label=label)
    axes[1].set(ylabel='Доля из 24 тестовых выборок', title='Какая пара фактически выиграла', ylim=(-.05, 1.08))
    axes[1].legend(fontsize=9)
    for ax in axes:
        ax.set_xlabel('Множитель амплитуды двух быстрых мод')
        ax.grid(alpha=.18)
    fig.savefig(folder/'amplitude.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    plot(parser.parse_args().folder)
