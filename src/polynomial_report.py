"""Summarize per-seed comparisons, keeping the two independent test samples separate."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
from calibrate import ROOT, CASES, SEEDS
from polynomial_trial import AUTO, FIXED, REDUCED, SPLITS
from report import NAMES

PAIRS = [('hybrid','net'),('affine','net'),('hybrid','affine'),('poly','hybrid'),
         ('six1','six0'),('six2','six0'),('six5','six0'),('six2','six1'),
         ('six5','six1'),('hybrid2','net2')]


def report(root):
    with (root/'scores.csv').open() as f:
        data = {(r['case'],int(r['seed']),r['split'],r['stage'],r['method']):r
                for r in csv.DictReader(f)}
    def get(name,split='new',stage='joint',field='mse'):
        return np.array([[float(data[c,s,split,stage,name][field]) for s in SEEDS] for c in CASES])
    lines = ['# Словари и точность прогноза','',
             '[Обозначения методов](REPORT.md) · [Исходные значения](scores.csv)','',
             '## Степень и ранг в полной модели','',
             'В ячейке указаны степень / ранг после SVD. Степень 0 означает только энкодер.','',
             '| Система | 41 | 53 | 67 |','|---|---:|---:|---:|']
    for i,c in enumerate(CASES):
        ds,rs = (get('hybrid',field=k)[i].astype(int) for k in ('degree','rank'))
        lines.append('| '+NAMES[c]+' | '+' | '.join(f'{d} / {r}' for d,r in zip(ds,rs))+' |')
    for split in SPLITS:
        for stage in ('joint','start'):
            lines.extend(['',f'## {split} · {stage}', '',
                          'Медианы трёх MSE. У каждого метода одинаковые тестовые начальные состояния.', ''])
            for keys in (AUTO,FIXED,REDUCED):
                lines += ['| Система | '+' | '.join(keys)+' |','|---|'+'---:|'*len(keys)]
                for i,c in enumerate(CASES):
                    cells = [f'{np.median(get(k,split,stage)[i]):.5g}' for k in keys]
                    lines.append('| '+NAMES[c]+' | '+' | '.join(cells)+' |')
                lines.append('')
            lines += ['Сравнения внутри 18 нелинейных моделей. В последнем столбце указано '
                      'изменение MSE по медиане парных отношений. Относительный допуск равен 10⁻⁶.', '',
                      '| Метод | Контроль | Лучше | Равно | Хуже | Изменение |','|---|---|---:|---:|---:|---:|']
            for m,b in PAIRS:
                ratio = (get(m,split,stage)/get(b,split,stage))[1:]
                wins,losses = np.sum(ratio<1-1e-6),np.sum(ratio>1+1e-6)
                lines.append(f'| {m} | {b} | {wins} | {ratio.size-wins-losses} | {losses} | {np.median(ratio)-1:+.2%} |')
    (root/'TABLES.md').write_text('\n'.join(lines)+'\n')
    pairs = [PAIRS[j] for j in (0,2,4,5,6,9)]
    vals = np.column_stack([np.median((get(a)/get(b))[1:],axis=1) for a,b in pairs])
    labels = ['Полный поиск\nк энкодеру','Полный поиск\nк степени ≤ 1','До степени 1\nранг 6',
              'До степени 2\nранг 6','До степени 5\nранг 6','После сжатия\nранг 2']
    fig,ax = plt.subplots(figsize=(12.5,6.1))
    fig.subplots_adjust(left=.19,right=.975,bottom=.22,top=.693)
    fig.text(.035,.914,'Когда полиномы улучшают прогноз',fontsize=20,weight='bold',color='#152f45')
    fig.text(.035,.85,'Изменение MSE  •  медиана трёх парных сравнений на 512 новых стартах',fontsize=12)
    ax.imshow(np.log2(vals),aspect='auto',cmap='BrBG_r',norm=TwoSlopeNorm(vmin=-3,vcenter=0,vmax=3))
    for i,j in np.ndindex(vals.shape):
        a = vals[i,j]
        number = f'{100*(a-1):+.1f}%'.replace('.',',').replace('-','−') if abs(a-1)>1e-6 else '0%'
        ax.text(j,i,number,ha='center',va='center',weight='bold',fontsize=11,
                color='white' if abs(np.log2(a))>1.6 else '#112b3e')
    ax.set_xticks(np.arange(len(labels)),labels)
    ax.set_yticks(np.arange(len(CASES)-1),[NAMES[c] for c in list(CASES)[1:]])
    ax.xaxis.tick_top()
    ax.tick_params(length=0,labelsize=11,pad=7)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for x in np.arange(.5,len(labels)-1):
        ax.axvline(x,color='white',lw=4 if x in (1.5,4.5) else 1)
    for y in np.arange(.5,5):
        ax.axhline(y,color='white',lw=1)
    fig.text(.035,.149,'Зелёный — снижение ошибки',color='#00635b',weight='bold',fontsize=11)
    fig.text(.38,.149,'Коричневый — рост ошибки',color='#8a4516',weight='bold',fontsize=11)
    fig.text(.035,.091,'При рангах 6 и 2 контроль — модель без полиномов с тем же рангом. В полном поиске степень (0–5) и ранг подбираются по валидации.',fontsize=10)
    fig.text(.035,.042,'Линейный пример приведён в таблицах. Его абсолютная ошибка мала при обоих словарях.',fontsize=10)
    fig.savefig(root/'effects.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT/'results'/'polynomials')
    report(p.parse_args().root)
