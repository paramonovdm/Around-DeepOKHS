"""Generate the two stability tables from saved measurements, without fitting."""
import argparse
import csv
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
CASES = dict(linear='Линейное', logistic='Логистическое', quadratic='Квадратичное',
             lotka='Лотка–Вольтерра', pendulum='Дробный маятник',
             van_der_pol='Ван дер Поль', stuart_landau='Стюарт–Ландау')


def read(path):
    with path.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def select(data, **conditions):
    return [r for r in data if all(r[k] == v if isinstance(v,str) else float(r[k]) == v
                                  for k,v in conditions.items())]


def triple(data, col, **conditions):
    rows = sorted(select(data, **conditions),key=lambda r:int(r['seed']))
    if [int(r['seed']) for r in rows] != [41,53,67]:
        raise ValueError(f'Expected three matched runs for {conditions}')
    return [float(r[col]) for r in rows]


def show(x):
    return f'{x:.4g}'.replace('.',',')


def table(title,rows):
    return '\n'.join(['| '+' | '.join(title)+' |','|---|'+'---:|'*(len(title)-1)]
                     +['| '+label+' | '+' | '.join(show(x) for x in nums)+' |' for label,nums in rows])


def generate(source,out):
    a = read(source/'stability/sensitivity.csv')
    b = read(source/'noise/archive.csv')
    h = read(source/'noise/history.csv')
    s = read(source/'noise/single.csv')
    w = read(source/'noise/worst.csv')
    p = read(source/'noise/physical.csv')
    if [len(x) for x in (a,b,h,s,w,p)] != [33,672,840,168,84,126]:
        raise ValueError('Incomplete stability or noise series')
    gains,noise,history,physical = [],[],[],[]
    for case,label in CASES.items():
        base = dict(case=case,group='diploma')
        v = triple(a,'median_gain',**base)
        gains.append((label,[*v,median(v),max(triple(a,'max_gain',**base)),
                             median(triple(a,'late_noise_mse_factor',**base))]))
        parts = [median(triple(b,'shift',case=case,pct=1,kind=k))
                 for k in ('all','first','later','ar90','bias','multiplicative','spike')]
        noise.append((label,parts))
        history.append((label,[median(triple(source_rows,'rmse',case=case,pct=level,train=0))
                               for source_rows in (s,h) for level in (0,1,5)]))
        physical.append((label,[median(triple(p,col,case=case,mode='history',pct=.1))
                                for col in ('true_gain','pred_gain','ratio','response_error')]))
    law = []
    for r in select(b,kind='later',pct=1):
        law.append((100*abs(float(r['shift'])/float(r['theory_shift'])-1),r))
    law.sort(key=lambda z:z[0],reverse=True)
    if len(law)!=21:
        raise ValueError('Incomplete check of later observations')
    deriv = table(['Система','41','53','67','Медиана','Максимум','Коэффициент MSE'],gains)
    proof = table(['Система','Запуск','По формуле, %','По опыту, %','Расхождение, %'],
                  [(CASES[r['case']],[int(r['seed']),float(r['theory_shift']),float(r['shift']),gap])
                   for gap,r in law])
    (out/'stability').mkdir(parents=True,exist_ok=True)
    (out/'noise').mkdir(parents=True,exist_ok=True)
    (out/'stability/TABLES.md').write_text(f"""# Численная проверка двух формул

[Интерпретация](REPORT.md) · [Математические выводы](../../reports/STABILITY.md) · [Исходные коэффициенты](sensitivity.csv)

## Чувствительность последней точки

Для каждого запуска 41, 53 и 67 указана медиана максимального локального усиления по 32 траекториям. Использованы исходные единицы и евклидова норма всей входной истории. Максимум взят по всем 96 примерам системы. Последний столбец показывает медиану прибавки к MSE конечного состояния на единицу дисперсии независимого шума в каждой координате после точного старта.

{deriv}

## Проверка по всей будущей траектории

Здесь единицы и горизонт другие. Старт известен точно, на последующие наблюдения наложен шум уровня 1% от масштаба каждой координаты. Сравниваем предсказанный и измеренный корень из среднего квадрата изменения, в процентах масштаба. Расхождение равно 100 · |опыт / формула − 1| и вычислено до округления. Строки отсортированы по убыванию расхождения.

{proof}

В первой таблице проверяется производная для наихудшего направления. Во второй — корень из среднего квадрата отклика на случайный шум. Близость второго показателя к расчёту не устанавливает малость первого.

[Результаты по всем типам шума](../noise/archive.csv) · [Скрипт сборки таблиц](../../src/stability_report.py)
""",encoding='utf-8')
    scenarios = table(['Система','Вся история','Старт','После старта','Корреляция 0,9','Сдвиг','Мультипл.','Выброс'],noise)
    forecast = table(['Система','Старт 0%','Старт 1%','Старт 5%','История 0%','История 1%','История 5%'],history)
    response = table(['Система','Решение','Модель','Отношение','Ошибка отклика'],physical)
    thresholds = table(['Система','0%','0,1%','1%','5%','10%','20%'],
        [(label,[median(triple(b,'good_steps',case=c,kind='all',pct=l)) for l in (0,.1,1,5,10,20)])
         for c,label in CASES.items()])
    worst = table(['Система','Случайный шум','По якобиану','Вдоль выбранного направления','Максимум'],
        [(label,[median(triple(b,'shift',case=c,kind='all',pct=1)),
                 median(triple(w,'local_gain',case=c,pct=1)),median(triple(w,'median_gain',case=c,pct=1)),
                 max(triple(w,'max_gain',case=c,pct=1))]) for c,label in CASES.items()])
    (out/'noise/TABLES.md').write_text(f"""# Влияние шума в семи задачах диплома

[Выводы](REPORT.md) · [Протокол](PROTOCOL.md) · [Сводная таблица с интервалами](summary.csv) · [Проверка формулы для точного старта](../stability/TABLES.md)

В таблицах приведены медианы по трём инициализациям, кроме явно указанных максимумов. Шум 1% имеет стандартное отклонение в одну сотую стандартного отклонения канала на чистых обучающих данных.

## Какие измерения важнее

Изменение прогноза при уровне шума 1%, в процентах масштаба данных. В столбце «Старт» испорчена только первая точка доступной истории. В столбце «После старта» искажены все остальные. Полный эффект зависит также от направления ошибок.

{scenarios}

[Все варианты шума](archive.csv). При постоянном сдвиге ошибка канала одна и та же во всей истории. При мультипликативном шуме она зависит от величины измерения. Одиночный выброс имеет ту же ожидаемую суммарную энергию, что и независимые ошибки по времени.

## Если доступна только одна точка

Здесь сравнивается полная нормированная RMSE относительно истинной траектории, в процентах. У двух моделей разная длина доступной истории и одна и та же область оценки будущего. Обе обучены заново на чистых данных. В предыдущей таблице используется одна фиксированная модель с историей.

{forecast}

[Модель с одним стартом](single.csv) · [Модель с историей и все уровни шума обучения](history.csv)

## Сколько шагов подряд сохраняется точность

Количество будущих шагов до первого превышения нормированной RMSE 10% в отдельный момент. Ноль означает превышение на первом шаге. Последний доступный шаг ограничивает оценку сверху. В разных системах доступны 40, 60 или 80 шагов.

{thresholds}

## Если изменилось само движение

Возмущение 0,1% меняет физический старт, затем пересчитываются и наблюдения, и будущее. Для модели с историей сравниваем RMS двух откликов в единицах RMS возмущения старта. Последний столбец измеряет норму разности откликов, делённую на норму возмущения. Отношение вычислено в каждом запуске до взятия медианы.

{response}

[Согласованные траектории](physical.csv)

## Если направление шума выбрано по якобиану

Уровень 1%. Первый столбец — RMS изменения при случайном шуме для 256 стартов. Далее приведены линейное предсказание и фактическое изменение по 32 стартам вдоль локально наиболее чувствительного направления, проверенного с обоими знаками. Числа показывают проценты масштаба. При уровне 1% коэффициент усиления численно совпадает с этим процентом. Максимум взят по всем 96 проверенным стартам. Разные выборки и способы усреднения ограничивают прямое сравнение первого столбца с остальными.

{worst}

[Направления по якобиану](worst.csv) · [Чувствительность последнего момента и проверка формулы](../stability/TABLES.md)
""",encoding='utf-8')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'results')
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    generate(args.source,args.out)
