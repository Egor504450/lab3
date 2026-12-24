from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.datasets import load_iris

SEED = 67
FIG = Path('figures'); DATA = Path('data')
FIG.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)

def save_png(fig, name):
    fig.tight_layout(); fig.savefig(FIG / f'{name}.png', dpi=150); plt.close(fig)

def save_html(fig, name):
    fig.write_html(FIG / f'{name}.html', include_plotlyjs=True)

rng = np.random.default_rng(SEED)
A = rng.normal(0, 1, 1000)
B = rng.uniform(-3, 3, 1000)
C = np.concatenate([rng.normal(-2, 0.5, 500), rng.normal(2, 0.5, 500)])
rng.shuffle(C)

synth = pd.DataFrame({'A': A, 'B': B, 'C': C})
synth.to_csv(DATA / 'synthetic.csv', index=False)
print(synth.head())

raw = load_iris(as_frame=True)
iris = raw.frame.copy()
iris.columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species']
iris['species'] = iris['species'].map(dict(enumerate(raw.target_names)))
features = iris.columns[:4].tolist()
species = raw.target_names.tolist()
colors = ['tab:blue', 'tab:orange', 'tab:green']
pcolors = ['#1f77b4', '#ff7f0e', '#2ca02c']
iris.to_csv(DATA / 'iris.csv', index=False)

print(iris.head())
print('Размер:', iris.shape)
print('\nТипы:'); print(iris.dtypes)
print('\nПропуски:'); print(iris.isna().sum())
print('\nЧисло наблюдений по видам:'); print(iris['species'].value_counts())

def describe(df):
    main = df.agg(['count', 'min', 'max', 'mean', 'median', 'std']).T
    q1, q3 = df.quantile(0.25), df.quantile(0.75)
    spread = pd.DataFrame({'Q0.25': q1, 'Q0.75': q3, 'R': df.max() - df.min(), 'IQR': q3 - q1})
    return main, spread

for name, df in [('Синтетические выборки (усл. ед.)', synth), ('Iris, см', iris[features])]:
    main, spread = describe(df)
    print(name); print(main.round(3)); print(spread.round(3))

by_species = iris.groupby('species')['petal_length'].agg(['count', 'mean', 'median', 'std'])
print(by_species.round(3))

A_sorted = np.sort(A)
print('Первые пять:  ', A_sorted[:5].round(4))
print('Последние пять:', A_sorted[-5:].round(4))
print('Наибольшее std:', synth.std().idxmax(), round(synth.std().max(), 3))
iqr = iris[features].quantile(.75) - iris[features].quantile(.25)
print('Наибольший IQR в Iris:', iqr.idxmax(), round(iqr.max(), 3), 'см')

edges = np.linspace(synth.min().min(), synth.max().max(), 21)
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True, sharey=True)
for ax, name in zip(axes, synth):
    ax.hist(synth[name], bins=edges, color='lightsteelblue', edgecolor='black')
    ax.axvline(synth[name].mean(), color='red', label='среднее')
    ax.axvline(synth[name].median(), color='black', ls='--', label='медиана')
    ax.set(title=f'Выборка {name}', xlabel='Значение, усл. ед.', ylabel='Число наблюдений')
    ax.legend()
fig.suptitle('Распределения синтетических выборок')
save_png(fig, '1_histograms')

fig = make_subplots(rows=1, cols=3, shared_yaxes=True, subplot_titles=[f'Выборка {n}' for n in synth])
for i, name in enumerate(synth, 1):
    counts, _ = np.histogram(synth[name], edges)
    fig.add_trace(go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=counts, width=np.diff(edges),
                         name=name, showlegend=False), row=1, col=i)
    for value, color, dash, label in [(synth[name].mean(), 'red', 'solid', 'среднее'),
                                      (synth[name].median(), 'black', 'dash', 'медиана')]:
        fig.add_trace(go.Scatter(x=[value, value], y=[0, 190], mode='lines', name=label,
                                 line=dict(color=color, dash=dash), showlegend=i == 1), row=1, col=i)
    fig.update_xaxes(title_text='Значение, усл. ед.', row=1, col=i)
fig.update_yaxes(title_text='Число наблюдений', row=1, col=1)
fig.update_layout(title='Распределения синтетических выборок')
save_html(fig, '1_histograms')

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, k in zip(axes, [5, 15, 40]):
    ax.hist(C, bins=k, range=(C.min(), C.max()), edgecolor='black')
    ax.set(title=f'{k} интервалов', xlabel='Значение, усл. ед.', ylabel='Число наблюдений')
fig.suptitle('Выборка C при разном числе интервалов')
save_png(fig, '2_bins')

counts = iris['species'].value_counts().reindex(species)
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(species, counts, color=colors)
ax.bar_label(bars, labels=[f'{n} ({n / len(iris):.1%})' for n in counts])
ax.set(title='Число растений каждого вида Iris', xlabel='Вид', ylabel='Количество растений, шт.', ylim=(0, 58))
save_png(fig, '3_species')

groups = [iris.loc[iris.species == s, 'petal_length'].to_numpy() for s in species]

fig, ax = plt.subplots(figsize=(7, 5))
ax.boxplot(groups, whis=1.5)
ax.set_xticks([1, 2, 3], species)
ax.set(title='Длина лепестка по видам', xlabel='Вид', ylabel='Длина лепестка, см')
save_png(fig, '4_boxplot')

fig = go.Figure(); rows = []
for s, v, color in zip(species, groups, pcolors):
    q1, med, q3 = np.quantile(v, [.25, .5, .75]); step = 1.5 * (q3 - q1)
    inside = v[(v >= q1 - step) & (v <= q3 + step)]
    out = v[(v < q1 - step) | (v > q3 + step)]
    fig.add_trace(go.Box(x=[s], q1=[q1], median=[med], q3=[q3], lowerfence=[inside.min()],
                         upperfence=[inside.max()], name=s, line_color=color))
    fig.add_trace(go.Scatter(x=[s] * len(out), y=out, mode='markers', marker_color=color, showlegend=False))
    rows.append([s, q1, med, q3, q3 - q1, inside.min(), inside.max(), sorted(out.tolist())])
fig.update_layout(title='Длина лепестка по видам', xaxis_title='Вид', yaxis_title='Длина лепестка, см')
save_html(fig, '4_boxplot')
print(pd.DataFrame(rows, columns=['species', 'Q0.25', 'median', 'Q0.75', 'IQR', 'нижний ус', 'верхний ус', 'выбросы']))

fig, ax = plt.subplots(figsize=(7, 5))
pfig = go.Figure()
for s, color, pc in zip(species, colors, pcolors):
    d = iris[iris.species == s]
    ax.scatter(d.petal_length, d.petal_width, color=color, label=s, alpha=.7)
    pfig.add_trace(go.Scatter(x=d.petal_length, y=d.petal_width, mode='markers', name=s, marker_color=pc, opacity=.7))
ax.set(title='Размеры лепестков ирисов', xlabel='Длина лепестка, см', ylabel='Ширина лепестка, см')
ax.legend(title='Вид'); save_png(fig, '5_scatter')
pfig.update_layout(title='Размеры лепестков ирисов', xaxis_title='Длина лепестка, см',
                   yaxis_title='Ширина лепестка, см', legend_title='Вид')
save_html(pfig, '5_scatter')

corr = iris[features].corr()
fig = go.Figure(go.Heatmap(z=corr.values, x=features, y=features, zmin=-1, zmax=1, colorscale='RdBu_r',
                           text=corr.values, texttemplate='%{text:.2f}', colorbar_title='r'))
fig.update_layout(title='Корреляции Пирсона измерений Iris (r безразмерен)',
                  xaxis_title='Признак (измерен в см)', yaxis_title='Признак (измерен в см)',
                  yaxis_autorange='reversed', width=750, height=600)
save_html(fig, '6_correlation')
print(corr.round(2))

pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack().dropna()
best = pairs.abs().idxmax()
print(best, round(pairs[best], 3))

def ecdf(values):
    x, cnt = np.unique(values, return_counts=True)
    return x, np.cumsum(cnt) / len(values)

def plot_ecdf(samples, cols, title, xlabel, name, mark=None):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    lo = min(np.min(v) for v in samples.values()); hi = max(np.max(v) for v in samples.values())
    for (label, v), color in zip(samples.items(), cols):
        x, y = ecdf(v); med = np.median(v)
        ax.step(np.r_[lo - .2, x, hi + .2], np.r_[0, y, 1], where='post', color=color, label=label)
        ax.axvline(med, color=color, ls=':', label=f'медиана {label}: {med:.2f}')
    ax.axhline(.5, color='gray', ls='--', lw=1, label='уровень 0.5')
    if mark is not None:
        ax.axvline(mark, color='black', lw=1, label=f'{mark} см')
    ax.set(title=title, xlabel=xlabel, ylabel='Накопленная доля наблюдений', ylim=(0, 1.02))
    ax.legend(fontsize=8); save_png(fig, name)

plot_ecdf({n: synth[n].to_numpy() for n in synth}, colors,
          'ЭФР синтетических выборок', 'Значение, усл. ед.', '8a_ecdf_synthetic')
plot_ecdf(dict(zip(species, groups)), colors,
          'ЭФР длины лепестка по видам', 'Длина лепестка, см', '8b_ecdf_iris', mark=4)

print(pd.DataFrame({'число ≤ 4 см': [(v <= 4).sum() for v in groups],
              'всего': [len(v) for v in groups],
              'доля': [(v <= 4).mean() for v in groups],
              'ЭФР в медиане': [(v <= np.median(v)).mean() for v in groups]}, index=species))

x = iris.loc[iris.species == 'versicolor', 'petal_length'].to_numpy()
n = len(x); x_mean, x_med = x.mean(), np.median(x)
print(f'n = {n}, среднее = {x_mean:.3f} см, медиана = {x_med:.3f} см')

boot_rng = np.random.default_rng(SEED)
samples = boot_rng.choice(x, size=(1000, n), replace=True)
boot = pd.DataFrame({'mean': samples.mean(axis=1), 'median': np.median(samples, axis=1)})
boot.to_csv(DATA / 'bootstrap.csv', index=False)
print(boot.head())

summary = boot.agg(['mean', 'std', 'min', 'max', 'nunique']).T
summary['q2.5'] = boot.quantile(.025); summary['q97.5'] = boot.quantile(.975)
print(summary.round(4))

edges = np.linspace(boot.min().min(), boot.max().max(), 26)
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True, sharey=True)
for ax, col, ref, title in zip(axes, boot, [x_mean, x_med], ['Средние', 'Медианы']):
    ax.hist(boot[col], bins=edges, edgecolor='black')
    ax.axvline(ref, color='red', label=f'исходная выборка: {ref:.2f} см')
    ax.set(title=f'{title} 1000 бутстреп-выборок', xlabel='Длина лепестка, см', ylabel='Число выборок')
    ax.legend()
save_png(fig, '9_bootstrap')
