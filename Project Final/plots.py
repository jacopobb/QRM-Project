from config import alpha, beta, pairs, pair_x1, pair_x2, benchmark, H
from matplotlib.ticker import FuncFormatter
import matplotlib.pyplot as plt
import matplotlib.dates as dates
import pandas as pd
import numpy as np
import os

#This file only draws: every number was already saved in the csv files

MEASURES = ['VaR', 'CoVaR', 'MES']
LEVELS = list(zip(alpha, beta))
TITLE = {'normal': 'normal distribution', 't': 't distribution', 'paper': 'parameters of the paper', 'data': 'parameters of our data'}

#Color for the approach and dashed line for the 10 minutes, red is only for the value without noise
LINES = [('raw', None, '#191919', '-', 'With noise, 1 min'),
         ('over', 288, '#257de0', '-', 'Overlapping, 5 min'), ('over', 144, '#257de0', '--', 'Overlapping, 10 min'),
         ('sub', 288, '#00b894', '-', 'Subsampling, 5 min'), ('sub', 144, '#00b894', '--', 'Subsampling, 10 min')]
RED = '#ec4647'

plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.grid': True, 'grid.color': '#e4e4e4', 'grid.linewidth': 0.6,
                     'axes.edgecolor': '#999999', 'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False})


def save(fig, name):
    #One pdf for each figure
    fig.savefig(f"Figures/{name}.pdf", bbox_inches='tight')
    plt.close(fig)
    print("Saved", name)


def sort_methods(table):
    #Same order of the paper: realized measures, normal, RV, DCC and HS, and then the minutes
    order = ['raw', 'over', 'sub', 'norm', 'RV', 'DCC', 'HS']
    name = table['Name'].str.replace('CoCAViaR-', '')
    position = name.apply(lambda x: next((k for k, method in enumerate(order) if x.startswith(method)), -1))
    minutes = name.str.extract(r'(\d+)', expand=False).fillna(0).astype(int)
    return table.assign(Position=position, Min=minutes).sort_values(['Crisis', 'Position', 'Min', 'Name'], kind='stable').drop(columns=['Position', 'Min'])


def plot_n(table, source, distribution, name):
    #Fig. 1-2: mean of the estimates when the number of returns in one day changes
    table = table[(table['Parameters'] == source) & (table['Distribution'] == distribution)]
    fig, axes = plt.subplots(3, 3, figsize=(11, 8), sharex=True, layout='constrained')

    for i, (a, b) in enumerate(LEVELS):
        for j, measure in enumerate(MEASURES):
            ax = axes[i, j]
            panel = table[(table['Alpha'] == a) & (table['Beta'] == b) & (table['Measure'] == measure)]
            for method, c, color, style, label in LINES:
                line = panel[panel['Method'] == method]
                if c is not None:
                    line = line[line['C'] == c]
                line = line.sort_values('N')
                ax.plot(line['N'], line['Mean'], color=color, linestyle=style, linewidth=1.5, marker='o', markersize=3, label=label)
            ax.axhline(panel['True'].iloc[0], color=RED, linewidth=1.8, label='True value, without noise')
            ax.set_title(f"{measure}, {a * 100:g}%" if measure != 'CoVaR' else f"CoVaR, {a * 100:g}% and {b * 100:g}%")
            if i == 2:
                ax.set_xlabel('n, returns in one day')

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=6, frameon=False)
    fig.suptitle(f"Mean of the simulated estimates: {TITLE[distribution]}, {TITLE[source]}")
    save(fig, name)


def plot_c(table, source, distribution, method, name):
    #Fig. E.7-E.10: typical error of one day when the sampling frequency c changes
    table = table[(table['Parameters'] == source) & (table['Distribution'] == distribution) & (table['Method'] == method)]
    fig, axes = plt.subplots(3, 3, figsize=(11, 7.5), sharex=True, layout='constrained')

    for i, (a, b) in enumerate(LEVELS):
        for j, measure in enumerate(MEASURES):
            ax = axes[i, j]
            line = table[(table['Alpha'] == a) & (table['Beta'] == b) & (table['Measure'] == measure)].sort_values('C')
            best = line.loc[line['RMSE'].idxmin()]
            ax.semilogx(line['C'], line['RMSE'], color='#257de0', linewidth=1.8)
            #We show the point with the smallest error
            ax.scatter(best['C'], best['RMSE'], color=RED, s=30, zorder=3)
            ax.annotate(f"c = {best['C']:.0f}", (best['C'], best['RMSE']), xytext=(0, 9), textcoords='offset points', ha='center')
            ax.set_xticks([24, 48, 96, 144, 288, 720, 1440], labels=['24', '48', '96', '144', '288', '720', '1440'])
            ax.minorticks_off()
            ax.set_title(f"{measure}, {a * 100:g}%" if measure != 'CoVaR' else f"CoVaR, {a * 100:g}% and {b * 100:g}%")
            if j == 0:
                ax.set_ylabel('RMSE')
            if i == 2:
                ax.set_xlabel('c, returns in one day after the sampling (log scale)')

    approach = 'Overlapping' if method == 'over' else 'Subsampling'
    fig.suptitle(f"{approach}: RMSE for each c, {TITLE[distribution]}, {TITLE[source]}. The red point is the smallest error")
    save(fig, name)


def plot_H(name):
    #Fig. 3: distribution of the daily scaling index of each pair
    table = pd.read_csv("Dataset/daily_H.csv")
    values = [table.loc[table['Pair'] == pair, 'H'].dropna().to_numpy() for pair in pairs]
    fig, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')

    #The horizontal lines are maximum, 95% quantile, median, 5% quantile and minimum
    violin = ax.violinplot(values, showmedians=True, showextrema=True, quantiles=[[0.05, 0.95]] * len(pairs), widths=0.7)
    for body in violin['bodies']:
        body.set(facecolor='#257de0', alpha=0.3)
    for part in ['cbars', 'cmins', 'cmaxes', 'cmedians', 'cquantiles']:
        violin[part].set(color='#257de0', linewidth=1.2)

    ax.axhline(H, color=RED, linewidth=1.2, linestyle='--')
    ax.annotate(f"H = {H}", (1, H), xycoords=('axes fraction', 'data'), xytext=(4, 0), textcoords='offset points', va='center')
    ax.set_xticks(range(1, len(pairs) + 1), labels=pairs)
    ax.grid(axis='x', visible=False)
    ax.set_ylabel('Scaling index H')
    ax.set_title('Daily scaling index of each pair. Lines: maximum, 95% quantile, median, 5% quantile, minimum')
    save(fig, name)


def plot_daily_risk(pair, measure, name):
    #Fig. 4-6: one row for each method and one column for each level, only the days of the backtesting
    fig, axes = None, None
    for j, (a, b) in enumerate(LEVELS):
        level = f"{a * 100:g}_{b * 100:g}"
        risk = pd.concat([pd.read_csv(f"Dataset/daily_risk_{level}.csv", parse_dates=['Day']),
                          pd.read_csv(f"Dataset/benchmarks_{level}.csv", parse_dates=['Day'])], ignore_index=True)
        risk = risk[(risk['Crisis'] == pair) & (risk['Other'] == pair_x2)]
        risk = risk[risk['Day'] >= risk.loc[risk['Method'] == benchmark, 'Day'].min()]
        risk['Name'] = risk['Method'].where(risk['Minutes'] == 1440, risk['Method'] + ' ' + risk['Minutes'].astype(str) + ' min')
        risk = sort_methods(risk)
        methods = risk['Name'].unique()

        if fig is None:
            fig, axes = plt.subplots(len(methods), 3, figsize=(11, 1.35 * len(methods)), sharex=True, layout='constrained')
        for i, method in enumerate(methods):
            ax, line = axes[i, j], risk[risk['Name'] == method].sort_values('Day')
            ax.plot(line['Day'], line[measure] * 100, color='#191919', linewidth=0.7)
            ax.xaxis.set_major_locator(dates.YearLocator())
            ax.xaxis.set_major_formatter(dates.DateFormatter('%Y'))
            if j == 0:
                ax.set_ylabel(method)
        axes[0, j].set_title(f"alpha = {a * 100:g}%, beta = {b * 100:g}%")

    fig.suptitle(f"Daily {measure} of {pair} (%)" if measure == 'VaR' else f"Daily {measure} of {pair_x2} when {pair} is in crisis (%)")
    save(fig, name)


def plot_zones(file, pair, measure, a, title, name):
    #Fig. E.11-E.12: result of the test for each method, the X is the method and the benchmark is in (0, 0)
    table = pd.read_csv(f"Dataset/{file}.csv")
    table = table[(table['Crisis'] == pair) & (table['Measure'] == measure) & np.isclose(table['Alpha'], a)]
    table = sort_methods(table)
    rows = int(np.ceil(len(table) / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(9, 1.9 * rows), layout='constrained', squeeze=False)

    for ax, (_, row) in zip(axes.flat, table.iterrows()):
        #Ellipse of the days without difference: its left and right sides are the limits of the VaR
        limit, slope = row['Limit VaR'], row['Omega 12'] / row['Omega 11']
        x = limit * np.cos(np.linspace(np.pi, 0, 400))
        half = np.sqrt((row['Omega 22'] - slope * row['Omega 12']) * np.clip(limit ** 2 - x ** 2, 0, None) / row['Omega 11'])
        lower, upper = slope * x - half, slope * x + half

        x_max = 1.25 * max(limit, abs(row['D VaR']))
        y_max = 1.25 * max(np.abs(upper).max(), np.abs(lower).max(), abs(row['D Measure']))
        ax.axvspan(-x_max, -limit, color='#e5383b', linewidth=0)
        ax.axvspan(limit, x_max, color='#b8b8b8', linewidth=0)
        ax.fill_between(x, upper, y_max, color='#4cc35a', linewidth=0)
        ax.fill_between(x, -y_max, lower, color='#f79a3e', linewidth=0)
        ax.fill_between(x, lower, upper, color='#ffe566', linewidth=0)
        ax.plot(np.append(x, x[::-1]), np.append(upper, lower[::-1]), color='#333333', linewidth=0.8)
        ax.axhline(0, color='#333333', linewidth=0.8, linestyle=':')
        ax.axvline(0, color='#333333', linewidth=0.8, linestyle=':')
        ax.scatter(row['D VaR'], row['D Measure'], marker='x', color='black', s=45, linewidth=2, zorder=3)

        ax.set(xlim=(-x_max, x_max), ylim=(-y_max, y_max), title=f"{row['Name']}: {row['Zone']}")
        ax.grid(visible=False)
        ax.ticklabel_format(style='sci', scilimits=(0, 0))

    for ax in axes.flat[len(table):]:
        ax.axis('off')
    fig.supxlabel('VaR score difference, on the right the method is better than the benchmark')
    fig.supylabel(f'{measure} score difference, above the method is better')
    fig.suptitle(f"{title}: test for (VaR, {measure}), {pair}, {a * 100:g}%, benchmark {benchmark}")
    save(fig, name)


def save_latex(file):
    #Tables in latex, for the Tables 2 and 4 the columns have the same order of the paper
    table = pd.read_csv(f"Dataset/{file}.csv")
    if 'Rank VaR' in table:
        table = sort_methods(table)[['Crisis', 'Name', 'VaR', 'Rank VaR', 'CoVaR', 'Rank CoVaR', 'Zone CoVaR', 'P CoVaR',
                       'MES', 'Rank MES', 'Zone MES', 'P MES']]
    table.to_latex(f"Tables/{file}.tex", index=False, float_format='%.4f', na_rep='', longtable=True, escape=True)
    print("Saved", file)


if __name__ == "__main__":
    os.makedirs("Figures", exist_ok=True)
    os.makedirs("Tables", exist_ok=True)

    #Simulation, with the parameters of the paper and with the ones of our data
    simulation_n = pd.read_csv("Dataset/simulation_n.csv")
    simulation_c = pd.read_csv("Dataset/simulation_c.csv")
    for source in ['paper', 'data']:
        plot_n(simulation_n, source, 'normal', f"fig_1_{source}")
        plot_n(simulation_n, source, 't', f"fig_2_{source}")
        plot_c(simulation_c, source, 'normal', 'over', f"fig_E7_{source}")
        plot_c(simulation_c, source, 't', 'over', f"fig_E8_{source}")
        plot_c(simulation_c, source, 'normal', 'sub', f"fig_E9_{source}")
        plot_c(simulation_c, source, 't', 'sub', f"fig_E10_{source}")

    #Our data
    plot_H("fig_3")
    for number, measure in zip([4, 5, 6], MEASURES):
        plot_daily_risk(pair_x1, measure, f"fig_{number}")

    #Backtesting: in-sample (Table 2) and out-of-sample (Table 4), with and without the black swan in the estimation
    for suffix, title in [('', 'In-sample'), ('_no2015', 'In-sample without 2015'),
                          ('_oos', 'Out-of-sample'), ('_oos_no2015', 'Out-of-sample without 2015')]:
        for number, measure in [('E11', 'CoVaR'), ('E12', 'MES')]:
            plot_zones(f"figures_dm{suffix}", pair_x1, measure, alpha[0], title, f"fig_{number}{suffix}")

    #Tables
    save_latex("table_1")
    for a, b in LEVELS:
        for table in ['table_2', 'table_2_no2015', 'table_4', 'table_4_no2015']:
            save_latex(f"{table}_{a * 100:g}_{b * 100:g}")