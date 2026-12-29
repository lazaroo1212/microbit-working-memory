# -*- coding: utf-8 -*-
"""Figures for the MICRO:BIT analysis (all in English; observed data unless stated otherwise)."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT  = os.path.join(BASE, 'analisis', 'datos_derivados')
FIG  = os.path.join(BASE, 'analisis', 'figuras')
os.makedirs(FIG, exist_ok=True)

tr   = pd.read_csv(os.path.join(OUT, 'trials.csv'))
att  = pd.read_csv(os.path.join(OUT, 'attempts.csv'))
par  = pd.read_csv(os.path.join(OUT, 'participants.csv'))
resL = pd.read_csv(os.path.join(OUT, 'summary_by_length.csv'))
resP = pd.read_csv(os.path.join(OUT, 'summary_by_position.csv'))
rtp  = pd.read_csv(os.path.join(OUT, 'rt_paired.csv'))
haz  = pd.read_csv(os.path.join(OUT, 'first_error_hazard.csv'))
MAXL = int(tr.length.max())

AZ, NA, VE, RO = '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'
plt.rcParams.update({'font.size': 10, 'axes.titlesize': 11, 'axes.titleweight': 'bold',
                     'figure.facecolor': 'white', 'axes.grid': True, 'grid.alpha': .3})

def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=200, bbox_inches='tight')
    plt.close(fig); print('OK', name)

# ---------------- Figure 1: participants and responses per length ----------------
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].bar(resL.length, resL.participants, color=AZ)
for _, r in resL.iterrows():
    ax[0].text(r.length, r.participants + .4, f"{r.participants:.0f}", ha='center', fontsize=8)
ax[0].set(xlabel='Sequence length (round number)', ylabel='No. of participants',
          title='A. Participants reaching each length', xticks=range(1, MAXL+1))
ax[1].bar(resL.length, resL.responses, color=NA)
for _, r in resL.iterrows():
    ax[1].text(r.length, r.responses + 6, f"{r.responses:.0f}", ha='center', fontsize=8)
ax[1].set(xlabel='Sequence length (round number)', ylabel='No. of logged responses',
          title='B. Responses available per length', xticks=range(1, MAXL+1))
save(fig, 'f01_contribution_by_length.png')

# ---------------- Figure 2: accuracy by length ----------------
fig, ax = plt.subplots(figsize=(10, 4.6))
RNG = np.random.default_rng(7)
for L, g in tr.groupby('length'):
    pp = g.groupby('participant')['correct'].mean()
    x = L + RNG.uniform(-.16, .16, len(pp))
    ax.scatter(x, pp, s=14, color=AZ, alpha=.35, edgecolor='none', zorder=2)
ax.errorbar(resL.length, resL.acc_mean_part,
            yerr=[resL.acc_mean_part - resL.acc_ci_low, resL.acc_ci_high - resL.acc_mean_part],
            fmt='D', color='black', capsize=3, markersize=5, zorder=3,
            label='Mean across participants ± 95% CI (bootstrap)')
ax.set(xlabel='Sequence length (round number)', ylabel='Per-element accuracy (proportion)',
       title='Per-element accuracy by load (observed data, one point per participant and length)',
       xticks=range(1, MAXL+1),
       xticklabels=[f"{L}\n(n={int(resL[resL.length==L].participants.iloc[0])})" for L in range(1, MAXL+1)],
       ylim=(0, 1.03))
ax.legend(loc='lower left', fontsize=8, title='n = participants with data', title_fontsize=8)
save(fig, 'f02_accuracy_by_length.png')

# ---------------- Figure 3: accuracy by position, per length ----------------
Ls = [4, 5, 6, 7, 8, 9, 10]
fig, axs = plt.subplots(2, 4, figsize=(13, 6.5), sharey=True)
slots = [(0,0),(0,1),(0,2),(0,3),(1,0),(1,1),(1,2)]
for k, L in enumerate(Ls):
    ax = axs[slots[k]]
    g = resP[(resP.length == L) & (resP.acc_ci_low.notna())]
    ax.plot(g.position, g.acc_mean_part, 'o-', color=AZ, markersize=5)
    ax.fill_between(g.position, g.acc_ci_low, g.acc_ci_high, color=AZ, alpha=.15)
    for _, r in g.iterrows():
        ax.annotate(f"{r.participants:.0f}", (r.position, .44), ha='center', fontsize=7, color='#555')
    ax.set(title=f'Length {L} (round {L})', xlabel='Position', xticks=range(1, L+1))
    if slots[k][1] == 0: ax.set_ylabel('Per-element accuracy', fontsize=9)
    ax.set_ylim(0, 1.03)
axc = axs[1,3]
axc.errorbar(resL[resL.length<=10].length, resL[resL.length<=10].acc_mean_part,
    yerr=[resL[resL.length<=10].acc_mean_part-resL[resL.length<=10].acc_ci_low,
          resL[resL.length<=10].acc_ci_high-resL[resL.length<=10].acc_mean_part],
    fmt='D-', color='black', capsize=3, markersize=4)
axc.set(title='Overall accuracy by length\n(comparison)', xlabel='Length')
fig.tight_layout(rect=[0, 0, 1, 0.98])
save(fig, 'f03_accuracy_by_position.png')

# ---------------- Figure 4: heatmap accuracy by length × position ----------------
piv = resP.pivot_table(index='length', columns='position', values='acc_mean_part')
cnt = resP.pivot_table(index='length', columns='position', values='participants')
fig, ax = plt.subplots(figsize=(9.5, 6))
mat = np.full(piv.shape, np.nan); annot = np.empty(piv.shape, dtype=object)
for i, L in enumerate(piv.index):
    for j, p in enumerate(piv.columns):
        if p <= L and not np.isnan(piv.loc[L, p]):
            mat[i, j] = piv.loc[L, p]
            n = cnt.loc[L, p]
            annot[i, j] = f"{piv.loc[L,p]:.2f}\nn={n:.0f}" if n >= 10 else f"({piv.loc[L,p]:.2f})\nn={n:.0f}"
mask = ~np.isnan(mat)
im = ax.imshow(np.where(mask, mat, np.nan), cmap='Blues', vmin=0, vmax=1, aspect='auto')
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        if mask[i, j]:
            fs = 8.5 if cnt.iloc[i, j] >= 10 else 7.5
            ax.text(j, i, annot[i, j], ha='center', va='center', fontsize=fs, color='white' if piv.loc[piv.index[i], piv.columns[j]]>0.6 else 'black',
                    style='italic' if cnt.iloc[i, j] < 10 else 'normal')
        else:
            ax.text(j, i, '—', ha='center', va='center', fontsize=9, color='#999')
ax.set_xticks(range(len(piv.columns)), piv.columns)
ax.set_yticks(range(len(piv.index)), piv.index)
ax.set(xlabel='Position within the sequence', ylabel='Length (round number)')
ax.set_title('Accuracy by length and position\n(mean across participants; "( )" = n<10 participants; "—" = no data)',
             fontweight='bold')
ax.grid(False)
plt.colorbar(im, ax=ax, label='Per-element accuracy')
save(fig, 'f04_heatmap_length_position.png')

# ---------------- Figure 5: time by accuracy ----------------
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={'width_ratios': [1, 1.3]})
ax = axs[0]
data = [tr[tr.correct==1].time_ms, tr[tr.correct==0].time_ms]
bp = ax.boxplot(data, tick_labels=['Correct', 'Error'], whis=(5, 95), showfliers=False, patch_artist=True)
for b, c in zip(bp['boxes'], [AZ, NA]): b.set_facecolor(c); b.set_alpha(.45)
RNG = np.random.default_rng(3)
for i, dd in enumerate(data, 1):
    x = i + RNG.uniform(-.12, .12, len(dd))
    ax.scatter(x, dd, s=7, alpha=.25, color=['#1f77b4', '#ff7f0e'][i-1])
for i, m in enumerate([np.median(d) for d in data], 1):
    ax.scatter(i, m, marker='D', color='black', zorder=5, s=30)
    ax.annotate(f'{m:.0f} ms', (i, m), xytext=(14, 6), textcoords='offset points', fontsize=9)
ax.set(yscale='log', ylabel='Response time (ms, log scale)',
       title='A. Time distribution by accuracy\n(boxes: IQR; whiskers: P5–P95; diamonds: median; points: responses)',
       xticklabels=['Correct', 'Error'])
ax = axs[1]
ax.plot([0, 1], [rtp.median_correct, rtp.median_error], color='#bbb', lw=.8, zorder=1)
ax.scatter(np.zeros(len(rtp)), rtp.median_correct, color=AZ, s=22, zorder=2, label='Median of correct')
ax.scatter(np.ones(len(rtp)), rtp.median_error, color=NA, s=22, zorder=2, label='Median of errors')
ax.axhline(np.median(rtp.median_correct), color=AZ, ls=':', lw=1, alpha=.6)
ax.axhline(np.median(rtp.median_error), color=NA, ls=':', lw=1, alpha=.6)
ax.set(xticks=[0, 1], xticklabels=['Correct responses', 'Erroneous responses'],
       ylabel='Median time per participant (ms, positions ≥ 2)',
       title=f'B. Within-participant comparison (n={len(rtp)})\nerrors slower in {int((rtp.median_error>rtp.median_correct).sum())} of {len(rtp)} participants')
ax.legend(fontsize=8)
save(fig, 'f05_time_by_accuracy.png')

# ---------------- Figure 6: time by length ----------------
fig, ax = plt.subplots(figsize=(10, 4.4))
med1  = tr[tr.is_pos1==1].groupby('length').time_ms.median()
med2  = tr[tr.is_pos1==0].groupby('length').time_ms.median()
q1 = tr[tr.is_pos1==1].groupby('length').time_ms.quantile([.25,.75]).unstack()
q2 = tr[tr.is_pos1==0].groupby('length').time_ms.quantile([.25,.75]).unstack()
ax.plot(med1.index, med1, 'o-', color=NA, label='Position 1 (start of attempt)')
ax.fill_between(q1.index, q1[.25], q1[.75], color=NA, alpha=.15)
ax.plot(med2.index, med2, 's-', color=AZ, label='Positions ≥ 2')
ax.fill_between(q2.index, q2[.25], q2[.75], color=AZ, alpha=.15)
for x_, (lo, hi) in q1.iterrows():
    ax.annotate(f"{med1[x_]:.0f}", (x_, med1[x_]), xytext=(0, 8), textcoords='offset points', ha='center', fontsize=7.5)
ax.set(xlabel='Sequence length (round number)', ylabel='Median time (ms; band: IQR)',
       title='Position 1 is timed from the ▶ cue; later positions from the previous ✓',
       xticks=range(1, MAXL+1), ylim=(0, None))
ax.legend(fontsize=9)
save(fig, 'f06_time_by_length.png')

# ---------------- Figure 7: first error ----------------
fails = att[~att.completed_no_error]
fig, axs = plt.subplots(1, 3, figsize=(14, 4.4), gridspec_kw={'width_ratios': [1.2, 1.2, 1.1]})
ax = axs[0]
comp = att.groupby('length')['completed_no_error'].agg(['sum','size'])
comp['fail'] = comp['size'] - comp['sum']
ax.bar(comp.index, comp['sum'], color=AZ, label='Rounds completed without error')
ax.bar(comp.index, comp['fail'], bottom=comp['sum'], color=NA, label='Rounds with error')
for L in comp.index:
    if comp.loc[L,'size']>0:
        ax.text(L, comp.loc[L,'size']+.6, f"{comp.loc[L,'size']:.0f}", ha='center', fontsize=7.5)
ax.set(xlabel='Length (round number)', ylabel='No. of rounds (attempts)',
       title='A. Rounds with and without error\n(lengths 11–13: ≤3 participants)',
       xticks=range(1, MAXL+1), ylim=(0, comp['size'].max()+22))
ax.legend(fontsize=7.5, loc='upper right')
ax = axs[1]
RNG = np.random.default_rng(11)
for L, g in fails.groupby('length'):
    x = np.full(len(g), L) + RNG.uniform(-.2, .2, len(g))
    ax.scatter(x, g.first_error_pos, s=11, color=RO, alpha=.4)
fe_med = fails.groupby('length')['first_error_pos'].median()
ax.plot(fe_med.index, fe_med, 'o', color='black', markersize=4, label='Median (not connected\nacross lengths without data)')
ax.set(xlabel='Length (round number)', ylabel='Position of first error',
       title='B. Position of the first error\n(only rounds with error; flawless\nrounds are excluded here)',
       xticks=range(1, MAXL+1))
ax.legend(fontsize=7.5)
ax = axs[2]
bands = {'1–4': (1,4), '5–7': (5,7), '8–10': (8,10), '≥11': (11,13)}
for c, (lab, (a, b)) in enumerate(bands.items()):
    sub = haz[(haz.length>=a) & (haz.length<=b)]
    g = sub.groupby('position').agg(err=('n_error','sum'), reach=('n_reaching','sum'))
    g = g[g.reach >= 5]          # only positions with at least 5 arrivals within the band
    ax.plot(g.index, g.err/g.reach, 'o-', color=[AZ,NA,VE,'#9467bd'][c], label=lab)
ax.set(xlabel='Position within the sequence', ylabel='Risk of first error',
       title='C. Error risk by position\n(conditional on reaching; includes\nflawless rounds; ≥5 arrivals per point)', xticks=range(1, 14))
ax.set_ylim(0, 1)
ax.legend(title='Length', fontsize=8, title_fontsize=8)
save(fig, 'f07_first_error.png')

# ---------------- Figure 8: maximum length completed ----------------
fig, ax = plt.subplots(figsize=(8.5, 4))
mc = par.max_length_completed.value_counts().sort_index()
ax.bar(mc.index, mc.values, color=AZ, width=.7)
for L, n in mc.items():
    ax.text(L, n+.25, f"{n:.0f}", ha='center', fontsize=9, zorder=5, bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none'))
media, mediana = par.max_length_completed.mean(), par.max_length_completed.median()
ax.axvline(media, color=RO, ls='--', lw=1.2, label=f'Mean = {media:.1f}')
ax.axvline(mediana, color='black', ls=':', lw=1.2, label=f'Median = {mediana:.0f}')
ax.set(xlabel='Maximum length completed without errors (round number)', ylabel='No. of participants',
       title='Maximum length completed without errors (n = 40 participants)',
       xticks=range(1, MAXL+1), ylim=(0, mc.max()+2.5))
ax.legend(fontsize=9)
save(fig, 'f08_max_length_completed.png')

print('\nFigures saved in', FIG)
