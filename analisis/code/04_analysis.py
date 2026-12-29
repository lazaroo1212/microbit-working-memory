# -*- coding: utf-8 -*-
"""
Statistical analysis of the MICRO:BIT dataset (all questions in the brief).

Structure:
  A. Load effect (length) on per-element accuracy   [PRIMARY]
  B. Serial position effect                          [SECONDARY]
  C. Response time and accuracy                      [SECONDARY]
  D. Position of the first error                     [EXPLORATORY]
  E. Maximum length completed                        [EXPLORATORY]
  F. Sensitivity analyses

Models:
  - Conditional logistic regression stratified by participant (within-person effect;
    robust to selection of high-span participants reaching long sequences).
  - Binomial GEE (marginal population average, exchangeable within participant).
  - Logistic GLMM with random intercept (variational Bayes, sensitivity).
  - Linear mixed model on log(time) for response times (marked skewness).
Outputs: datos_derivados/*.csv, datos_derivados/models.txt, main_results_table.csv
"""
import json
import os
import numpy as np
import pandas as pd
import scipy.stats as st
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.discrete.conditional_models import ConditionalLogit

RNG = np.random.default_rng(20260)
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT  = os.path.join(BASE, 'analisis', 'datos_derivados')
REG  = []   # rows for main_results_table.csv
LOG  = []   # text for models.txt

def log(s=''):
    print(s); LOG.append(str(s))

tr   = pd.read_csv(os.path.join(OUT, 'trials.csv'))
att  = pd.read_csv(os.path.join(OUT, 'attempts.csv'))
par  = pd.read_csv(os.path.join(OUT, 'participants.csv'))

log('='*100); log('A. LOAD EFFECT (PER-ELEMENT ACCURACY) — PRIMARY'); log('='*100)

# --- descriptive summary by length ---
summ_len = []
for L, g in tr.groupby('length'):
    per_p = g.groupby('participant')['correct'].mean()
    bs = [per_p.sample(frac=1, replace=True, random_state=int(RNG.integers(1e9))).mean()
          for _ in range(2000)]
    gi = att[(att.length == L) & (att.participant.isin(g.participant.unique()))]
    ncomp = gi['completed_no_error'].sum(); natt = len(gi)
    per_p_att = gi.groupby('participant')['completed_no_error'].agg(['mean','size'])
    summ_len.append(dict(length=L, participants=g.participant.nunique(), responses=len(g),
        attempts=natt, attempts_completed=ncomp,
        acc_mean_part=per_p.mean(),
        acc_ci_low=np.percentile(bs,2.5), acc_ci_high=np.percentile(bs,97.5),
        acc_pooled=g.correct.mean(),
        completed_mean_part=per_p_att['mean'].mean()))
res_len = pd.DataFrame(summ_len)
res_len.to_csv(os.path.join(OUT,'summary_by_length.csv'), index=False)
log('\nSummary by length (per-element accuracy: mean across participants with bootstrap 95% CI):')
log(res_len[['length','participants','responses','acc_mean_part','acc_ci_low','acc_ci_high',
             'attempts','completed_mean_part']].round(3).to_string(index=False))

# --- primary model: conditional logit by participant (within-person effect) ---
cl = ConditionalLogit(tr.correct, tr[['length']], groups=tr.participant).fit(method='bfgs')
orL = np.exp(cl.params.iloc[0]); ciL = np.exp(cl.conf_int().iloc[0])
log('\n[1] Conditional logit (stratified by participant): correct ~ length')
log(f'    Within-person OR per +1 length = {orL:.3f} (95% CI {ciL.iloc[0]:.3f}-{ciL.iloc[1]:.3f}), p = {cl.pvalues.iloc[0]:.3g}')
log(f'    Participants contributing to the within-person contrast: {tr.groupby("participant").length.nunique().gt(1).sum()}')
log(cl.summary().as_text()); REG.append(dict(
    question='A. Load (primary)', analysis='Conditional logit (within-person)',
    term='length (+1)', OR=np.exp(cl.params.iloc[0]),
    CI_low=np.exp(cl.conf_int().iloc[0,0]), CI_high=np.exp(cl.conf_int().iloc[0,1]),
    p=cl.pvalues.iloc[0], n=tr.participant.nunique(),
    note='Within-person effect'))
res_len['OR_within'] = np.nan  # (kept descriptive; models reported in models.txt)

# --- marginal GEE ---
ge = smf.gee('correct ~ length', 'participant', tr, family=sm.families.Binomial(),
             cov_struct=sm.cov_struct.Exchangeable()).fit()
orG = np.exp(ge.params['length']); ciG = np.exp(ge.conf_int().loc['length'])
log('\n[2] Binomial GEE (marginal mean, exchangeable within participant):')
log(f'    Population-average OR per +1 length = {orG:.3f} (95% CI {ciG.iloc[0]:.3f}-{ciG.iloc[1]:.3f}), p = {ge.pvalues["length"]:.3g}')
log(ge.summary().as_text()); REG.append(dict(
    question='A. Load (primary)', analysis='Binomial GEE (marginal mean)',
    term='length (+1)', OR=orG, CI_low=ciG.iloc[0], CI_high=ciG.iloc[1],
    p=ge.pvalues['length'], n=tr.participant.nunique(),
    note='Population mean (mixed with selection)'))

# --- GLMM (sensitivity; variational Bayes) ---
try:
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
    import statsmodels.api as _sm
    import scipy.sparse as _sp
    cats = tr['participant'].astype('category')
    D = _sp.csr_matrix(pd.get_dummies(cats, dtype=float).values)
    bm = BinomialBayesMixedGLM(tr['correct'].values, _sm.add_constant(tr[['length']]).values,
                               D, ident=np.zeros(D.shape[1], dtype=int),
                               fep_names=['const','length'], vcp_names=['participant'],
                               vc_names=list(cats.cat.categories)).fit_vb()
    orB = np.exp(bm.fe_mean[1]); sdB = float(np.exp(bm.vcp_mean[0]))
    log('\n[3] Logistic GLMM with random intercept (sensitivity, variational Bayes):')
    log(f'    Subject-specific OR = {orB:.3f} (post. SD fe = {bm.fe_sd[1]:.3f}); '
        f'random-intercept SD = {sdB:.2f}')
    log(bm.summary().as_text())
except Exception as e:
    log(f'[3] GLMM unavailable: {e}')

log('\nComparing ConditionalLogit (within-person) vs GEE (population): the two estimands '
    'quantify how much the marginal decline is diluted by the selection of participants '
    'who reach the longest sequences.')

# --- secondary load outcome: proportion of attempts completed (within-person) ---
clc = ConditionalLogit(att.completed_no_error.astype(float), att[['length']],
                       groups=att.participant).fit(method='bfgs')
orc = np.exp(clc.params.iloc[0]); cic = np.exp(clc.conf_int().iloc[0])
log('\n[2b] Conditional logit on attempts: completed_no_error ~ length')
log(f'    Within-person OR per +1 length = {orc:.3f} (95% CI {cic.iloc[0]:.3f}-{cic.iloc[1]:.3f}), p = {clc.pvalues.iloc[0]:.3g}')
log(f'    N attempts = {len(att)}, participants = {att.participant.nunique()}')
log(clc.summary().as_text())
REG.append(dict(question='A. Load (secondary: completed sequences)', analysis='Conditional logit (attempts)',
    term='length (+1)', OR=orc, CI_low=cic.iloc[0], CI_high=cic.iloc[1],
    p=clc.pvalues.iloc[0], n=att.participant.nunique(),
    note='Probability of completing the sequence without error; within-person effect'))

# ===================== B. SERIAL POSITION =====================
log('\n' + '='*100); log('B. SERIAL POSITION — SECONDARY'); log('='*100)

res_pos_rows = []
for L, gl in tr.groupby('length'):
    for p, gp in gl.groupby('position'):
        pp = gp.groupby('participant')['correct'].mean()
        bs = [pp.sample(frac=1, replace=True, random_state=int(RNG.integers(1e9))).mean() for _ in range(2000)]
        res_pos_rows.append(dict(length=L, position=p, participants=gp.participant.nunique(),
            responses=len(gp), acc_mean_part=pp.mean(),
            acc_ci_low=np.percentile(bs,2.5), acc_ci_high=np.percentile(bs,97.5)))
res_pos = pd.DataFrame(res_pos_rows)
res_pos.to_csv(os.path.join(OUT,'summary_by_position.csv'), index=False)
log('\nAccuracy by (length, position) [mean across participants]:')
log(res_pos.pivot_table(index='length', columns='position', values='acc_mean_part').round(2).to_string())
log('\nNumber of participants by (length, position):')
log(res_pos.pivot_table(index='length', columns='position', values='participants').astype('Int64').fillna(0).astype(int).to_string())

cl2 = ConditionalLogit(tr.correct, tr[['length','position']], groups=tr.participant).fit(method='bfgs')
log('\n[4] Conditional logit: correct ~ length + position')
log(cl2.summary().as_text())
ci2 = np.exp(cl2.conf_int())
for v in ['length','position']:
    REG.append(dict(question='B. Serial position', analysis='Conditional logit (within-person)',
        term=f'{v} (+1)', OR=np.exp(cl2.params[v]), CI_low=ci2.loc[v,0], CI_high=ci2.loc[v,1],
        p=cl2.pvalues[v], n=tr.participant.nunique(),
        note='Both terms fitted simultaneously; position adjusted for length'))

# ===================== C. TIME AND ACCURACY =====================
log('\n' + '='*100); log('C. RESPONSE TIME AND ACCURACY — SECONDARY'); log('='*100)
sk_raw = st.skew(tr.time_ms); sk_log = st.skew(np.log(tr.time_ms))
log(f'\nSkewness of time: raw = {sk_raw:.2f}, log = {sk_log:.2f} → log(time) is modelled.')
tr['log_t'] = np.log(tr.time_ms)

med = tr.groupby('correct')['time_ms'].median()
rtp = tr[tr.is_pos1==0]
med2 = rtp.groupby('correct')['time_ms'].median()
log(f'Median time, all responses: correct {med[1]:.0f} ms vs error {med[0]:.0f} ms')
log(f'Median time, positions >=2: correct {med2[1]:.0f} ms vs error {med2[0]:.0f} ms')

mlm = smf.mixedlm('log_t ~ correct + length + position + is_pos1', tr, groups=tr.participant).fit(reml=False)
log('\n[5] Linear mixed model: log(time) ~ correct + length + position + is_pos1 (random intercept by participant)')
log(mlm.summary().as_text())
ci5 = mlm.conf_int()
REG.append(dict(question='C. Time–accuracy (secondary)', analysis='LMM on log(time)',
    term='correct (1 vs 0)', OR=np.exp(mlm.params['correct']),
    CI_low=np.exp(ci5.loc['correct',0]), CI_high=np.exp(ci5.loc['correct',1]),
    p=mlm.pvalues['correct'], n=tr.participant.nunique(),
    note='Ratio of medians (exp beta); adjusted for length, position and pos1'))

# paired within-participant comparison (positions >=2)
pairs = []
for pid, g in rtp.groupby('participant'):
    mc = g.loc[g.correct==1,'time_ms']; me = g.loc[g.correct==0,'time_ms']
    if len(mc)>=2 and len(me)>=2:
        pairs.append((pid, me.median(), mc.median()))
pw = pd.DataFrame(pairs, columns=['participant','median_error','median_correct'])
w = st.wilcoxon(pw.median_error, pw.median_correct)
z = st.norm.isf(w.pvalue/2) if w.pvalue>0 else np.inf
rz = abs(z)/np.sqrt(len(pw))
log(f'\n[6] Paired comparison (positions >=2, n={len(pw)} participants with >=2 times per category): '
    f'median error {pw.median_error.median():.0f} ms vs correct {pw.median_correct.median():.0f} ms; '
    f'Wilcoxon p = {w.pvalue:.3g}, r ~ {rz:.2f}')
pw.to_csv(os.path.join(OUT,'rt_paired.csv'), index=False)

# ===================== D. FIRST ERROR =====================
log('\n' + '='*100); log('D. POSITION OF THE FIRST ERROR — EXPLORATORY'); log('='*100)
fails = att[~att.completed_no_error].copy()
feat = fails.groupby(['length','first_error_pos']).size().rename('n').reset_index()
n_fail_L = fails.groupby('length').size().rename('n_fails')
n_comp_L = att[att.completed_no_error].groupby('length').size().rename('n_complete')
tab_fe = pd.concat([n_fail_L, n_comp_L], axis=1).fillna(0).astype(int).sort_index()
tab_fe['% complete'] = (100*tab_fe.n_complete/(tab_fe.n_complete+tab_fe.n_fails)).round(1)
log('\nRounds (attempts) by length: with error and completed without error:')
log(tab_fe.to_string())
log('\nPosition of the first error (mean, median) by length:')
log(fails.groupby('length')['first_error_pos'].agg(['count','mean','median']).round(2).to_string())

# risk (hazard) of a first error at position p, conditional on reaching it: includes flawless attempts
haz_rows = []
for L in sorted(att.length.unique()):
    sub = att[att.length==L]
    for p in range(1, L+1):
        n_reach = int((sub['n_positions'] >= p).sum())   # 'n_positions' = positions reached (contiguous from 1)
        n_err = int((sub['first_error_pos'] == p).sum())
        haz_rows.append(dict(length=L, position=p, n_reaching=n_reach, n_error=n_err,
                             hazard=n_err/n_reach if n_reach else np.nan))
haz = pd.DataFrame(haz_rows)
haz.to_csv(os.path.join(OUT,'first_error_hazard.csv'), index=False)
log('\nHazard by (length, position) — attempts reaching included flawless ones:')
log(haz[haz.length.isin([1,3,5,7,9,11,13])].pivot_table(index='length', columns='position', values='hazard').round(2).to_string())

# ===================== E. MAXIMUM LENGTH COMPLETED =====================
log('\n' + '='*100); log('E. MAXIMUM LENGTH COMPLETED — EXPLORATORY'); log('='*100)
sp = att[att.completed_no_error].groupby('participant')['length'].max().rename('max_compl_recheck')
spd = par.set_index('participant').join(sp).fillna({'max_compl_recheck': 0})
log('\nCheck: max_length_completed (preparation) vs recomputed match: '
    + str(bool((spd.max_length_completed == spd.max_compl_recheck).all())))
spd = spd.drop(columns=['max_compl_recheck'])
log('\nDistribution of the maximum length completed without errors (per participant):')
log(spd.max_length_completed.value_counts().sort_index().to_string())
log(f'Mean={spd.max_length_completed.mean():.2f}, median={spd.max_length_completed.median():.1f}, '
    f'IQR={spd.max_length_completed.quantile(.75)-spd.max_length_completed.quantile(.25):.1f}')
spd.reset_index().to_csv(os.path.join(OUT,'max_length_completed.csv'), index=False)

# ===================== F. SENSITIVITY =====================
log('\n' + '='*100); log('F. SENSITIVITY'); log('='*100)
# S1 needs the raw logs; it is skipped when they are not available.
if os.path.exists(os.path.join(OUT, 'trials_raw.csv')):
    PRIV = json.load(open(os.path.join(BASE, 'private_files.json')))
    # s1: including the Game=0 row
    raw = pd.read_csv(os.path.join(OUT, 'trials_raw.csv'))
    files = sorted(raw[['folder','file']].drop_duplicates().itertuples(index=False))
    pm = {f"{c}|{a}": f"P{i:02d}" for i,(c,a) in enumerate(files,1)}
    g0r = raw[raw.Game==0].copy()
    g0r = g0r.rename(columns={'Game':'game','Round':'length','Position in round':'position',
        'Direction':'expected_direction','Registered direction':'registered_direction','Result':'correct','Time':'time_ms'})
    g0r['participant'] = pm[PRIV["invalid_row_key"]]
    conL = pd.concat([tr[['correct','length','participant']],
                      g0r[['correct','length','participant']]], axis=0, ignore_index=True)
    cl_s = ConditionalLogit(conL.correct, conL[['length']], groups=conL.participant).fit(method='bfgs')
    ci_s = np.exp(cl_s.conf_int().iloc[0])
    log(f'S1 Including the Game=0 row: OR length = {np.exp(cl_s.params.iloc[0]):.3f} (95% CI {ci_s.iloc[0]:.3f}-{ci_s.iloc[1]:.3f})')

# s2: excluding times >= 10 s
trc = tr[tr.time_ms < 10000]
mlm2 = smf.mixedlm('log_t ~ correct + length + position + is_pos1', trc, groups=trc.participant).fit(reml=False)
log(f'S2 Without times >=10 s (n={len(trc)}): beta correct = {mlm2.params["correct"]:.3f} '
    f'(exp {np.exp(mlm2.params["correct"]):.3f}), p = {mlm2.pvalues["correct"]:.3g}')

# s3: by wave
for wv in ['October','November']:
    trw = tr[tr.wave==wv]
    cl_w = ConditionalLogit(trw.correct, trw[['length']], groups=trw.participant).fit(method='bfgs')
    log(f'S3 wave={wv}: OR = {np.exp(cl_w.params.iloc[0]):.3f} (p = {cl_w.pvalues.iloc[0]:.3g})')

# s4: positions >=2 vs position 1 for time
m2 = smf.mixedlm('log_t ~ correct + length + position', rtp, groups=rtp.participant).fit(reml=False)
log(f'S4 Only positions >=2: beta correct = {m2.params["correct"]:.3f} (exp {np.exp(m2.params["correct"]):.3f}), p = {m2.pvalues["correct"]:.3g}')
tr1 = tr[tr.is_pos1==1]
m1 = smf.ols('log_t ~ correct', tr1).fit(cov_type='cluster', cov_kwds={'groups': tr1.participant})
log(f'S4 Only position 1 (clustered OLS): beta correct = {m1.params["correct"]:.3f} (exp {np.exp(m1.params["correct"]):.3f}), p = {m1.pvalues["correct"]:.3g}')

# ===================== final table =====================
treg = pd.DataFrame(REG)
treg.to_csv(os.path.join(OUT,'main_results_table.csv'), index=False)
with open(os.path.join(OUT,'models.txt'),'w') as f:
    f.write('\n'.join(LOG))
print('\n>>> Saved: summary_by_length.csv, summary_by_position.csv, rt_paired.csv, first_error_hazard.csv,')
print('    max_length_completed.csv, main_results_table.csv, models.txt')
