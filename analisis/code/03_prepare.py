# -*- coding: utf-8 -*-
"""
Build the analysis dataset (MICRO:BIT).

Input : datos_derivados/trials_raw.csv (produced by 01_parse.py)
Outputs: datos_derivados/trials.csv      (one row per response, derived variables)
         datos_derivados/sessions.csv    (one row per session after de-duplication)
         datos_derivados/exclusions.csv  (log of exclusions and reasons)

Documented decisions:
- One duplicated session and one structurally invalid row are excluded. The raw file names they
  refer to are read from private_files.json (not published, because file names encode age and sex).
- The 'Time (seconds)' column is empty in every file (dead column).
- All valid blocks: start at round 1, positions 1..k contiguous within each attempt,
  at most 3 attempts per round (three lives), and end with a game over (last response incorrect).
"""
import json
import os
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT  = os.path.join(BASE, 'analisis', 'datos_derivados')

tr = pd.read_csv(os.path.join(OUT, 'trials_raw.csv'))
PRIV = json.load(open(os.path.join(BASE, 'private_files.json')))

# ---------- deterministic anonymization (no file->PID map in public deliverables) ----------
files = sorted(tr[['folder','file']].drop_duplicates().itertuples(index=False))
pid_map = {}
for i, r in enumerate(files, 1):
    pid_map[(r.folder, r.file)] = f"P{i:02d}"
tr['participant'] = [pid_map[(c, a)] for c, a in zip(tr['folder'], tr['file'])]

# age and sex from the file name (<age>_<M|F>[_<suffix>])
import re
meta = {}
for (c, a), pid in pid_map.items():
    m = re.match(r'^(\d+)_(\w)(L?)', a)
    meta[pid] = dict(age=int(m.group(1)), sex={'M':'M','F':'F'}.get(m.group(2), m.group(2)),
                     suffix_L=m.group(3) != '')
meta = pd.DataFrame(meta).T.reset_index().rename(columns={'index': 'participant'})
tr = tr.merge(meta, on='participant', how='left')

# ---------- exclusions ----------
exc = []
# 1) duplicated session: drop the redundant copy
dup = (tr.file == PRIV['duplicate_file']) & (tr.folder == PRIV['duplicate_folder']) & (tr.block == 1)
exc.append(dict(participant=tr.loc[dup,'participant'].iloc[0],
                scope='session', detail='duplicated session, block 1',
                reason='Exact duplicate of the session/logs in another file (32 identical rows)'))
tr = tr[~dup].copy()
# 2) Game=0 row (pending classification)
g0 = (tr.Game == 0)
exc.append(dict(participant=tr.loc[g0,'participant'].iloc[0],
                scope='row', detail=f'Game=0, round 3, position 1, {int(tr.loc[g0,"Time"].iloc[0])} ms, failure (first row of the file)',
                reason='Structurally inconsistent: no game can start at round 3; flagged as pending classification. Included in sensitivity analysis.'))
tr['pending_classification'] = g0.astype(int)
tr_main = tr[~g0].copy()

# ---------- attempt segmentation and derived variables ----------
keys = ['participant','block','Game','Round']
tr_main = tr_main.sort_values(keys, kind='stable')
diff = tr_main.groupby(keys)['Position in round'].diff()
tr_main['attempt'] = (diff != 1).groupby([tr_main[k] for k in keys]).cumsum().astype(int)

tr_main = tr_main.rename(columns={
    'Game':'game','Round':'length','Position in round':'position',
    'Direction':'expected_direction','Registered direction':'registered_direction',
    'Result':'correct','Time':'time_ms'})
tr_main['is_pos1'] = (tr_main.position == 1).astype(int)
tr_main['wave'] = tr_main['folder'].map({'data': 'October', 'data_david': 'November'})

# attempt completed without errors: all rows of the attempt correct (positions are
# guaranteed contiguous 1..k and the attempt stops at the first error)
g = tr_main.groupby(['participant','block','game','length','attempt'])
res_att = g.agg(n=('correct','size'), all_correct=('correct','all'),
                time_total=('time_ms','sum'),
                first_error_pos=('position', lambda s: s[tr_main.loc[s.index,'correct']==0].min() if (tr_main.loc[s.index,'correct']==0).any() else np.nan))
res_att = res_att.reset_index()
res_att['completed_no_error'] = res_att.all_correct & (res_att.n == res_att.length)
res_att = res_att.rename(columns={'n':'n_positions','all_correct':'all_correct',
                                  'time_total':'time_total_ms','first_error_pos':'first_error_pos'})
res_att.to_csv(os.path.join(OUT,'attempts.csv'), index=False)

comp_map = res_att.set_index(['participant','block','game','length','attempt'])['completed_no_error']
idx = tr_main.set_index(['participant','block','game','length','attempt']).index
tr_main['attempt_completed'] = np.array([comp_map.get(k, False) for k in idx], dtype=bool)
tr_main.to_csv(os.path.join(OUT,'trials.csv'), index=False)

# ---------- session summary ----------
ses = tr_main.groupby(['participant','block']).agg(
    responses=('correct','size'), max_length=('length','max'), n_games=('game','nunique'),
    accuracy=('correct','mean'), total_time_s=('time_ms', lambda s: s.sum()/1000),
    max_length_completed=('attempt_completed', lambda s: tr_main.loc[s.index[s],'length'].max() if s.any() else 0)
).reset_index()
ses.to_csv(os.path.join(OUT,'sessions.csv'), index=False)

summ = ses.groupby('participant').agg(
    sessions=('block','nunique'), responses=('responses','sum'),
    max_length=('max_length','max'), max_length_completed=('max_length_completed','max'),
    accuracy=('accuracy','mean'), time_s=('total_time_s','sum')).reset_index()
summ = summ.merge(meta, on='participant', how='left')
summ.to_csv(os.path.join(OUT,'participants.csv'), index=False)

pd.DataFrame(exc).to_csv(os.path.join(OUT,'exclusions.csv'), index=False)

# ---------- report ----------
print('## Participants:', summ.shape[0], '| sessions:', len(ses),
      '| games:', tr_main.groupby(['participant','block']).game.nunique().sum(),
      '| responses:', len(tr_main))
print('## Ages:', sorted(summ.age.unique()), '| sex:', summ.sex.value_counts().to_dict())
print('## Waves:', summ.merge(tr_main[['participant','wave']].drop_duplicates(), on='participant').wave.value_counts().to_dict())
print('## Exclusions:')
print(pd.DataFrame(exc).to_string(index=False))
print('## Participants per length (responses available):')
nl = tr_main.groupby('length')['participant'].nunique()
nr = tr_main.groupby('length').size()
print(pd.concat([nr.rename('responses'), nl.rename('participants')], axis=1).to_string())
print('\n## Times: min', tr_main.time_ms.min(), 'max', tr_main.time_ms.max(),
      '| <300ms:', int((tr_main.time_ms<300).sum()),
      '(of which pos-1:', int(((tr_main.time_ms<300)&(tr_main.is_pos1==1)).sum()), ')',
      '| in [295,310]:', int(tr_main.time_ms.between(295,310).sum()))
