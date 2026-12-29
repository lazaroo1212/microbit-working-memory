# -*- coding: utf-8 -*-
"""Structural audit of the MICRO:BIT dataset (data-quality phase)."""
import os
import pandas as pd, numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(BASE, 'analisis', 'datos_derivados')
tr = pd.read_csv(os.path.join(OUT, 'trials_raw.csv'))

# --- attempt segmentation: a non-consecutive (+1) row starts a new attempt ---
key = ['folder','file','block','Game','Round']
key = [k for k in key if k in tr.columns]
tr = tr.sort_values(key, kind='stable')
diff = tr.groupby(key)['Position in round'].diff()
tr['attempt'] = ((diff != 1)).groupby([tr[c] for c in key]).cumsum().astype(int)

# 1) attempt-level structure
g = tr.groupby(key + ['attempt'])
att = g.agg(pmin=('Position in round','min'), pmax=('Position in round','max'),
            n=('Position in round','size'), last_res=('Result','last'), rnd=('Round','first'))
att['contiguous'] = (att.pmin == 1) & (att.n == att.pmax)
print('== Attempts ==  total:', len(att))
print('  runs not contiguous from 1:', int((~att.contiguous).sum()))
print(att[~att.contiguous].to_string())
comp = att[att.pmax == att.rnd]
print('  attempts reaching last position of the round with last Result!=1:',
      int((comp.last_res != 1).sum()))
incom = att[att.pmax < att.rnd]
print('  incomplete attempts (pmax<round) with last Result!=0:',
      int((incom.last_res != 0).sum()))
print('  max position > round:', int((att.pmax > att.rnd).sum()))

# 2) three-lives rule: at most 3 attempts per round
ar = tr.groupby(['folder','file','block','Game','Round'])['attempt'].nunique()
print('\n== Rounds with more than 3 attempts:', ar[ar>3].to_dict() if (ar>3).any() else 'none')
rg = tr.groupby(['folder','file','block','Game'])['Round'].apply(lambda s: sorted(set(s)))
print('== Non-contiguous rounds 1..max within a game:',
      {k:v for k,v in rg.items() if v != list(range(1, max(v)+1))} or 'none')

# 3) last row of every game: must be a failure (game over)
last = tr.groupby(['folder','file','block','Game']).tail(1)
print('\n== Last row of each game:')
print(last[['folder','file','block','Game','Round','Position in round','Result','Time']].to_string(index=False))
