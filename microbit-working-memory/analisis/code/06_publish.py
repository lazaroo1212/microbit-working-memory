# -*- coding: utf-8 -*-
"""
Publish the derived dataset without identifiers:
- trials_public.csv: one row per response. Participant = anonymous code P01..P40
  (assigned by alphabetical order of the file; the mapping is not published and can be
  regenerated with 01_parse.py + 03_prepare.py). Age and sex are kept (study
  demographics, not identifiers); file names, folder and block references are removed.
"""
import os
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT  = os.path.join(BASE, 'analisis', 'datos_derivados')
tr = pd.read_csv(os.path.join(OUT, 'trials.csv'))

cols_public = ['participant','age','sex','wave','game','length','position',
               'expected_direction','registered_direction','correct','time_ms','attempt',
               'is_pos1','attempt_completed']
pub = tr[cols_public].sort_values(['participant','game','length','attempt','position'])
pub.to_csv(os.path.join(OUT,'trials_public.csv'), index=False)
print('trials_public.csv:', len(pub), 'responses,', pub.participant.nunique(), 'participants')

par = pd.read_csv(os.path.join(OUT,'participants.csv'))
print('\nAge × sex of the sample:')
print(pd.crosstab(par.age, par.sex).to_string())
print('\nAges:', par.age.value_counts().sort_index().to_dict())
