"""Remove 10 rows of participant P34 (attempt 2, lengths 1-4) that are exact copies of attempt 1,
response times included, and rebuild the derived tables."""
import os
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(BASE, 'analisis', 'datos_derivados')
tr = pd.read_csv(os.path.join(OUT, 'trials.csv'))

key = ['participant', 'block', 'game', 'length', 'position', 'expected_direction',
       'registered_direction', 'time_ms']
dup = tr.duplicated(key) & (tr.participant == 'P34') & (tr.attempt == 2) & tr.length.between(1, 4)
tr = tr[~dup].copy()
print('rows removed:', int(dup.sum()), '| responses kept:', len(tr))

keys = ['participant', 'block', 'game', 'length', 'attempt']
att = tr.groupby(keys).agg(n_positions=('correct', 'size'), all_correct=('correct', 'all'),
                           time_total_ms=('time_ms', 'sum')).reset_index()
first = tr[tr.correct == 0].groupby(keys).position.min().rename('first_error_pos').reset_index()
att = att.merge(first, on=keys, how='left')
att['completed_no_error'] = att.all_correct.astype(bool) & (att.n_positions == att.length)
tr = tr.drop(columns='attempt_completed').merge(att[keys + ['completed_no_error']], on=keys, how='left')
tr = tr.rename(columns={'completed_no_error': 'attempt_completed'})

ses = tr.groupby(['participant', 'block']).agg(
    responses=('correct', 'size'), max_length=('length', 'max'), n_games=('game', 'nunique'),
    accuracy=('correct', 'mean'), total_time_s=('time_ms', lambda s: s.sum() / 1000)).reset_index()
done = tr[tr.attempt_completed].groupby(['participant', 'block']).length.max().rename('max_length_completed')
ses = ses.merge(done.reset_index(), on=['participant', 'block'], how='left').fillna({'max_length_completed': 0})
par = ses.groupby('participant').agg(
    sessions=('block', 'nunique'), responses=('responses', 'sum'), max_length=('max_length', 'max'),
    max_length_completed=('max_length_completed', 'max'), accuracy=('accuracy', 'mean'),
    time_s=('total_time_s', 'sum')).reset_index()
par = par.merge(tr[['participant', 'age', 'sex']].drop_duplicates(), on='participant', how='left')

for name, df in [('trials', tr), ('attempts', att), ('sessions', ses), ('participants', par)]:
    df.to_csv(os.path.join(OUT, name + '.csv'), index=False)
