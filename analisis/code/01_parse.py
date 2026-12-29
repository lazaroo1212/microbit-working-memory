# -*- coding: utf-8 -*-
"""
Parser for the micro:bit MICRO:BIT game CSV files.

Handles the two 8-column layouts:
  A) 'Time (seconds),Game,Round,Direction,Time,Position in round,Result,Registered direction'
  B) 'Game,Round,Direction,Time,Position in round,Result,Registered direction,Time (seconds)'
plus the 7-column layout (without 'Time (seconds)').
Each block between header rows is treated as one game session within the file.

Outputs:
  - datos_derivados/trials_raw.csv : one row per logged response (raw columns + provenance)
  - datos_derivados/blocks.csv    : per-(file, block) provenance summary
"""
import glob, os
import pandas as pd

H7 = ['Game','Round','Direction','Time','Position in round','Result','Registered direction']
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # MICROB folder
RAW  = os.path.join(BASE, 'data'), os.path.join(BASE, 'data_david')
OUT  = os.path.join(BASE, 'analisis', 'datos_derivados')
os.makedirs(OUT, exist_ok=True)

def parse_file(path):
    blocks, cur, layout = [], [], None
    for line in open(path, encoding='utf-8', errors='replace'):
        line = line.rstrip('\r\n').strip()
        if not line: continue
        if line.startswith('Game,Round') or line.startswith('Time (seconds)'):
            if cur: blocks.append((layout, cur))
            layout = 'A' if line.startswith('Time (seconds)') else ('B' if line.endswith('Time (seconds)') else '7')
            cur = []
            continue
        cur.append(line)
    if cur: blocks.append((layout, cur))
    return blocks

COLS = {'A': ['Time (seconds)'] + H7, 'B': H7 + ['Time (seconds)'], '7': H7}

rows, blocks_summary = [], []
for folder in RAW:
    for f in sorted(glob.glob(os.path.join(folder, '*.csv'))):
        rel = os.path.relpath(f, BASE)
        name = os.path.basename(f)[:-4]
        for bi, (layout, lines) in enumerate(parse_file(f), 1):
            txt = [l.split(',') for l in lines]
            ncol = len(COLS[layout])
            txt = [r + ['']*(ncol-len(r)) if len(r) < ncol else r[:ncol] for r in txt]
            d = pd.DataFrame(txt, columns=COLS[layout]).apply(pd.to_numeric, errors='coerce')
            d['folder'] = os.path.basename(folder)
            d['file'] = name
            d['block'] = bi
            d['layout'] = layout
            rows.append(d)
            att = d.groupby('Round')['Position in round'].apply(lambda s: int((s.diff() < 0).sum()) + 1)
            blocks_summary.append(dict(
                folder=os.path.basename(folder), file=name, block=bi, layout=layout,
                n_responses=len(d),
                games=';'.join(f"{g:.0f}" for g in sorted(d.Game.dropna().unique())),
                n_rounds=int(d.Round.nunique()), max_round=int(d.Round.max()),
                attempts_per_round=';'.join(f"{int(r)}:{a}" for r, a in att.items()),
                tsec_nonmissing=int(d['Time (seconds)'].notna().sum()) if 'Time (seconds)' in d else -1))

trials = pd.concat(rows, ignore_index=True)
blk = pd.DataFrame(blocks_summary)
trials.to_csv(os.path.join(OUT, 'trials_raw.csv'), index=False)
blk.to_csv(os.path.join(OUT, 'blocks.csv'), index=False)

print(blk[['folder','file','block','layout','n_responses','games','max_round','attempts_per_round','tsec_nonmissing']].to_string(index=False))
print('\nTotal responses:', len(trials))

# ------- value audit -------
print('\n=== Direction (target):', sorted(trials.Direction.dropna().unique()))
print('=== Registered (response):', sorted(trials['Registered direction'].dropna().unique()))
print('=== Result:', sorted(trials.Result.dropna().unique()), '| missing per column:')
print(trials.isna().sum().to_string())
print('\n=== Games with Game=0:', trials[trials.Game==0].groupby(['file','block']).size().to_dict())
print('=== Times (ms): min', trials.Time.min(), 'max', trials.Time.max(),
      '| <=0:', int((trials.Time<=0).sum()),
      '| >=10000:', int((trials.Time>=10000).sum()),
      '| in {295..310}:', int(trials.Time.between(295,310).sum()))
print('=== Non-contiguous runs from 1 within (file,block,game,round,attempt):')
t = trials.copy()
t['attempt'] = t.groupby(['file','block','Game','Round'])['Position in round'].transform(lambda s: (s.diff()<0).cumsum().fillna(0)+1)
bad = t.groupby(['file','block','Game','Round','attempt'])['Position in round'].apply(lambda s: list(s)!=list(range(1,len(s)+1)))
print(bad[bad].to_string() if bad.any() else '   none')
