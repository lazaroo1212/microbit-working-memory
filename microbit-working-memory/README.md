# Working memory with the BBC micro:bit: analysis code

Analysis of an arrow-sequence recall game run on the micro:bit (40 adults, 1,919 responses).
Study protocol: MICRO:BIT, version 1.1, 14 May 2026 (PI: M. J. Castellano Palomino, DEIO, UPC).

Game (MakeCode, CC BY 4.0): [finished project](https://makecode.microbit.org/S89116-08631-18772-30574),
[student scaffold](https://makecode.microbit.org/S28480-26100-04089-93871).

## Data
Participant-level data are **not** included. As set out in the study protocol, anonymised data may be
made available on request to the principal investigator (marta.castellano@upc.edu), subject to a
data-sharing agreement. `results/` holds aggregate tables, model output and figures.

## Run
1. `pip install -r requirements.txt`
2. Put the raw logs in `data/` and `data_david/`, and copy `private_files.example.json` to `private_files.json`.
3. From `analisis/code/`: `01_parse.py`, `02_audit.py`, `03_prepare.py`, `03b_dedup.py`,
   `04_analysis.py`, `05_figures.py`, `06_publish.py`, in that order.
