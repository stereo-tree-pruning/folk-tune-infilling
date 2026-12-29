# All experiments

All results in `results/`, `tables/` and `figures/` come from these steps. Running a step again overwrites the stored results.

## Setup
Python 3.12; numpy, pandas, numba 0.60, torch 2.5 (CUDA), matplotlib. Tested on one laptop with a 6 GB GPU and 32 GB of memory.

## Data (not included)
MTC-FS-INST 2.0 of the Meertens Tune Collections (CC BY-NC-SA 3.0, https://www.liederenbank.nl/mtc). Run `python src/unpack.py ARCHIVE data/mtc_full`. All results are written to `results/`.

## Checks that need no data (about a minute)
    python src/theory.py
    python src/align.py

## Checks with synthetic families (GPU, no data)
    python src/sim_families.py whole sim_whole        # also: past
    python src/sim_oracle.py sim_whole ora_whole      # true probabilities instead of a network
    T5_OUT=ora_whole python src/choice.py cons; T5_OUT=ora_whole python src/choice.py oracle; T5_OUT=ora_whole python src/ret.py oracle
    T5_OUT=ora_whole python src/choice.py fit 200; T5_OUT=ora_whole python src/ret.py fit 200

## Order
1. `python src/exp.py prep "data/mtc_full/MTC-FS-INST-2.0/krn/*.krn" data/mtc_full/MTC-FS-INST-2.0/metadata/MTC-FS-INST-2.0.csv`
2. `python src/folds.py 12 .2 write`, `python src/folds.py 8 .15 links` (folds and links between related melodies), `python src/choice.py cons`, `T5_TAG=_time T5_ALIGN=time python src/choice.py cons`
3. `bash src/run_train.sh` (ten networks, about an hour on the laptop above)
4. `bash src/run_rest.sh` (tables of probabilities, fits, simulated families, machine tunes), then `bash src/run_more.sh` (other networks and sample rules) and `bash src/run_round2.sh` (singers with a known look-ahead, mixed singers, Markov model)
5. `bash src/run_xtrad.sh` (the English and Japanese songs of Savage et al. 2022 and the Dutch tunes in the same reduction; clone https://github.com/pesavage/melodic-evolution to `code_refs/pesavage__melodic-evolution`; needs openpyxl), then `python src/table_xtrad.py`
6. `bash src/run_runs.sh real`, then the same with `whole`, `past` and `freq` (runs of two and three neighbouring changes, isolated changes without and with an inserted note nearby), then `python src/table_runs.py`; `bash src/run_blocks.sh` (clusters of changes of any shape), then `python src/table_blocks.py`
7. `T5_REST=1 T5_TAG=_rest python src/choice.py cons`, `T5_TAG=_rest python src/choice.py tables FOLD` for folds 0 to 9, `T5_TAG=_rest T5_SETS=isolated,all,iso_whole,iso_oral,iso_written python src/choice.py fit 400` (the tunes that the main sample leaves out)
8. `python src/leak.py`, `python src/gen_fit.py`, `python src/analyse.py`, `python src/fig1.py`, `python src/fig_flow.py` (`figures/fig3_flow`; its icons are not included)
9. `bash src/run_infill.sh` (networks from right to left and networks that fill gaps, ten each; about an hour), then `python src/infill.py fit results 400`, `T5_OUT=results/semi_X python src/infill.py fit results/semi_X 200 isolated` for X in whole, past, half, and `python src/table_infill.py` (`sides`, `heldout`)
10. `python src/test_infill.py` (the stored probabilities of these networks, note by note in 64 bits), `python src/check_prec.py tables`, `python src/infill.py fit results/fp32 100`, `python src/check_prec.py compare` (all probabilities of the main sample again with 32 instead of 16 bits)
11. checks of the score reader: `python src/check_count.py KRN_DIR`, `python src/check_midi.py ARCHIVE KRN_DIR 1500`

Environment variables: `T5_OUT` is the folder for results, `T5_TAG` a suffix for a variant.

`style_tables.py` adds the row colours and marks the best values of the finished tables; it changes no number.
