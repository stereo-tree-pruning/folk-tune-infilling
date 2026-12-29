<div align="center">

# Folk Tune Infilling

**Infilling or Continuation? Changed Notes in Folk Tune Families Fit the Notes That Follow**

When singers change a note of a folk tune, does the new note continue the past, or does it also fit what comes next?

<img alt="python: 3.12" src="https://img.shields.io/badge/python-3.12-257de0">
<img alt="tunes: 3,300" src="https://img.shields.io/badge/tunes-3,300-00b894">
<img alt="tune families: 575" src="https://img.shields.io/badge/tune%20families-575-f47230">
<a href="LICENSE"><img alt="code: MIT" src="https://img.shields.io/badge/code-MIT-555555"></a>

<a href="#idea">Idea</a> · <a href="#results">Results</a> · <a href="#quick-start">Quick start</a> · <a href="#reproduce">Reproduce</a> · <a href="#scripts-and-results">Scripts and results</a> · <a href="#data-and-licences">Data and licences</a>

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/headline-dark.png">
  <img alt="Weights of the two explanations for clusters of changed notes: real tune families resemble simulated singers who use the whole tune" src="docs/headline-light.png">
</picture>

## Idea

Folk tunes change as they are passed on. When a singer forgets a note and fills the gap, two mechanisms are possible. The new note may follow from the notes **before** it, as when a language model writes from left to right. Or it may also fit the notes **after** it, as in infilling.

The difference matters for a tradition. Refilling from the whole tune leaves the distribution of the tunes unchanged. Refilling from the past alone loses information with every change, on average at least the *predictive information rate* of the note.

<p align="center"><img src="docs/example.png" alt="A part of a Dutch tune with one changed note, and the two distributions of the model at this position" width="100%"></p>

(a) A part of a tune in two variants with one changed note. (b) The two distributions that the model gives at this position, from the notes before (green) and from the whole tune (violet). (c) The surprise of each note under both.

### How it works

One causal network gives both conditional distributions exactly. A conditional logit then measures how strongly the new notes follow either of them: weight $w$ for the whole tune and $b$ for the past. Simulated singers whose mechanism is known show what the method finds in each case.

<p align="center"><img src="docs/method.png" alt="From a tune family to the two distributions and the two weights" width="100%"></p>

<p align="right"><sub>Icons in the figure by <a href="https://icons8.com">Icons8</a></sub></p>

## Results

Weights of the two explanations, with 95% intervals from a bootstrap over tune families:

| | Whole tune, $w$ | Past only, $b$ |
|:--|:--|:--|
| **Dutch tune families, isolated changes** | **.37** [.33, .42] | .18 [.13, .23] |
| **Dutch tune families, clusters of changes** | **.40** [.38, .43] | .27 [.25, .30] |
| Simulated singers, whole tune (clusters) | .47 [.45, .49] | .18 [.16, .20] |
| Simulated singers, past only (clusters) | .08 [.07, .10] | .60 [.58, .61] |

* The clusters cover 61% of all 7,203 changed notes; with less certain originals 95%, with weights .41 and .27.
* The new notes fit at least the **next two** notes. How much further singers look remains open.
* **Networks that read the later notes directly**, from right to left or by filling gaps, give the same result for isolated changes. On families that did not enter the fit, the whole tune names the new note in 44% to 46% of the cases, the past in 39%.
* The whole tune also leads in **English** and **Japanese** songs, given as scale degrees: $w$ = .57 and .92, against .12 and .14 for simulated singers who use only the past.

<details>
<summary><b>Result figure</b></summary>
<br>

![Fit against the number of later notes, weights by group, and which notes are replaced](docs/results.png)

(a) Fit against the number of later notes that are used. (b) The two weights for several groups of changes and for simulated singers. (c) Which notes are replaced.

</details>

> [!NOTE]
> Three measurements do not support the main result. The advantage vanishes when all changes are scored one at a time (only the gap-filling networks keep about a third of it), the cost of real changes lies between the two kinds of simulated singers, and one coefficient is produced by the method itself. "Singer" stands for whoever made a variant, collectors and publishers included. The weight $w$ is not a share of singers.

## Quick start

```bash
pip install -r requirements.txt
python examples/quickstart.py
```

The example needs no data and no network. It draws tunes from a small random source with known probabilities, lets two kinds of singers replace notes, and recovers what they used:

```text
singers use             weight of the whole tune  weight of the past
the whole tune                              1.02               -0.00
only the notes before                      -0.02                1.01
```

For real tunes the probabilities come from a trained network. Its errors and everything that the model leaves out lower the weights, so they are compared with simulated singers on the same tunes.

## Reproduce

The result tables and data figures can be rebuilt from the stored results. This takes less than a minute and needs neither the tunes nor a GPU.

```bash
python reproduce.py          # rebuilds them and compares them with the shipped version
python reproduce.py --list   # shows the commands
```

Checks that need no data (about a minute):

```bash
python src/theory.py     # the proposition, by listing all tunes of small random sources
python src/align.py      # the compiled alignment against a plain one
```

The figures `fig1_idea` and `fig3_flow` show a real tune and need the collection; they are included as finished files.

The complete experiments, in order and with running times, are described in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Scripts and results

Scripts are in `src/`. Names without a folder are LaTeX tables in `tables/`; `tables_color/` holds the same tables with row colours and marked best values. `sides` and `heldout` exist only in `tables_color/`.

| Result | Runs | Evaluation | Output |
|:--|:--|:--|:--|
| One changed note, steps of the method | `choice.py` | `fig1.py`, `fig_flow.py` | `figures/fig1_idea`, `figures/fig3_flow` (need the tunes; the second also icons that are not included) |
| Real tune families | `exp.py`, `choice.py`, `ret.py`, `cost_k.py` | `analyse.py` | `figures/fig2_results`, `choice`, `ret` |
| Simulated singers | `semi.py`, `choice.py`, `ret.py` | `analyse.py` | `semi`, `semi_ret`, `look` |
| Clusters of changed notes | `blocks.py` | `table_blocks.py` | `blocks`, `blocks_all` |
| Networks from right to left and for gaps, held-out families | `infill.py` | `table_infill.py` | `sides`, `heldout` |
| Tunes made by machines | `gen.py`, `gen_fit.py` | `analyse.py` | `gen` |
| English and Japanese songs | `xtrad.py` | `table_xtrad.py` | `xtrad`, `xtrad_all` |
| Other terms, networks and samples | `choice.py`, `ngram.py` | `analyse.py` | `control`, `robust` |
| Runs of two and three changes | `runs.py` | `table_runs.py` | `runs` |
| Data, network and fits at a glance | | written by hand | `settings` |

The network is in [`src/model.py`](src/model.py), both distributions and the fit in [`src/choice.py`](src/choice.py).

## Layout

```text
folk-tune-infilling
├── src/            score reader, network, alignment, fits, simulated singers, analysis
├── examples/       quickstart.py, uses a small random source
├── results/        estimates and intervals, no tunes
├── figures/        figures as PDF and PNG
├── tables/         LaTeX tables, in tables_color/ with colours
├── docs/           list of all experiments, images of this page
└── reproduce.py    rebuilds the tables and the result figure
```

## Data and licences

* Code: **MIT** (see [LICENSE](LICENSE)).
* `results/`, `tables/`, `figures/` and the images in `docs/` are derived from **MTC-FS-INST 2.0** of the [Meertens Tune Collections](https://www.liederenbank.nl/mtc/) and are shared under its licence, [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/): name the source, no commercial use, share alike. The collection itself is not included.
* The English and Japanese songs come from the data of Savage et al. (2022), [pesavage/melodic-evolution](https://github.com/pesavage/melodic-evolution) (MIT), and are not included.
