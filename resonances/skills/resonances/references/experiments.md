<!-- Generated from docs/experiments.md by docs/tools/build_skill.py (make skill). Edit the docs, not this file. -->

# Organizing a study

A study built on the package (a survey, a case study, a paper) produces material for three readers: a person
(final figures, tables, documents, a manuscript), an agent or a later researcher who continues the work (decisions,
parameters, provenance), and the analysis itself (the saved series and outputs every result depends on). The layout
below keeps them apart. The package does not enforce it; create a folder only when it is needed.

```
studies/                            # any root outside the package checkout
├── INDEX.md                        # one section per study: question, answer, parameters, state, location
├── catalog.yaml                    # the same for an agent: stages, inputs, runs, products, location, checksums
├── manifests/<study>.sha256        # checksums of every archived study
└── 2026-11-trojan-survey/          # YYYY-MM-topic; the name never changes, even when the study is archived
    ├── README.md                   # for a person, one screen: aim, answer, parameters, stages, what to open
    ├── Makefile                    # optional: one target per step of scripts/
    ├── share/<stage>-<collection>/ # what a person opens: final figures + table.csv, by_status/, changed/, documents
    ├── manuscript/                 # main.tex, refs.bib, figures/ (built only from data/), data/ (CSV per figure)
    ├── analysis/<stage>-<topic>/   # optional: diagnostics made to decide something, not for final reading
    ├── inputs/<stage>/             # every input: samples, initial elements and their epoch, case lists
    ├── scripts/                    # 01_<step>.py, 02_<step>.py, ...: what is run, in order; lib/, oneoff/
    ├── runs/<stage>-<run>/run.json # a small receipt per run (see below)
    ├── storage/<stage>-<run>/      # the saved series and the package's output: results depend on them
    ├── scratch/                    # caches, build products, trash: disposable, never archived
    ├── letters/                    # correspondence drafts
    └── memory/                     # for an agent, not for a person: MEMORY.md (entry point), decisions,
                                    #   design notes, reviews/<date>-<topic>/
```

## What goes where

- `README.md` answers in at most 30 lines what the study is for, what was found (the key numbers and the main
  limitation), with which parameters, and which files to open first, in order. A study in several stages has a table
  of them: stage, question, runs, result, link. It is rewritten, not appended to.
- `share/` is everything a person is meant to open: the package's combined figures (`<label>.png`, the label made of
  the body and the resonance) with a `table.csv` of one row per figure (the status, confidence and reason from
  `summary.csv`, the run id, the source folder), a full list split into `by_status/<status>/`, changed verdicts in
  `changed/` (`<label>__1_before.png`, `<label>__2_after.png` and a `table.csv` with both verdicts and the cause),
  and documents such as a catalog of examples with its own figures.
- `analysis/` holds what was made to take a decision (a diagnostic plot, a comparison table) and is not for final
  reading. A study without such material has no `analysis/`.
- `scripts/` holds the files that are run, wherever they run (this machine or a remote one), named by step in run
  order (`01_integrate.py`, `02_reclassify.py`, `03_figures.py`, a remote launcher such as `01_run_remote.sh`), so
  the study can be run again step by step; shared modules go to `scripts/lib/`, one-off builders to
  `scripts/oneoff/`. Run parameters live beside the scripts or in `inputs/`.
- `memory/` is written for an agent and may be long: `MEMORY.md` holds the current state and the map of the files;
  the decisions are dated, with their reasons; the commands rebuild the figures from the kept CSV files and the full
  runs from the inputs. Reviews by people or by other models go to `memory/reviews/` with the revision they read.
- Stages share one tree: every stage-specific name starts with the stage (`s1-cases`, `s2-sample`), so `share/`
  shows all stages together and a prefix shows one. A comparison of two runs is its own collection
  (`share/s2-run2-vs-run3/changed/`).
- The figures in `manuscript/` are drawn only from CSV files in `manuscript/data/` by scripts, so a figure can be
  redrawn without the saved series.
- `runs/<run>/run.json` records what makes a run reproducible: the package version and commit (with the diff when the
  tree was not clean), the initial elements and their epoch, the integrator and its step, the span and the output step,
  the elements frame (`elements_frame` in the saved output), and the classifier settings that differ from `.env.dist`.
  A reclassification of saved output is a new run id that points to the integration it reads.
- `storage/` is not disposable: the series are often impossible to obtain again (other initial data, other
  computations). It is archived with the study; anything that can be thrown away goes to `scratch/`.

## Archiving

A finished study moves to the archive disk whole: copy it, write a checksum manifest (`shasum -a 256` of every file)
and verify the copy against it, add the location to `INDEX.md` and `catalog.yaml`, keep the manifest in
`manifests/`, and only then delete the local folder. `INDEX.md` keeps the study's question, answer, parameters and
open threads, so a person and an agent still know what it was and where it is. Code that other projects rely on must
not read a study's folder: copy the small inputs it needs into that project first.
