# How much memory does a large scikit-learn forest need?

By DabbleLabs, December 2026.

A measurement study of serving RandomForest and ExtraTrees models with output identical to scikit-learn, on CPU.
It is published as it stands: no maintenance, no support, no promise that issues will be read.

## The short version

- On six forests of 4 to 43 million nodes, scikit-learn and treelite held 0.56 to 4.4 GB of resident memory.
- A plain array of 12-byte nodes held the same models in 27 to 262 MB, **16 to 22 times less** than the smaller
  of those two, with identical predictions, and ran 3 to 6 times faster than scikit-learn on batches.
- A more elaborate 4-byte-node format used less still on some models, but **not much**: 0.97 to 2.3 times
  smaller than the plain array. It was also 1.2 to 2 times slower than the plain array.
- Compiling a forest to C also works at this size if the generated functions are split. The libraries were larger
  than either array format and took many minutes to build.

None of the ideas here is new. The point is how far the simple ones go.

## What the two formats do

**Plain (12 bytes per internal node).** Store only internal nodes; a leaf is a code held by its parent. Keep the
threshold as float32, rounded down, which cannot change any decision because scikit-learn converts inputs to
float32. Pack the feature number, missing-value direction and child offset or leaf codes into 8 more bytes. Store
each distinct leaf value once, as the same float64s. Sum trees in scikit-learn's order.

**Compact (usually 4 bytes per internal node).** The same, plus each threshold is replaced by its rank among that
feature's thresholds, and fields are packed into one 32-bit word with a second word only when something does not
fit.

Both walk 32 rows at a time so that memory loads overlap. The plain layout and its traversal are about 40 lines of
C; the compact one is a few hundred.

## Results

Resident memory of the loaded model (MB), then seconds to predict 20,000 rows on one thread. Every figure shown
is from an engine that matched scikit-learn exactly. "-" means not built.

| Model (100 trees) | Nodes | scikit-learn | treelite | TL2cgen, split | Lean C | Plain | Compact |
|---|---|---|---|---|---|---|---|
| synthetic 10-class, RF | 4.0M | 703 / 0.73 | 561 / 3.9 | - | 42 / 0.39 | 27 / 0.23 | 19 / 0.47 |
| synthetic regression, RF | 10.1M | 1,134 / 1.34 | 1,008 / 4.3 | 203 / 2.4 | 106 / 0.51 | 64 / 0.30 | 62 / 0.42 |
| household power, RF | 25.7M | 2,670 / 1.59 | 2,549 / 5.5 | 376 / 2.5 | 184 / 0.67 | 156 / 0.34 | 68 / 0.46 |
| synthetic 10-class, ET | 9.2M | 1,622 / 1.33 | 1,295 / 5.9 | - | - | 59 / 0.33 | 44 / 0.60 |
| synthetic regression, ET | 16.0M | 1,665 / 1.19 | 1,594 / 4.4 | - | - | 99 / 0.30 | 102 / 0.51 |
| household power, ET | 43.4M | 4,439 / 1.91 | 4,430 / 5.1 | - | - | 262 / 0.30 | 237 / 0.35 |

RF is RandomForest, ET is ExtraTrees. Timings on this laptop moved by up to about 50% between runs; read the
speed columns as rough. Memory figures moved by a few MB.

**When the extra work pays.** The compact format is clearly smaller only where a feature's thresholds repeat
heavily. The household power inputs are recorded to few decimals, so its random forest has few distinct
thresholds and the compact arrays are 2.3 times smaller. On the synthetic regression extra-trees model almost
every threshold is different, the table of thresholds costs as much as it saves, and the plain array is smaller.

## Compiled code

TL2cgen turns a forest into C, one function per tree. At this size one such function did not compile within 60
seconds under gcc or clang at any of -O0, -O1 or -Os (twelve compiles running at once). Moving subtrees into separate functions, leaving every test
and leaf statement as it was, fixes that. "Lean C" is a smaller generator written for comparison: it compares
threshold ranks and returns a leaf code.

| Household power RF | TL2cgen, split | Lean C |
|---|---|---|
| Library file | 379 MB | 189 MB |
| Compile, gcc -O1 | about 40 minutes, 7 jobs | about 12 minutes, 11 jobs |
| Largest compiler process | 1.8 GB | 0.5 GB |

Generating the TL2cgen source for this model peaked at 15.6 GB of memory. Converting it to the compact arrays
takes about 9 seconds.

Compiled code has one real advantage that the resident figures hide: it is backed by a file, so several processes
share one copy and the system can drop and reload it. The arrays here are private memory unless worker processes
are forked after loading.

Only -O1 was tried for the full builds, and TL2cgen's times include converting inputs to float64. Treat its speed
as a lower bound.

## Before you shrink a forest, check you need it

One split, one seed, no tuning:

| Data | Default RF | RF, at least 3 rows per leaf | HistGradientBoosting, 300 iterations |
|---|---|---|---|
| household power | R2 0.99923, 25.7M nodes | 0.99922, 8.3M | 0.99932, 18,300 (mean absolute error worse, 0.0169 against 0.0151) |
| synthetic regression | R2 0.9383, 10.1M | 0.9388, 2.8M | 0.9543, 8,357 |
| synthetic 10-class | accuracy 0.777, 4.0M | 0.769, 2.2M | 0.837, 183,000 |

If you are free to change the model, a smaller model is usually the better answer. These formats are for serving
a large forest you already have and must not change.

## How exactness was checked

- **All six large models, both formats:** identical to scikit-learn on the test rows and on rows built to sit
  exactly on, and just above, the forest's thresholds.
- **Compact format:** every node of nine models (109 million nodes) compared with scikit-learn's own arrays,
  which covers all inputs and not only sampled rows. More than 3,000 random forest configurations with random
  settings, part of them under AddressSanitizer and UndefinedBehaviorSanitizer.
- **Plain format:** 1,136 random forest configurations, 279 of them under the sanitizers. It has no node-by-node
  check.
- No differences were found on supported versions. One defect was found along the way: models from old
  scikit-learn releases gave wrong answers. The compact converter now refuses them.

"Identical" means identical to scikit-learn with `n_jobs=1`. With several threads scikit-learn adds the trees in
whatever order they finish, and its own regression output changes in the last digits between runs.

## Limits

- **scikit-learn 1.4 or newer.** Older releases stored class counts in the leaves. The compact converter refuses
  them; the plain one is study code and checks nothing. Tested on 1.4.2, 1.7.2 and 1.10.0.
- One machine: x86-64 laptop (i7-1255U), Linux under WSL2, gcc 13.3. Nothing tested on Windows, macOS or Arm.
- Prediction only. No categorical splits, multiple outputs or gradient boosting.
- You still need enough memory to train the model and to hold it while converting.
- **Do not load files you did not create.** Loading does not validate them; a damaged file can crash the process
  or worse.
- Compact: feature and threshold-rank bits together are limited to 28. A 458 MB model with 1,000 features and one
  dominant continuous feature was refused.
- Plain: at most 1,024 features and about 33 million distinct leaf values.
- Small forests are a few MB in any engine; on them compiled code sometimes uses less than either format.
- Six large models, but only three datasets: two synthetic, and one real (household power) whose target another
  input column almost determines.

## Related work

- [TL2cgen](https://github.com/dmlc/tl2cgen) compiles forests to C and can replace thresholds by ranks.
- [ALGLIB compressed forests](https://alglib.net/decision-forest/binary-compression.php) pack nodes with short
  offsets, 4 to 6 times smaller than ALGLIB's usual format; split values are rounded to a 16-bit mantissa.
- [rafor](https://docs.rs/rafor) (Rust) also stores only internal nodes, about 8 bytes per node.
- [Painsky and Rosset](https://arxiv.org/abs/1810.11197) compress forests losslessly and predict from the
  compressed form.
- [slim-trees](https://github.com/QuantCo/slim-trees) makes saved scikit-learn models smaller on disk.
- QuickScorer and [Forest Packing](https://arxiv.org/abs/1806.07300) reorganise forests mainly for speed.

Short searches found no maintained package that serves a scikit-learn forest exactly at this size. That is not
proof that none exists.

## Setup and method

scikit-learn 1.10.0, treelite 5.0.0 (4.8.1 with TL2cgen 1.0.0). Forests use library defaults with 100 trees and
`random_state=1`, trained on 80% of the rows. Data: household power consumption from the
[jbrownlee/Datasets](https://github.com/jbrownlee/Datasets) mirror at commit d20fcb6 (300,000 rows);
`make_classification` (100,000 x 40, 10 classes, seed 11); `make_friedman1` (100,000 x 20, seed 12). Memory is
the growth of resident set size from after imports to after a first prediction, in a fresh process. Speed is the
median of 5 runs, one thread pinned to one core; the table averages two such measurements for the array and
compiled engines.

## Reproducing

Linux (Ubuntu under WSL2 was used), x86-64, gcc, git, and Python 3.12 with venv. Everything is built or downloaded
under `work/`, or under `$FOREST_WORK`; the path must not contain spaces. Allow about 40 GB of disk for all of it.

```
./run.sh setup
./run.sh test
./run.sh models
./run.sh compiled
./run.sh measure
python3 scripts/check_readme.py work/large.txt
```

The six large models need up to about 12 GB of memory to train and check, and generating TL2cgen code for the
largest one needs about 16 GB. `TREES=5 ./run.sh ...` (in a separate `FOREST_WORK`) runs the same steps on small
forests to check that the scripts work. The last command compares your run with the results table: expect memory
to match and times to differ.

A rerun of these scripts on the same machine, from fresh environments, retrained all six models and reproduced
every memory figure it measured within 2%, with times within about 30% ([results/rerun.txt](results/rerun.txt)).
The two compiled libraries of the household power forest were not rebuilt.

| Statement | Script |
|---|---|
| One unsplit TL2cgen function does not compile in 60 seconds | `scripts/compile_one.sh` |
| Accuracy of smaller models | `scripts/accuracy.py` |
| Old scikit-learn releases | `scripts/versions.sh` |
| Threads change the last digits; a wide model is refused | `scripts/claims.py` |
| Fuzzing under sanitizers | `scripts/sanitize.sh` |

`results/` holds the raw measurements behind the article (`large.txt` for the table above). They were made with the study's working scripts; the
scripts here are the same procedures with machine paths removed and names tidied. In `results/large.txt`,
`simple12` is the plain layout and `tl2` is TL2cgen. `results/small_models*` cover the smaller forests. Dataset
names: `h2_power` is household power, `h7_synth_clf` the synthetic 10-class set, `h8_synth_reg` the synthetic
regression set. The household power data comes from the UCI Machine Learning Repository and is downloaded, not
included here.

Code: MIT. Article and measurements: CC BY 4.0. See [LICENSES.md](LICENSES.md).

The code and measurements, and this text, were produced by Claude, an AI model, working for DabbleLabs. It has
not been peer reviewed.
