# Rebuild of the 2023 study (December 2026)

This folder re-runs the hybrid quantum-classical spiking network study from the 2023 notebooks in a form
where every number can be regenerated from a clean checkout.

- [`results/RESULTS.md`](results/RESULTS.md): all numbers, generated from the raw files.
- [`AUDIT.md`](AUDIT.md): what the 2023 notebooks contain and why a rebuild was needed.

## Question

A small spiking network turns an image into 128 spike-rate features. Does it matter for accuracy, clean or
under noise, whether the layers after it are classical or contain a five-qubit variational circuit?

Konar et al. (2023) proposed such a hybrid network for noise-robust image classification. The 2023
notebooks set out to replicate it. They kept no results (see the audit).

## What is compared

One spiking network is trained per dataset and seed. Its spiking layer is then frozen and four heads are
trained on its features. All four have the shape `Linear(128, 5)`, `tanh(.)·π/2`, a 5-to-5 middle map,
`Linear(5, 5)`. Only the middle map differs.

| Model | Parameters that can change the output | What it is |
| --- | --- | --- |
| `snn` | 645 | the spiking network's own `Linear(128, 5)` classifier, trained with the spiking layer |
| `classical` | 705 | middle map `Linear(5, 5)`: the notebooks' classical head |
| `quantum_2023` | 561 | middle map: the five-qubit circuit exactly as the 2023 notebooks code it |
| `quantum_declared` | 720 | middle map: a two-layer circuit that uses all 45 weights the notebooks allocate |
| `quantum_mari` | 705 | middle map: the circuit of Mari et al. (2020), six layers |

Notes on the table:

- `quantum_2023` is the circuit of the notebooks, gate for gate. The audit explains why 561 of its 720
  parameters matter.
- `quantum_declared` is a reading of the notebooks' weight-count formula: the 2023 block twice, with an RX
  rotation on every qubit in between (20 + 5 + 20 = 45 weights). It does not appear in the notebooks.
  It was written for the rebuild.
- `quantum_mari` is the circuit of the PennyLane transfer-learning demo, which implements Mari et al. (2020)
  and whose structure and names the notebooks' head follows. It has six layers, as in the demo, which makes
  its parameter count equal to the classical head's.
- In `classical` the middle map and the last layer are both linear, as in the notebooks, so they act as
  one affine map. It has 705 parameters but the function class of 675.
- `snn` is not a head trained on frozen features. It is the spiking network's own output layer, trained
  together with the spiking layer. The 2023 test benches call this model "classical".

## Protocol

For each of 5 datasets and 10 seeds:

1. Take the dataset's five classes (MNIST and Fashion-MNIST 5–9, the others 0–4), as in the notebooks.
2. Draw 5,000 training images at random from the official training file.
3. Train `Linear(784, 128)`, spiking ReLU, average over time, `Linear(128, 5)` for 30 epochs. Each image is
   shown for 10 time steps of 0.01 s.
4. Freeze the first two layers. Train each head for 40 epochs on the same 5,000 images. Spikes are drawn
   afresh for every batch.
5. Test all five models on the official test images of the five classes: once clean and once for each of
   71 noise settings (salt and pepper, Gaussian, Rayleigh, uniform, Perlin). Noise is added to test images
   only.

Everything uses Adam with learning rate 0.001 and batches of 32, as in the notebooks.

Within one seed the first layer of every head starts from the same weights, all heads see the same
batches in the same order, and all are tested on the same noisy images and the same spikes. Differences between heads are therefore
paired, and the tables give the mean paired difference over seeds with a 95% interval.

## Results

<!-- results:start (written by rebuild/make_report.py from the raw files; do not edit) -->

In none of the 90 comparisons (5 datasets × 6 noise groups × 3 circuits) was a quantum head more accurate than the classical head of the same shape. In 47 it was less accurate; in the other 43 the 95% interval includes zero. Each comparison is a mean over 10 seeds of the difference between two heads trained on the same spiking network and tested on the same noisy images.

| Head | Difference from `classical`, all datasets and conditions [95% CI] | Comparisons where it is better | Comparisons where it is worse | Runs more than 5 points below `classical`, no noise |
| --- | --- | --- | --- | --- |
| `quantum_2023` | **−1.27 [−1.85, −0.69]** | 0 of 30 | 20 of 30 | 1 of 50 |
| `quantum_declared` | −0.33 [−0.76, +0.09] | 0 of 30 | 6 of 30 | 0 of 50 |
| `quantum_mari` | **−2.06 [−3.05, −1.07]** | 0 of 30 | 21 of 30 | 5 of 50 |

Differences are in percentage points of test accuracy; bold marks an interval that excludes zero.

Test accuracy without noise (%), mean ± standard deviation over 10 seeds:

| Dataset | `snn` | `classical` | `quantum_2023` | `quantum_declared` | `quantum_mari` |
| --- | --- | --- | --- | --- | --- |
| MNIST | 93.8 ± 0.6 | 93.2 ± 0.4 | 90.8 ± 5.2 | 92.6 ± 0.7 | 86.9 ± 7.4 |
| Fashion-MNIST | 92.0 ± 0.6 | 91.4 ± 0.3 | 90.8 ± 0.6 | 91.0 ± 0.5 | 90.0 ± 1.8 |
| Kuzushiji-MNIST | 83.8 ± 0.8 | 82.8 ± 0.6 | 80.9 ± 1.1 | 81.6 ± 1.2 | 80.0 ± 1.8 |
| CIFAR-10 (grey, 28 px) | 41.7 ± 0.7 | 42.2 ± 0.7 | 41.5 ± 0.9 | 41.8 ± 0.6 | 41.3 ± 0.8 |
| Imagenette (grey, 28 px) | 41.6 ± 1.2 | 42.5 ± 0.8 | 42.1 ± 0.5 | 42.3 ± 0.8 | 41.7 ± 0.6 |

![Test accuracy of every run](results/figures/clean_accuracy_per_run.png)

![Quantum heads minus the classical head](results/figures/differences_vs_classical.png)

**Training length.** The heads were trained for 40 epochs. In 6 runs a quantum head ended more than 5 points below the classical head. Continued to 200 epochs, 1 of the 6 still was, and the median gap of the 6 fell from 12.1 to 4.0 points.

MNIST was repeated in full with 200 head epochs (10 seeds). Difference from `classical` over all conditions [95% CI]:

| Head | 40 epochs | 200 epochs |
| --- | --- | --- |
| `quantum_2023` | −1.37 [−4.43, +1.69] | −1.00 [−3.07, +1.07] |
| `quantum_declared` | −0.01 [−1.41, +1.40] | −0.82 [−1.67, +0.03] |
| `quantum_mari` | **−5.91 [−9.79, −2.03]** | **−2.61 [−5.23, −0.00]** |

All tables, the accuracy under each noise family and the training curves: [results/RESULTS.md](results/RESULTS.md).

<!-- results:end -->

Notes:

- The table of differences pools everything into one number per circuit. The per-dataset and per-noise
  tables in `results/RESULTS.md` show the same sign almost everywhere.
- `quantum_2023` and `quantum_mari` have a few runs far below the rest (first figure). A mean and a
  standard deviation describe those poorly, so `results/RESULTS.md` also gives the median, the lowest and
  the highest run.
- Most of those runs are slow, not stuck; the paragraph on training length above gives the numbers. One
  run of `quantum_2023` stays near 77% on MNIST through 200 epochs. With 200 epochs on MNIST no circuit is
  ahead of the classical head and `quantum_mari` is still behind.
- `snn`, the output layer trained together with the spiking layer, is slightly more accurate than the
  heads on MNIST and Kuzushiji-MNIST. It is not a head on frozen features, so it is a reference point and
  not part of the comparison.
- On CIFAR-10 and Imagenette every model reaches about 42%, where guessing gives 20%. The spiking network
  learns little from these images, so those two datasets say little about the heads.

## Differences from the 2023 notebooks

| | 2023 notebooks | Rebuild | Reason |
| --- | --- | --- | --- |
| Test images | last 30% of the training file | official test file | standard, and public |
| Training images | first 5,000 of the first 70% | 5,000 drawn at random per seed | so seeds differ in data too |
| Batch order | the same every epoch | shuffled every epoch | standard |
| Seeds | one | ten | to put an interval on each number |
| Classical head | defined, never trained | trained on the same frozen features | the comparison needs it |
| Head training | up to 100 epochs, a checkpoint saved at each | 40 epochs, last epoch used | no selection on results |
| Noise | files written once | drawn per seed, same recipe, shared by all models | paired comparison |
| Kuzushiji | file names of Kuzushiji-49, classes 0–4 | Kuzushiji-MNIST, classes 0–4 | the set torchvision ships; different characters |
| CIFAR | a local 28 × 28 file, preparation unknown | CIFAR-10, luma, resized 32 to 28 | public source |
| "INET" | a local file of unknown origin | Imagenette, luma, centre crop, resized to 28 | a stand-in, not a replication |
| Circuit simulator | PennyLane, one sample at a time | batched state vectors in PyTorch | fast enough for ten seeds; tested against PennyLane |
| Spiking layer | `pytorch-spiking 0.1.0` | re-implemented in `qsnn/spiking.py` | one dependency fewer; tested against the library |

The noise recipes (levels, distributions, no clipping, one Perlin pattern per image) follow the 2023
`data_create_*.ipynb` notebooks. `tests/test_noise.py` checks the Perlin generator against the notebook's
function.

## Run it

Python 3.10 or later. The committed results used Python 3.13 on four CPU cores; no GPU is needed.

```bash
pip install -r rebuild/requirements.txt
```

```bash
python -m pytest rebuild/tests
```

```bash
python rebuild/run_experiment.py --jobs 4
```

```bash
python rebuild/make_report.py
```

The third command downloads the five datasets (about 1.1 GB with caches) into `rebuild/data/` and takes
about 45 minutes on four cores. The fourth rewrites `results/RESULTS.md`, the figures and the result
sections of the two README files.

The twelve runs with longer head training (see the end of `results/RESULTS.md`) take about another
45 minutes:

```bash
python rebuild/run_experiment.py --jobs 4 --head-epochs 200 --out rebuild/results/raw_long --datasets mnist
```

```bash
python rebuild/run_experiment.py --jobs 4 --head-epochs 200 --out rebuild/results/raw_long --runs fashionmnist:6 kmnist:3
```

One dataset and seed takes about four minutes:

```bash
python rebuild/run_experiment.py --datasets mnist --seeds 0 --out /tmp/qsnn-check
```

```bash
diff /tmp/qsnn-check/mnist_seed0_accuracy.csv rebuild/results/raw/mnist_seed0_accuracy.csv
```

Runs are deterministic: each task uses one thread and PyTorch's deterministic mode, and every random
number comes from a seed derived from the dataset and seed number. Repeating seed 0 of MNIST,
Fashion-MNIST and CIFAR-10 on the same machine reproduced the result files exactly, and the first 40
epochs of every 200-epoch run match the main run. Another processor or other library versions may change
the last digits.

## Limits

- Five-class problems on 28 × 28 grey images with a 128-unit spiking layer. Nothing here says what
  happens at larger scale.
- The circuits are simulated exactly: no shot noise and no hardware noise. A real device would add both.
- Five qubits are trivial to simulate. This is a comparison of accuracy; it says nothing about speed.
- The 2023 numbers were not kept, so the rebuild neither confirms nor contradicts them.
- Kuzushiji-MNIST and Imagenette stand in for files that are not public (see the table above).
- Heads are trained for a fixed 40 epochs in the main run, and the quantum heads were still improving
  slowly. Only MNIST (all ten seeds) and two single runs were continued to 200 epochs. For the other four
  datasets it is not known how much of the gap is slow training.
- Learning rate, batch size and the initial spread of the circuit weights are the notebooks' values. Nothing
  was tuned for any head. A tuned circuit might do better, and so might a tuned classical head.
- The intervals are not corrected for the number of comparisons.

## Layout

    rebuild/
      qsnn/spiking.py      spiking ReLU layer and the spiking network
      qsnn/circuits.py     state-vector simulator and the three circuits
      qsnn/heads.py        the classical head and the quantum heads
      qsnn/data.py         download and conversion of the five datasets
      qsnn/noise.py        the five noise families of the 2023 notebooks
      qsnn/train.py        training and paired evaluation
      run_experiment.py    one task per dataset and seed; writes results/raw/
      make_report.py       tables, figures and RESULTS.md from results/raw/
      tests/               checks against PennyLane, pytorch-spiking and the notebooks' own functions
      results/             raw per-run files, summary tables, figures, RESULTS.md
      AUDIT.md             findings on the 2023 notebooks

## References

- D. Konar, A. D. Sarma, S. Bhandary, S. Bhattacharyya, A. Cangi, V. Aggarwal, "A shallow hybrid
  classical–quantum spiking feedforward neural network for noise-robust image classification",
  Applied Soft Computing 136, 110099 (2023). doi:10.1016/j.asoc.2023.110099
- A. Mari, T. R. Bromley, J. Izaac, M. Schuld, N. Killoran, "Transfer learning in hybrid classical-quantum
  neural networks", Quantum 4, 340 (2020). arXiv:1912.08278
- `pytorch-spiking`, Applied Brain Research. The spiking layer of the 2023 notebooks.
