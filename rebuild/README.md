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
- `quantum_mari` is the circuit the notebooks' head was adapted from: Mari et al. (2020), as in the
  PennyLane transfer-learning demo, with six layers so that its parameter count equals the classical head's.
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

Within one seed all heads start from the same random numbers, see the same batches in the same order,
and are tested on the same noisy images and the same spikes. Differences between heads are therefore
paired, and the tables give the mean paired difference over seeds with a 95% interval.

## Results

_Pending: the full run is in progress. This section is filled in by the next commit._

## Differences from the 2023 notebooks

| | 2023 notebooks | Rebuild | Reason |
| --- | --- | --- | --- |
| Test images | last 30% of the training file | official test file | standard, and public |
| Training images | first 5,000 of the first 70% | 5,000 drawn at random per seed | so seeds differ in data too |
| Batch order | the same every epoch | shuffled every epoch | standard |
| Seeds | one | ten | to put an interval on each number |
| Classical head | defined, never trained | trained on the same frozen features | the comparison needs it |
| Head training | up to 100 epochs, checkpoint picked by hand | 40 epochs, last epoch | no selection on results |
| Noise | files written once | drawn per seed, same recipe, shared by all models | paired comparison |
| Kuzushiji | file names of Kuzushiji-49, classes 0–4 | Kuzushiji-MNIST, classes 0–4 | the set torchvision ships; different characters |
| CIFAR | a local 28 × 28 file, preparation unknown | CIFAR-10, luma, resized 32 to 28 | public source |
| "INET" | a local file of unknown origin | Imagenette, luma, centre crop, resized to 28 | a stand-in, not a replication |
| Circuit simulator | PennyLane, one sample at a time | batched state vectors in PyTorch | fast enough for ten seeds; tested against PennyLane |
| Spiking layer | `pytorch-spiking 0.1.0` | 85 lines in `qsnn/spiking.py` | no unmaintained dependency; tested against the library |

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
about 50 minutes on four cores. One dataset and seed takes about four minutes:

```bash
python rebuild/run_experiment.py --datasets mnist --seeds 0 --out /tmp/qsnn-check
```

```bash
diff /tmp/qsnn-check/mnist_seed0_accuracy.csv rebuild/results/raw/mnist_seed0_accuracy.csv
```

Runs are deterministic: each task uses one thread and PyTorch's deterministic mode, and every random
number comes from a seed derived from the dataset and seed number. Two runs of MNIST seed 0 on the same machine gave byte-identical files.
Another processor or other library versions may change the last digits.

## Limits

- Five-class problems on 28 × 28 grey images with a 128-unit spiking layer. Nothing here says what
  happens at larger scale.
- The circuits are simulated exactly: no shot noise and no hardware noise. A real device would add both.
- Five qubits are trivial to simulate. This is a comparison of accuracy; it says nothing about speed.
- The 2023 numbers were not kept, so the rebuild neither confirms nor contradicts them.
- Kuzushiji-MNIST and Imagenette stand in for files that are not public (see the table above).
- Heads are trained for a fixed 40 epochs. `results/RESULTS.md` lists the change in training loss over the
  last five epochs so that a reader can see how far training had levelled off.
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
