# Hybrid quantum-classical spiking neural network

Work on spiking neural networks from my internship at Tata Elxsi (May to August 2023), and a rebuild of
its public part made in December 2026.

The internship had two parts.

1. **A spiking classifier for event-camera data (N-CARS).** The code belongs to Tata Elxsi and is not in
   this repository. Its training curves are in `tensor-board/`.
2. **A hybrid quantum-classical spiking network on noisy images.** A replication study after Konar et al.
   (2023): a spiking layer followed by a five-qubit variational circuit, tested on images with added noise.
   The 2023 notebooks for this part are here, unchanged.

In December 2026 the notebooks of part 2 were audited. They had kept no results, and the circuit had
parts that did nothing. The folder [`rebuild/`](rebuild/) re-runs the study with a classical head of the
same shape, three circuits and ten seeds, and commits every number.

## Result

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

![Test accuracy of every run](rebuild/results/figures/clean_accuracy_per_run.png)

![Quantum heads minus the classical head](rebuild/results/figures/differences_vs_classical.png)

**Training length.** The heads were trained for 40 epochs. In 6 runs a quantum head ended more than 5 points below the classical head. Continued to 200 epochs, 1 of the 6 still was, and the median gap of the 6 fell from 12.1 to 4.0 points.

MNIST was repeated in full with 200 head epochs (10 seeds). Difference from `classical` over all conditions [95% CI]:

| Head | 40 epochs | 200 epochs |
| --- | --- | --- |
| `quantum_2023` | −1.37 [−4.43, +1.69] | −1.00 [−3.07, +1.07] |
| `quantum_declared` | −0.01 [−1.41, +1.40] | −0.82 [−1.67, +0.03] |
| `quantum_mari` | **−5.91 [−9.79, −2.03]** | **−2.61 [−5.23, −0.00]** |

All tables, the accuracy under each noise family and the training curves: [rebuild/results/RESULTS.md](rebuild/results/RESULTS.md).

<!-- results:end -->

What the numbers say:

- None of the three circuits improves accuracy, without noise or under any of the five kinds of noise,
  after 40 or after 200 epochs of head training.
- The 2023 circuit is a little less accurate than the classical head on four of the five datasets. On
  MNIST one stalled run makes the interval too wide to tell. One possible reason for the deficit is in the
  audit: one of the circuit's five inputs is ignored and one of its five outputs is always zero.
- A two-layer circuit that uses all the weights the notebooks allocate keeps pace with the classical head
  and does not beat it.
- The circuit of Mari et al. is the slowest to train. After 40 epochs several of its runs lag far behind
  (first figure). Five times the training roughly halves its gap on MNIST, and it is still behind.
- One run of the 2023 circuit stayed near 77% on MNIST through 200 epochs. The classical head had no
  such run.
- On CIFAR-10 and Imagenette every model reaches about 42%, where guessing gives 20%. The one-layer spiking
  network learns little from these images, so those two datasets say little about the heads.

What they do not say:

- Nothing about speed. Five qubits are simulated exactly on an ordinary computer; no quantum device was used.
- Nothing about larger circuits, deeper spiking networks or event-camera data.
- Nothing about the 2023 numbers, which were not kept.

## Contents

| Path | What it is | From |
| --- | --- | --- |
| `ClassicalSNNGenerator.ipynb` | trains the spiking network | 2023 |
| `pre-training-model/` | trains the quantum head on a frozen spiking layer; one notebook per dataset | 2023 |
| `noise-mixing-daatsets/` | writes the noisy test sets | 2023 |
| `model-testing/` | tests saved models on the noisy sets | 2023 |
| `images/` | diagram of the network | 2023 |
| `tensor-board/` | N-CARS training curves | 2023 |
| `certificate-TATA_Elxsi/` | internship completion letter | 2023 |
| [`rebuild/`](rebuild/) | code, tests, raw results and figures of the re-run | 2026 |
| [`rebuild/AUDIT.md`](rebuild/AUDIT.md) | what the 2023 notebooks contain, finding by finding | 2026 |
| [`rebuild/results/RESULTS.md`](rebuild/results/RESULTS.md) | all tables | 2026 |

The 2023 notebooks are kept as they were. They read files that are not in the repository and do not run
as committed. Use `rebuild/` to run anything.

## The network

![Network diagram from 2023](images/hybrid-quantum-classical-snn.png)

An image of 28 × 28 pixels is shown to the network for ten time steps. A layer of 128 spiking units turns
it into spike counts, which are averaged over time. In the hybrid model the 128 averages pass through a
linear layer to five angles, a five-qubit circuit, and a linear layer to five classes. The circuit is
simulated on a classical computer.

The spiking unit is a ReLU whose output is integrated without leak and emitted as spikes
(`pytorch-spiking`, "spiking-aware training"). The gradient used in training is that of the ReLU.

## Corrections to the earlier README

The 2023 version of this README, checked against the notebooks:

- It named N-MNIST and N-CIFAR10. The notebooks in this repository use static images: MNIST,
  Fashion-MNIST, Kuzushiji characters, CIFAR and one more set, each repeated for ten time steps.
  They contain no event-camera data.
- It called the quantum part a "Quantum VQE". The circuit is a variational layer inside a classifier,
  not a variational quantum eigensolver.
- It said that a conclusive quantum speed-up was not apparent. The notebooks measure accuracy, not speed,
  and kept no figures. The measured result is the one above.
- It said that gradient-based training is not always suitable for spiking networks. Nothing in this
  repository tests that statement.

## The N-CARS classifier

The classifier for the N-CARS event-camera dataset was the other part of the internship. The paper
consulted for it was Cordone et al. (2022). The code is the property of Tata Elxsi under the terms of the
internship.

What this repository holds on it: two TensorBoard exports dated 30 June 2023 in `tensor-board/`, showing a
training accuracy of about 0.998 and a validation accuracy of about 0.99 after about 250 steps, and the
completion letter. Nothing else about that model can be checked from here.

## Reproduce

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

Details, run times and limits are in [`rebuild/README.md`](rebuild/README.md).

## How the rebuild was made

The 2023 notebooks date from the internship and are unchanged. The audit and the code in `rebuild/` were
written in December 2026 with an AI coding assistant (Claude Code) at my direction.

## References

- D. Konar, A. D. Sarma, S. Bhandary, S. Bhattacharyya, A. Cangi, V. Aggarwal, "A shallow hybrid
  classical–quantum spiking feedforward neural network for noise-robust image classification",
  Applied Soft Computing 136, 110099 (2023).
  [doi:10.1016/j.asoc.2023.110099](https://doi.org/10.1016/j.asoc.2023.110099)
- L. Cordone, B. Miramond, P. Thierion, "Object detection with spiking neural networks on automotive
  event data" (2022). [arXiv:2205.04339](https://arxiv.org/abs/2205.04339)
- A. Mari, T. R. Bromley, J. Izaac, M. Schuld, N. Killoran, "Transfer learning in hybrid classical-quantum
  neural networks", Quantum 4, 340 (2020). [arXiv:1912.08278](https://arxiv.org/abs/1912.08278)

## Licence

MIT; see `LICENSE`.
