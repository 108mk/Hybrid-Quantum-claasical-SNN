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

_Pending: the full run is in progress. This section is filled in by the next commit._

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
- It said that a conclusive quantum speed-up was not apparent. Speed was never measured, and the notebooks
  kept no accuracy figures. The measured result is the one above.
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

The 2023 notebooks are my own work from the internship. The audit and the code in `rebuild/` were written
in December 2026 with an AI coding assistant (Claude Code) at my direction.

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
