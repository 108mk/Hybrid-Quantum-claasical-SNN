# Audit of the 2023 notebooks

December 2026. This file records what the notebooks committed in 2023 contain, checked cell by cell,
and where they differ from the old README. It is the reason the rebuild in this folder exists.

Scope: the 16 notebooks in the repository root, `pre-training-model/`, `model-testing/` and
`noise-mixing-daatsets/`. The N-CARS code is not in the repository and is not audited (see finding 9).

Each finding names its evidence. "Test" means a test in `rebuild/tests/` that anyone can run.

## Summary

| # | Finding | Consequence |
| --- | --- | --- |
| 1 | No results are stored in the repository | The old README's conclusion had no committed evidence |
| 2 | The circuit allocates 45 weights and reads 20 | The "depth 2" circuit has one layer |
| 3 | The readout on qubit 0 is always zero; input feature 0 has no effect | The quantum layer is 4-in, 4-out, not 5-in, 5-out |
| 4 | At initialisation all circuit outputs are close to zero | Training starts from an uninformative layer |
| 5 | The test-bench "classical" model is the whole spiking network | No parameter-matched classical head was tested |
| 6 | The data are static images shown for 10 steps | Not N-MNIST or N-CIFAR10, which the old README named |
| 7 | The neuron is a spiking ReLU without leak | Not a leaky integrate-and-fire neuron |
| 8 | Paths and cells were copied between notebooks | The notebooks do not run as committed |
| 9 | The N-CARS work has no code here | Only its training curves can be checked |

## 1. No results are stored

- 15 of the 16 notebooks have no cell outputs. `[5_ary]_pretrain_5x2_squeeze_FashionMNIST.ipynb` has two,
  both array shapes.
- The test-bench notebooks write `<dataset>_hybrid1.npz`, `hybrid no perlin.png` and `hybrid perlin.png`.
  None of these files is in the repository.
- The only numbers that survive are inside checkpoint file names that the notebooks load. The checkpoints
  themselves are not in the repository.

| Notebook | File name | Reading |
| --- | --- | --- |
| MNIST pre-training | `5x2_zz_0_0.9458734035491943_1.3720676898956299.h5` | epoch 0, training accuracy 0.946, loss 1.372 |
| KMNIST, CIFAR and INET pre-training | `5x2_zz_16_0.9777768956164428_0.08159855753183365.h5` | epoch 16, training accuracy 0.978, loss 0.082 |
| Fashion-MNIST test bench | `5x2_zz_32_0-Copy1.9413061141967773_0.19680170714855194.h5` | epoch 32, training accuracy 0.941, loss 0.197 |

These are training accuracies of the hybrid model. No test accuracy, no accuracy under noise and no
classical figure is recorded beside them. The old README's statement that "a conclusive quantum speedup
was not very apparent" therefore could not be checked from the repository.

## 2. The circuit allocates 45 weights and reads 20

The pre-training notebooks set `q_depth = 2` and `tensor_length = n_qubits*(n_qubits-1)*q_depth + n_qubits`,
which is 45 for five qubits. The test-bench notebooks use `n_qubits*(n_qubits-1)*q_depth + n_qubits*(q_depth-1)`,
also 45. `entangling_layer` is called once and draws two weights for each of the 10 qubit pairs, so it reads
20. `q_depth` appears nowhere else. The other 25 weights receive no gradient.

The circuit, as coded:

    H on every qubit
    RZ(x_k) on qubit k                      (data)
    for i = 1..4, for j = 0..i-1:
        CNOT(j, i); RZ(w) on i; RX(w') on i; CNOT(j, i)
    measure <Z> on every qubit

Test: `test_2023_circuit_reads_20_of_the_45_declared_weights`. The simulator used in that test agrees with
PennyLane running the notebooks' own `quantum_net` to 1e-10 (`test_matches_pennylane`).

## 3. One readout is always zero and one input is ignored

Qubit 0 receives a Hadamard gate and RZ(x_0), and after that is only ever the control of a CNOT. All of
these leave its Z populations at one half each, so `<Z_0> = 0` for every input and every weight. RZ(x_0) is
diagonal and commutes with every later gate and with every measurement, so x_0 drops out of all five outputs.

More generally, readout k depends only on inputs 1 to k. Readout 1 depends on x_1 alone.

So the layer between `pre_net` and `post_net` carries four inputs to four outputs. `pre_net` still has
128 weights and a bias feeding the ignored input, and `post_net` has five weights multiplying a constant zero.
Of the 720 parameters in the head (645 + 45 + 30), 561 can change its output: 720 less the 25 unread circuit
weights, the 129 that feed the ignored input and the 5 that multiply zero.

Tests: `test_2023_circuit_readout_on_qubit_0_is_identically_zero`, `test_2023_circuit_ignores_input_feature_0`,
`test_2023_circuit_readout_k_depends_only_on_inputs_1_to_k`, `test_parameters_that_can_change_the_output`.

## 4. At initialisation the circuit outputs are close to zero

The weights start as `0.01 * randn`. With all weights at zero, each CNOT pair cancels and every qubit stays
on the equator of the Bloch sphere, so every `<Z>` is zero whatever the input. With the notebooks' spread
of 0.01, no output exceeded 0.1 in magnitude over 2,000 random inputs and 20 random weight draws.

Test: `test_2023_circuit_readouts_are_near_zero_at_the_notebooks_initialisation`.

This is consistent with the MNIST file name in finding 1: a loss of 1.37 beside 94.6% accuracy. The loss
of a five-class classifier that outputs equal probabilities is ln 5 = 1.61. That reading is an inference;
the checkpoint is not available to confirm it.

## 5. The "classical" model in the test benches is the whole spiking network

The test-bench notebooks for MNIST, KMNIST, CIFAR and INET list one model each, for example
`./KMNIST/spikeaware_kmnist_final.h5`, described there as "classical for the above". That file is the
spiking network trained end to end (`ClassicalSNNGenerator.ipynb`, last cells). The Fashion-MNIST test bench
lists one hybrid checkpoint instead.

A classical head of the same shape as the quantum one, `DressedClassicalNet`, is defined in several
notebooks (width 6 in `ClassicalSNNGenerator.ipynb` and the MNIST and KMNIST test benches, width 5 in the
CIFAR and INET test benches). It is instantiated once, in `ClassicalSNNGenerator.ipynb`, and the cells
after it replace the model before `train` is called. No committed cell trains or tests it.

So the comparison the committed code supports is: frozen spiking layer with a quantum head, against the
spiking network with all of its weights trained. The two differ in more than the head.

## 6. The data are static images

The old README named N-MNIST and N-CIFAR10, which are event-camera recordings. The notebooks load ordinary
image files (`train-images-idx3-ubyte` for MNIST and Fashion-MNIST, `k49-train-imgs.npz`,
`cifar-train-imgs.npz`, `inet-train-imgs.npz`) and repeat each image for `n_steps = 10` time steps with
`np.tile`. No notebook imports an event-data library or reads an event file. A search of all 16 notebooks
for N-MNIST, N-CARS, tonic, spikingjelly, snntorch, norse and DVS finds nothing.

Other details of the data handling:

- Five classes per dataset: MNIST 5–9, Fashion-MNIST 5–9, and 0–4 for the other three.
- The `k49` files are Kuzushiji-49 (49 classes), not Kuzushiji-MNIST (10 classes).
- The test set is the last 30% of the training file for those classes, not the official test file.
  Training uses the first 5,000 images of the first 70%.
- Noise is added to the test images only. Salt-and-pepper, Gaussian, Rayleigh and uniform noise are drawn
  afresh for each of the 10 time steps; Perlin noise is one pattern per image, repeated over the steps.
  Nothing is clipped to [0, 1].
- What "INET" was is not recorded. The file is not in the repository.

## 7. The neuron model

All notebooks build the same network:

    Linear(784, 128)
    pytorch_spiking.SpikingActivation(ReLU(), dt=0.01, spiking_aware_training=True)
    pytorch_spiking.TemporalAvgPool()
    Linear(128, 10)

`SpikingActivation` integrates the ReLU output without leak and emits a spike each time the integral
crosses one. In the backward pass it uses the gradient of the ReLU. This is rate coding with a
straight-through gradient. There is no membrane leak, no reset potential and no hand-chosen surrogate
function, so "leaky integrate-and-fire" does not describe the code in this repository.

With 10 steps of 0.01 s, a unit whose rate is below 10 spikes at most once in the window. Its pooled
output is then either 0 or 10, and equals 10 with probability one tenth of the rate. The features the
heads see are noisy for that reason alone.

Tests: `tests/test_spiking.py`, which also checks the re-implementation in `qsnn/spiking.py` against
`pytorch-spiking 0.1.0` bit for bit.

## 8. Copied paths and cells

- `[5_ary]_pretrain_5x2_squeeze_CIFAR.ipynb` has the same code as the KMNIST notebook, cell for cell. It
  loads the `k49` files and the KMNIST spiking network.
- `[5_ary]_pretrain_5x2_squeeze_INET.ipynb` loads `./INET/raw/k49-train-imgs.npz`.
- The KMNIST, CIFAR and INET pre-training notebooks load a checkpoint with the same file name, digits
  included (finding 1).
- In the MNIST, KMNIST, CIFAR and INET pre-training notebooks `train` saves under a `4_class_...` folder,
  with a `6x2_zz_` prefix in three of them, while the checkpoint loaded afterwards is `5_class_.../5x2_zz_...`.
- No pre-training notebook calls `train`. Each defines it and then loads a checkpoint.
- The notebooks read from folders (`./HybridQSNN/...`, `./HybridSQNN/...`, `./saved_data_...`) that are
  not in the repository.

The notebooks record the method that was used. They cannot be run as committed, and the save paths show
that they are not exactly the code that produced the checkpoints they load.

## 9. The N-CARS classifier

The old README says the N-CARS code belongs to Tata Elxsi and is not here. What the repository holds:

- `tensor-board/TensorBoard01_NCARS.pdf` and `TensorBoard02_NCARS.pdf`: training accuracy of about 0.998
  and validation accuracy of about 0.99 after roughly 250 steps, dated 30 June 2023.
- `certificate-TATA_Elxsi/`: the completion letter, 2 May to 3 August 2023.

The architecture, neuron model and training method of that classifier cannot be checked from this
repository. The paper the old README cites for it, Cordone et al. (arXiv:2205.04339), trains networks of
parametric leaky integrate-and-fire neurons with surrogate gradients. Whether the internship code followed
the paper in those respects is for the author to state; nothing here can show it.

## What the rebuild does about each finding

| Finding | In the rebuild |
| --- | --- |
| 1 | Every run writes CSV files; tables and figures are generated from them; all are committed |
| 2, 3, 4 | The 2023 circuit is kept as coded and tested beside two circuits without dead parts |
| 5 | A classical head of the same shape is trained on the same frozen features as each quantum head |
| 6 | Datasets are downloaded from public sources with checksums; the official test files are used |
| 7 | The spiking layer is re-implemented in one short file and tested against the 2023 library |
| 8 | One script runs everything from a clean checkout |
| 9 | Not addressed. The N-CARS code is not public |
