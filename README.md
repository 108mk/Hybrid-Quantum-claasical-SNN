# Hybrid-Quantum-claasical-SNN
During my internship at TATA Elxsi, I worked on a spiking neural network for neuromorphic object detection. I implemented a classical SNN on N-MNIST, N-CIFAR10, and then finally on the N-CARS dataset. I extended the work on a hybrid Quantum-classical SNN to assess how useful Quantum VQE could be for object detection on noise-augmented Neuromorphic datasets.

**Outcomes: **
(i) The current spiking neural network suffers from a training issue, as gradient-based methods are not always suitable for them.
(ii) Quantum-classical spiking neural networks inherit the weaknesses of VQA (variation quantum algorithms); thus, a conclusive quantum speedup was not very apparent.


## Note: Codes for N-CARS are not available in this repository because they belong to TATA Elxsi (as per the clauses of the internship).

 Research paper consulted:
> Classical SNN
>> [Object Detection with Spiking Neural Networks on Automotive Event Data](https://arxiv.org/abs/2205.04339)
>
> Hybrid-Quantum-classical SNN
>> [A shallow Hybrid Classical-Quantum spiking feedforward neural network for noise-robust image classification](https://www.sciencedirect.com/science/article/pii/S1568494623001175) 

## Hybrid Network Architecture:
![image](https://github.com/108mk/Hybrid-Quantum-claasical-SNN/blob/803d12b66bab8a4838de361fa352027f8d7db427/images/hybrid-quantum-classical-snn.png)
