"""Reproducible rebuild (2026) of the hybrid quantum-classical spiking experiment.

The 2023 notebooks in the repository root are the original internship work.
This package re-implements that pipeline as plain modules so that every number
in ``rebuild/results`` can be regenerated with one command.
"""

__all__ = ["circuits", "data", "heads", "noise", "spiking", "train"]
