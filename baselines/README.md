# Baseline implementations

| Public method | Implementation | Main dependency |
|---|---|---|
| RC-TPD | `rc_tpd.py` | ReservoirPy + scikit-learn |
| RNN | `neural.py::VanillaRNNClassifier` | PyTorch |
| LSTM | `neural.py::VanillaLSTMClassifier` | PyTorch |
| PELT | `pelt.py` | ruptures |
| EWSNet | `ewsnet.py` | TensorFlow |

`rc_tpd.py` uses the adjacent readout-weight difference (`delta_wout`) as the
baseline feature. The RNN and LSTM share training utilities in `neural.py`.
The experiment-specific training, threshold selection, and exports are in
`experiments/synthetic_suite.py`.

These implementations are reproductions/adaptations for a common data split
and evaluation protocol; they are not claimed to be unmodified upstream code.
Method citations and DOI links are listed in
[`docs/REFERENCES.md`](../docs/REFERENCES.md).
