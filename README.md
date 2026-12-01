# G143 · MP007 · OPD Waiting Time

This public code sample covers distribution drift and the model promotion rule for an OPD wait-time estimator. It contains a Population Stability Index implementation and a gate that promotes a candidate model only when its mean absolute error improves by at least the configured percentage.

The tests use synthetic values. This sample is a partial project excerpt.

With Python 3.12:

```shell
python -m pip install -r requirements.txt
python -m pytest -q
```
