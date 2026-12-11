| Model | Params | Accuracy | Macro F1 | ECE raw → calibrated | Coverage @ threshold | Acc. on accepted | Latency p50 / p95 (ms) | Train time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| eurosat-cnn | 288,746 | 0.9753 | 0.9747 | 0.0064 → 0.0035 | 0.960 @ 0.80 | 0.9902 | 0.52 / 0.58 | 1613 |
| eurosat-mobilenet | 1,528,106 | 0.9751 | 0.9736 | 0.0093 → 0.0047 | 0.951 @ 0.84 | 0.9930 | 0.61 / 0.63 | 405 |
| eurosat-baseline | 1,510 | 0.8119 | 0.8035 | 0.0240 → 0.0324 | 0.153 @ 0.99 * | 0.9839 | 0.23 / 0.28 | 9 |

\* No confidence threshold reached the precision target on the validation split; the threshold is the 0.99 fallback.
