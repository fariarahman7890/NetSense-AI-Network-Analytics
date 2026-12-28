# NetSense AI

Two simulation studies explore network measurements. [Latency forecasting](#latency-forecasting) uses time series. [Indoor positioning](#indoor-positioning) uses signal strength.

## Latency forecasting

Can short-window spectral features improve next-interval latency forecasts? This offline study simulates 6,000 intervals with periodic utilization, packet loss, jitter and bursts of excess delay. No network access is needed.

```sh
pip install -r requirements.txt
python netsense.py --seed 42 --csv trace.csv
python -m unittest -v
```

## Experimental design

The first 60% of eligible rows train the models. The next 20% calibrate a one-sided 99th percentile residual threshold on labeled normal intervals. The final 20% measure performance. Windows use the previous 32 readings, including prior test observations as they arrive. The CSV contains held-out spectral ridge forecasts and flags.

| Method | MAE (ms) | Alert precision | Alert recall |
|---|---:|---:|---:|
| Last observation | 5.149 | .645 | .417 |
| Ridge | 4.735 | .636 | .583 |
| Ridge with FFT bands | 4.740 | .636 | .583 |
| Concurrent load detector | — | .787 | 1.000 |

[Seed 42 results](results.json). Adding spectral power did little for this trace. Forecast residuals shrink when elevated latency persists. On development seed 31, spectral ridge recalled only 48.9% of incident ticks. A separate detector instead estimates normal latency from **current** utilization, squared utilization and loss using labeled healthy training data. This advantage depends on synchronized telemetry and closely matches the simulator equation. It cannot warn in advance.

Independent AI-assisted demonstration. Scores count ticks, so long incidents weigh more. Try new seeds and smaller injected delays before generalizing to operational links.

## Data flow

```mermaid
flowchart TD
  T[Simulated telemetry] --> W[Prior 32 ticks]
  W --> F[Time and spectral features]
  F --> R[Ridge forecast]
  W --> P[Persistence]
  R --> E[Forecast residual]
  P --> E
  T --> L[Current load and packet loss]
  L --> D[Healthy load regression]
  D --> A[After-arrival residual]
  A --> S[Calibrated alerts]
  E --> S
```

## Indoor positioning

How often can a receiver estimate its location when signals disappear? Run `python positioning.py` and `python -m unittest test_positioning -v`. [Per-seed results](positioning.json) include abstentions through the valid frame count.

Five simulated anchors cover a 20 × 12 m rectangle. A one-meter grid supplies 273 calibration fingerprints. Received strength falls by 21 dB per decade of distance with a one-meter floor. Calibration and test noise have standard deviations of 0.8 and 2 dB. Each seed follows the same 360-frame path. A common random mask pairs the methods. With fewer than two visible anchors both methods abstain.

| Signal dropout | Coverage | Nearest median (m) | Weighted 5-NN median (m) | Weighted 5-NN p95 (m) |
|---|---:|---:|---:|---:|
| 0% | 100% | 1.650 | 1.341 | 3.574 |
| 20% | 99.5% | 1.923 | 1.570 | 5.028 |
| 40% | 91.2% | 2.215 | 1.887 | 6.599 |
| 60% | 67.2% | 2.542 | 2.298 | 7.538 |

Errors use valid frames only. The table averages each statistic across seeds 0–9. At 60% loss, roughly one in three frames has no estimate. Report coverage alongside error. This AI-assisted simulation assumes independent dropout and a shared propagation law. It omits walls, multipath, device bias and field validation.
