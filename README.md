# NetSense AI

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
