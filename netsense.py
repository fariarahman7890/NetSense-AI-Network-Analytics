"""One-step latency forecasting. Each row uses only completed intervals."""
import argparse
import json
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def simulate(seed=42, n=6000):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    load = np.clip(.48 + .31*np.sin(t*2*np.pi/96) + rng.normal(0,.09,n), 0,1)
    loss = rng.binomial(100, .02*load**2)/100
    latency = 12 + 37*load**2 + 80*loss + rng.normal(0,1.3,n)
    incidents = np.zeros(n, dtype=bool)
    for start in rng.choice(np.arange(64,n-8), n//90, replace=False):
        incidents[start:start+rng.integers(1,8)] = True
    latency[incidents] += rng.uniform(20,55,incidents.sum())
    return np.column_stack([latency,load,loss]), incidents


def features(data, spectral=True):
    windows = np.lib.stride_tricks.sliding_window_view(data[:,0],32)[:-1]
    x = np.column_stack([data[31:-1], windows.mean(1), windows.std(1),
                         np.median(windows[:,-5:],axis=1), windows[:,-1]-windows[:,-5]])
    if spectral:
        power = abs(np.fft.rfft(windows,axis=1))**2 / 32**2
        x = np.column_stack([x, power[:,1], power[:,2:9].sum(1), power[:,9:].sum(1)])
    return x


def evaluate(seed=42, output=None):
    data, labels = simulate(seed)
    y, labels = data[32:,0], labels[32:]
    a, b = int(.6*len(y)), int(.8*len(y))
    metrics = {}
    for name in ['persistence','ridge','ridge_fft']:
        x = features(data, name=='ridge_fft')
        if name == 'persistence':
            pred = x[:,0]
        else:
            model = make_pipeline(StandardScaler(), Ridge(alpha=10))
            model.fit(x[:a], y[:a])
            pred = model.predict(x)
        error = y - pred
        normal = error[a:b][~labels[a:b]]
        threshold = np.quantile(normal,.99)
        alerts = error[b:] > threshold
        truth = labels[b:]
        tp = int((alerts & truth).sum())
        metrics[name] = dict(mae_ms=float(abs(error[b:]).mean()),
                             p95_ms=float(np.percentile(abs(error[b:]),95)),
                             threshold_ms=float(threshold), true_positives=tp,
                             precision=tp/max(1,int(alerts.sum())),
                             recall=tp/max(1,int(truth.sum())))
        if output and name=='ridge_fft':
            np.savetxt(output, np.column_stack([np.arange(b+32,len(data)), y[b:], pred[b:], alerts, truth]),
                       delimiter=',', header='tick,actual_ms,predicted_ms,alert,incident',
                       comments='',fmt=['%d','%.4f','%.4f','%d','%d'])
    # Once a tick arrives, use contemporaneous link load to distinguish congestion.
    load = data[32:,1]
    z = np.column_stack([load,load**2,data[32:,2]])
    healthy = ~labels[:a]
    expected = Ridge(alpha=.01).fit(z[:a][healthy],y[:a][healthy]).predict(z)
    residual = y - expected
    limit = np.quantile(residual[a:b][~labels[a:b]],.99)
    flags = residual[b:] > limit
    hits = int((flags & truth).sum())
    metrics["after_arrival"] = dict(precision=hits/max(1,int(flags.sum())),
                                    recall=hits/max(1,int(truth.sum())), threshold_ms=float(limit))
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--csv')
    args = parser.parse_args()
    print(json.dumps(evaluate(args.seed,args.csv),indent=2))
