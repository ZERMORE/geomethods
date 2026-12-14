"""Run on old caches for a bound only, or replayed caches for exact P0."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from geomethods.scoring.aggregation import ema_top_p, lowest_w64
from geomethods.scoring.evaluation import compute_metrics, paired_bootstrap_delta


def analyze(folder, out, boot):
    k = json.loads((folder / 'manifest.json').read_text())['settings']['top_k']
    cap = 4 * (k - 1) / (k + 2)
    rows = []
    for line in (folder / 'index.jsonl').read_text(encoding='utf8').splitlines():
        r = json.loads(line)
        if r['split'] != 'test':
            continue
        with np.load(folder / 'features' / r['feature_file']) as f:
            d = f['cone_effective_dim'].astype(float)
            assert len(d) == r['scored_len'] and np.isfinite(d).all()
            signals = dict(original=d, capped=np.minimum(d, cap))
            row = dict(id=r['id'], error=int(r['error']), length=r['length'],
                       clean=r['parsed_answer'] is not None and r['stop_reason'] != 'max_new_tokens',
                       tokens=len(d), above=int((d > cap + 1e-5).sum()), peak=d.max())
            if 'cone_weight_pr' in f:
                for name in ['stable', 'weight_pr', 'null', 'angle_residual', 'uniform_pr']:
                    signals[name] = f['cone_' + name].astype(float)
                row['fallback'] = int(f['cone_fallback'].sum())
                np.testing.assert_allclose(1/signals['stable'] - 1/signals['null'],
                                           signals['angle_residual'], atol=2e-5)
            for name, values in signals.items():
                row[name+'_w64'] = lowest_w64(values)
                row[name+'_top15'] = ema_top_p(values)
        rows.append(row)
    df = pd.DataFrame(rows)
    assert df.id.is_unique and not df.isna().any().any(), 'Mixed or incomplete cache'
    df.to_csv(out / (folder.name+'_scores.csv'), index=False)
    results = []
    for label, sub in [('all', df), ('clean', df[df.clean]), ('long', df[df.clean & (df.length >= 1024)])]:
        print(folder.name, label, len(sub), sub.tokens.sum(), sub.above.sum(),
              (sub.above > 0).sum(), sub.peak.max(), flush=True)
        for agg in ['w64', 'top15']:
            for name in signals:
                s = sub[name+'_'+agg]
                ref = 'stable' if name in ('weight_pr', 'null', 'angle_residual', 'uniform_pr') else 'original'
                a = sub[ref+'_'+agg]
                record = dict(group=label, aggregation=agg, signal=name, reference=ref,
                              n=len(sub), errors=sub.error.sum(), tokens=sub.tokens.sum(),
                              above=sub.above.sum(), affected=(sub.above>0).sum(), max_dim=sub.peak.max(),
                              rho=spearmanr(a,s).statistic, **compute_metrics(sub.error,s))
                if 'fallback' in sub:
                    record['fallback'] = sub.fallback.sum()
                if boot and name in ('weight_pr','null'):
                    record.update(paired_bootstrap_delta(sub.error,a,s,n_boot=boot,seed=42))
                results.append(record)
    pd.DataFrame(results).to_csv(out / (folder.name+'_metrics.csv'), index=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--boot', type=int, default=3000)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    folders = sorted(args.root.glob('*_full'))
    if not folders:
        p.error('No *_full replay folders found')
    for folder in folders:
        analyze(folder, args.out, args.boot)
