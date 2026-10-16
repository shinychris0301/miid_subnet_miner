"""Recalculate the report's comparisons from saved public/local snapshots."""
import collections
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).parent


def load(name):
    return json.loads((ROOT / name).read_text())


def mean(rows, key):
    values = [float(r[key]) for r in rows]
    return statistics.mean(values) if values else None


board = load('all_miners_dashboard.json')
miners = board['miners']
summary = {'board': {
    'timestamp': board['timestamp'], 'listed_miners': len(miners),
    'same_timestamp_miners': sum(r['timestamp'] == board['timestamp'] for r in miners),
    'nonzero_score': sum(float(r.get('score') or 0) != 0 for r in miners),
    'nonzero_submissions': sum(float(r.get('num_submitted') or 0) > 0 for r in miners),
    'nonzero_reward': sum(float(r.get('final_reward_scaled') or 0) > 0 for r in miners),
}, 'miners': {}}
for uid in (20, 33):
    rows = load(f'uid{uid}_dashboard.json')
    # Four matching hourly windows before the common zero-grade period.
    paired = [r for r in rows if '2026-10-01T01' <= r['timestamp'] < '2026-10-01T05']
    distinct = load(f'uid{uid}_distinct_scores.json')
    by_type = collections.defaultdict(list)
    for r in distinct:
        by_type[r['variation_type']].append(r)
    summary['miners'][str(uid)] = {
        'paired_windows': [r['timestamp'] for r in paired],
        'paired_mean': {k: mean(paired, k) for k in
                        ('score', 'avg_identity_preservation', 'num_submitted', 'response_time')},
        'distinct_signature_count': len(distinct),
        'per_type': {vt: {'n': len(rs),
                         'mean_validation': mean(rs, 'validation_score'),
                         'mean_identity': mean(rs, 'identity_score'),
                         'score_counts': dict(collections.Counter(r['validation_score'] for r in rs))}
                     for vt, rs in sorted(by_type.items())},
    }
events = load('local_events.json')
summary['local'] = {'complete_requests': len(events['complete']),
                    'evaluations': len(events['eval']), 'finals': len(events['final']),
                    'zero_requests': sum(r['ratio'] == '0/5' for r in events['complete'])}
summary['local']['after_recovery'] = {}
cs = [r for r in events['complete'] if r['timestamp'] >= '2026-09-30T18']
summary['local']['after_recovery'] = {
    'n': len(cs), 'ratio_counts': dict(collections.Counter(r['ratio'] for r in cs)),
    'mean_elapsed_s': mean(cs, 'elapsed_s'),
    'median_elapsed_s': statistics.median(float(r['elapsed_s']) for r in cs),
    'slot_fill_fraction': sum(int(r['submitted_count']) for r in cs) / sum(int(r['requested_count']) for r in cs),
    'mean_remaining_s': mean(cs, 'remaining_s'),
}
pes = [r for r in events['eval'] if r['type'] == 'pose_edit+expression_edit']
summary['local']['pe'] = {
    'evaluations': len(pes),
    'decision_counts': dict(collections.Counter(r['decision'] for r in pes)),
    'final_decision_counts': dict(collections.Counter(r['decision'] for r in events['final']
                                                    if r['type'] == 'pose_edit+expression_edit')),
}
summary['pe_budget_example_requests'] = len(load('pe_budget_examples.json'))
(ROOT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary, indent=2))
