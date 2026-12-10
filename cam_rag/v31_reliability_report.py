"""Offline full-denominator reliability and answer audit; never used for retries."""
import json
from collections import Counter

from cam_rag.transfer import ROOT, read_rows
from cam_rag.v31_report import audit
from cam_rag.v31_experiment import historical_rows
import cam_rag.transfer_report as base

OUT = ROOT / 'results/cam_v31_reliability_20261210'
OLD = ROOT / 'results/cam_v31_dev50_20261209'


def main():
    ids = json.loads((ROOT / 'configs/validation_ramdocs_50.json').read_text(encoding='utf-8'))['ids']
    examples = {r['id']: r for r in read_rows(ROOT / 'data/normalized/ramdocs/test.jsonl') if r['id'] in ids}
    rows = {}
    for path in (OUT / 'predictions.jsonl', OUT / 'predictions_a2.jsonl'):
        for row in read_rows(path):
            rows[row['id'], row['method']] = row
    scores = [base.score_row(examples[r['id']], r) for r in rows.values()]
    audits = [audit(examples[r['id']], r) for r in rows.values()]
    calls = read_rows(OUT / 'calls.jsonl')
    historical = historical_rows()
    summary = {}
    for method in sorted({r['method'] for r in rows.values()}):
        group = [r for r in rows.values() if r['method'] == method]
        aa = [a for a in audits if a['method'] == method]
        traces = [r.get('cam_trace', {}) for r in group]
        components = [t.get('joint_evidence', {}).get('component_audit', {}) for t in traces]
        failures = [r for r in group if r['prediction']['parse_error']]
        transport = [r for r in failures if any(x in str(r.get('error', '')) for x in
                     ('ConnectionError', 'Timeout', 'HTTP ', 'NameResolutionError',
                      'stream ended without a completion finish_reason'))]
        method_calls = [c for c in calls if c['method'] == method]
        actual_cost = base.cost_summary(method_calls)
        if any('error' in c for c in method_calls):
            actual_cost.update(tokens_are_lower_bound=True, failed_request_usage_unknown=True)
        shared = [c for r in group for c in historical[r['id']]['cam_trace']['calls']
                  if c['stage'].startswith('answer_extraction') or
                  (method == 'a0' and c['stage'].startswith('joint_abduction'))]
        logical_cost = base.cost_summary(shared + method_calls)
        if any('error' in c for c in method_calls):
            logical_cost.update(tokens_are_lower_bound=True, failed_request_usage_unknown=True)
        summary[method] = {
            **base.aggregate([s for s in scores if s['method'] == method]),
            'scope': 'fixed50' if len(group) == 50 else 'partial_fixed50',
            'expected_full_n': 50, 'completed_n': len(group),
            'structural_failures': len(failures) - len(transport), 'transport_failures': len(transport),
            'final_success_rate': (len(group)-len(failures))/len(group),
            'arbitration_success': sum(t.get('arbitration_success', False) for t in traces) if method != 'a0' else None,
            'partial_acceptance_questions': sum(t.get('arbitration_partial', False) for t in traces),
            'fallback_questions': sum(t.get('fallback', False) for t in traces),
            'format_retries': sum(c['stage'].endswith(':format_retry') and not c['reused'] for t in traces for c in t.get('calls', [])),
            'rejected_components': dict(Counter(x['component'] for a in components for x in a.get('rejected', []))),
            'missing_checks': sum(len(a.get('missing_checks', [])) for a in components),
            'states': dict(sum((Counter(a['states']) for a in aa), Counter())),
            'excluded_gold_surface': sum(len(a['excluded_gold_surface']) for a in aa),
            'excluded_wrong': sum(len(a['excluded_wrong']) for a in aa),
            'excluded_still_generated': sum(len(a['excluded_still_generated']) for a in aa),
            'uncertain_still_generated': sum(len(a['uncertain_still_generated']) for a in aa),
            'new_frontend_stage_requests': sum(not c['reused'] and c['stage'].startswith(('answer_extraction', 'joint_abduction'))
                                               for t in traces for c in t.get('calls', [])),
            'actual_cost': actual_cost,
            'shared_frontend_cost': base.cost_summary(shared),
            'logical_cost': logical_cost,
            'failures': [{'id': r['id'], 'error': r['prediction']['parse_error']} for r in failures]}
    oldrows = [r for r in read_rows(OLD / 'predictions_recovered_r2.jsonl') if r['id'] in examples]
    oldscores = [base.score_row(examples[r['id']], r) for r in oldrows]
    before = {m: base.aggregate([s for s in oldscores if s['method'] == m]) for m in ('a0', 'a1')}
    replay_scores = [base.score_row(examples[r['id']], r)
                     for r in read_rows(OUT / 'offline_final_recovered_predictions.jsonl')]
    replay_summary = {m: base.aggregate([s for s in replay_scores if s['method'] == m])
                      for m in ('a0', 'a1')} if replay_scores else {}
    for name, value in (('summary.json', summary), ('scores.json', scores), ('arbitration_audit.json', audits),
                        ('before_summary.json', before), ('offline_final_summary.json', replay_summary)):
        (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({m: {k: s.get(k) for k in ('completed_n', 'scope', 'failed', 'f1', 'wrong_adopted',
                     'arbitration_success', 'partial_acceptance_questions', 'fallback_questions', 'actual_cost')}
                      for m, s in summary.items()}, ensure_ascii=False))


if __name__ == '__main__':
    main()
