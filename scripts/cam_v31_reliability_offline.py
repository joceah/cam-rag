"""Replay old failed stage outputs without inference, annotation-based repair or network."""
import copy
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cam_rag.method.claims import index_sentences
from cam_rag.method.joint_evidence import materialize_joint
from cam_rag.method.output_protocol import decode_object, decode_final, final_schema
from cam_rag.method.config import StageOutputError
from cam_rag.structured import json_blocks, parse_structured
from cam_rag.transfer import inference_view, read_rows
from jsonschema import validate, ValidationError

OLD = ROOT / "results/cam_v31_dev50_20261209"
OUT = ROOT / "results/cam_v31_reliability_20261210"


def main():
    rows = [r for r in read_rows(OLD / "predictions_recovered_r2.jsonl")
            if r['dataset'] == 'ramdocs' and r['method'] in ('a0', 'a1')]
    wanted = {r['id'] for r in rows}
    examples = {r['id']: inference_view(r) for r in read_rows(ROOT / "data/normalized/ramdocs/test.jsonl") if r['id'] in wanted}
    counts = Counter()
    details, repaired = [], []
    replayed_rows = {(r['id'], r['method']): copy.deepcopy(r) for r in rows}
    for row in rows:
        if not row['prediction']['parse_error']:
            continue
        trace = row['cam_trace']
        call = trace['calls'][-1]
        text = call['response']['text']
        example = examples[row['id']]
        by_id = {d['id']: d for d in example['evidence']}
        docs = [dict(by_id[did], retrieval_score=0.0) for did in trace['candidate_ids']]
        detail = dict(id=row['id'], method=row['method'], stage=call['stage'], old_error=row['prediction']['parse_error'])
        try:
            data = decode_final(text) if call['stage'] == 'flat_generation' else decode_object(text)
        except StageOutputError as error:
            detail.update(classification='requires_new_format_request', error=str(error),
                          complete_value_shapes=[list(v) if isinstance(v, dict) else type(v).__name__ for _, _, v in json_blocks(text)])
            counts['final_format_requires_request' if call['stage'] == 'flat_generation' else 'joint_format_requires_request'] += 1
        else:
            if call['stage'].startswith('joint_evidence_arbitration'):
                original = copy.deepcopy(data)
                materialize_joint(data, trace['claims'], docs, index_sentences(docs), recover=False, legacy=True)
                audit = data['component_audit']
                detail.update(classification='joint_components_replayed', accepted_checks=audit['accepted_checks'],
                              initial_claims=len(trace['claims']), missing_checks=audit['missing_checks'],
                              rejected_components=dict(Counter(r['component'] for r in audit['rejected'])))
                counts['joint_components_replayed'] += 1
                counts['joint_all_initial_checks_valid'] += not audit['missing_checks']
                counts['joint_initial_checks_accepted'] += audit['accepted_checks']
                counts['joint_initial_checks_missing'] += len(audit['missing_checks'])
                repaired.append(dict(id=row['id'], method=row['method'], original=original, materialized=data,
                                     final_answer_generated=False, protocol_change='recovery disabled; legacy array and document references explicitly replayed'))
            else:
                try:
                    validate(data, final_schema(example, docs))
                except ValidationError as error:
                    detail.update(classification='requires_new_schema_request', error=error.message)
                    counts['final_schema_requires_request'] += 1
                else:
                    detail['classification'] = 'deterministic_final_format_recovery'
                    counts['deterministic_final_format_recovery'] += 1
                    repaired.append(dict(id=row['id'], method=row['method'], normalized=data, final_answer_generated=False))
                    restored = replayed_rows[row['id'], row['method']]
                    restored['prediction'], _ = parse_structured(json.dumps(data), docs, 'ramdocs', 'flat')
                    restored['offline_format_recovery'] = True
                    restored['offline_original_parse_error'] = row['prediction']['parse_error']
        details.append(detail)
    report = dict(source=str(OLD / 'predictions_recovered_r2.jsonl'), scope='RAMDocs fixed50, A0/A1, FaithEval excluded',
                  method_rows=dict(Counter(r['method'] for r in rows)), failures=len(details), counts=dict(counts),
                  policy='Complete fences or uniquely labelled complete answer arrays only; reject duplicate keys, multiple values and malformed array contents. Joint components replayed with explicit legacy adapter, recovery disabled. No scores used.',
                  details=details)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / 'offline_replay_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    (OUT / 'offline_replayed_components.json').write_text(json.dumps(repaired, ensure_ascii=False, indent=2), encoding='utf-8')
    (OUT / 'offline_final_recovered_predictions.jsonl').write_text(
        ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in replayed_rows.values()), encoding='utf-8')
    print(json.dumps(dict(failures=len(details), counts=dict(counts))))


if __name__ == '__main__':
    main()
