"""A2: question-bound verification followed by a separate conflict request."""

import copy
import json

from jsonschema import ValidationError, validate

from cam_rag.method.config import StageOutputError
from cam_rag.method.joint_evidence import joint_schema, materialize_joint, obj, enum, STRING
from cam_rag.method.output_protocol import format_request


def split_arbitration(example, documents, claims, tables, trace, request, recover=False):
    if recover:
        raise StageOutputError("A2 protocol requires recover_claims=false")
    schema = joint_schema(claims, documents, tables)
    verification_schema = obj({k: schema['properties'][k] for k in
                               ('question_constraints', 'answer_type', 'checks')})
    context = {"question": example['query'], "task": example['task'],
               "query_context": example.get('query_context', {}),
               "claims": [{k: c[k] for k in ('id', 'source_id', 'answer', 'statement', 'condition', 'sentence_ids')}
                          for c in claims],
               "sources": [{"id": d['id'], "title": d['title'], "sentences": tables[d['id']]} for d in documents]}
    prompt = ('Joint Evidence Arbitration. Stage 1: Claim Verification ONLY. Use only original evidence. '
              'Identify the explicit entity, requested relation, qualifiers, and required ANSWER TYPE. '
              'Check every Claim independently, even in a single cluster. Applicability asks whether this '
              'Claim answers this question with the required type, not merely whether it mentions the subject. '
              'Support asks whether its own cited text supports the statement. A supported statement may be '
              'inapplicable. Exclude inapplicable or unsupported Claims. Mark active only when applicable '
              'and supported; otherwise uncertain if the check cannot be decided. Do not resolve conflicts '
              'between sources in this stage. Do not use source counts, retrieval rank, weights, or memory '
              'to decide truth. Return the supplied JSON schema with checks keyed by every Claim ID.\n'
              + json.dumps(context, ensure_ascii=False))
    verified, _ = format_request(request, trace, 'claim_verification', prompt, 4096,
                                 verification_schema, {'type': 'object'})
    trace['verification_raw'] = copy.deepcopy(verified)
    verified.update(recovered=[], relations=[])
    materialize_joint(verified, claims, documents, tables)
    trace['verification'] = copy.deepcopy(verified)
    verdict_schema = obj({'verdict': enum('active', 'excluded', 'uncertain'), 'reason': STRING})
    arbitration_schema = obj({'verdicts': obj({c['id']: verdict_schema for c in claims}),
                              'relations': schema['properties']['relations']})
    prompt = ('Joint Evidence Arbitration. Stage 2: Conflict Arbitration ONLY. Use the original evidence '
              'and the completed verification below. Preserve applicability and support checks; do not '
              'restore excluded or unverified Claims. Compare equivalent answers, legitimate coexistence '
              'under explicit source-supported scopes, and contradictory facts in the SAME scope. '
              'Never invent a scope to reconcile differences. Never decide truth from counts, rank, '
              'weights, or memory. Exclude a supported applicable Claim only with a concrete evidence-based '
              'conflict resolution. If no reliable resolution exists, keep both sides uncertain and mark '
              'contradiction unresolved. Report ALL contradictions with original sentence IDs only; '
              'the program derives sources. Do not invent references or relations. For FaithEval '
              'inconsistent, report context conflicts regardless of plausibility. No recovery. Return '
              'the supplied schema, including a verdict for EVERY initial Claim.\n'
              + json.dumps({**context, 'verification': verified['checks'],
                            'answer_clusters': trace['answer_clusters']}, ensure_ascii=False))
    arbitration, _ = format_request(request, trace, 'conflict_arbitration', prompt, 4096,
                                    arbitration_schema, {'type': 'object'})
    trace['conflict_arbitration_raw'] = copy.deepcopy(arbitration)
    rejected = []
    verdicts = arbitration.get('verdicts', {})
    if not isinstance(verdicts, dict):
        rejected.append({'component': 'verdicts', 'item': verdicts, 'reason': 'Expected Claim-keyed object'})
        verdicts = {}
    checks = {}
    for check in verified['checks']:
        cid = check['claim_id']
        state = {k: v for k, v in check.items() if k != 'claim_id'}
        try:
            item = verdicts.get(cid)
            validate(item, verdict_schema)
            if not item['reason'].strip():
                raise ValueError('Empty arbitration reason')
            if item['verdict'] == 'active' and check['verdict'] != 'active':
                raise ValueError('Cannot promote an unverified/uncertain/excluded Claim')
            if check['verdict'] == 'excluded' and item['verdict'] != 'excluded':
                raise ValueError('Cannot reinstate a verification exclusion')
            state.update(item)
        except (ValidationError, ValueError) as error:
            rejected.append({'component': 'verdict', 'item': {cid: verdicts.get(cid)},
                             'reason': error.message if isinstance(error, ValidationError) else str(error)})
            if state['verdict'] != 'excluded':
                state.update(verdict='uncertain', reason='Missing/invalid arbitration verdict; not verified')
        checks[cid] = state
    for cid in verdicts.keys() - checks.keys():
        rejected.append({'component': 'verdict', 'item': {cid: verdicts[cid]}, 'reason': 'Unknown Claim ID'})
    data = {k: verified.get(k, '') for k in ('question_constraints', 'answer_type')}
    data.update(checks=checks, recovered=[])
    if 'relations' in arbitration:
        data['relations'] = arbitration['relations']
    materialize_joint(data, claims, documents, tables)
    data['component_audit']['rejected'].extend(verified['component_audit']['rejected'] + rejected)
    data['component_audit']['missing_checks'] = verified['component_audit']['missing_checks']
    data['component_audit']['accepted_checks'] = verified['component_audit']['accepted_checks']
    return data, []
