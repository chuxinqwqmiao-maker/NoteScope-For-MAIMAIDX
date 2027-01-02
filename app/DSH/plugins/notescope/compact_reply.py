# SPDX-License-Identifier: MIT
"""Project successful /ns test replies for MCP only. Never edit the job or its snapshot."""
import os
import re


def _networks(result):
    """Replace only a homogeneous manifest of network hashes with its named inventory."""
    models = result.get('temporal_models')
    provider = result.get('provider')
    if (not isinstance(models, dict) or len(models) < 2
            or not isinstance(provider, str) or not provider or result.get('provider_warning')
            or 'temporal_model_names' in result):
        return result
    for entry in models.values():
        if (not isinstance(entry, dict) or entry.keys() != {'provider', 'sha256'}
                or entry['provider'] != provider or not isinstance(entry['sha256'], str)
                or not re.fullmatch('[0-9a-fA-F]{64}', entry['sha256'])):
            return result
    brief = dict(result, temporal_model_names=list(models))
    del brief['temporal_models']
    return brief


def _review(result):
    brief = _networks(result)
    # The canonical top-level reports include all warnings, counts and rejected evidence.
    sampling = result.get('sampling')
    if isinstance(sampling, dict):
        repeated = {k for k in ('r8', 'r16')
                    if isinstance(result.get(k), dict) and result[k] == sampling.get(k)}
        if repeated:
            brief = dict(brief, sampling={k: v for k, v in sampling.items() if k not in repeated})
    return brief


def _usage(result):
    # Keep the totals, meter status, timings, stage names and actual values, including zero.
    # Only wholly unavailable rows have an identical block of null token counters.
    from usage_stages import FIELDS
    usage = result.get('usage')
    if (not isinstance(usage, dict) or usage.get('status') != 'unavailable'
            or not usage.get('meter_note') or not isinstance(usage.get('stages'), list)):
        return result
    def row(item):
        if (isinstance(item, dict) and item.get('status') == 'unavailable'
                and all(k in item and item[k] is None for k in FIELDS)):
            return {k: v for k, v in item.items() if k not in FIELDS}
        return item
    return dict(result, usage=dict(usage, stages=[row(i) for i in usage['stages']]))


def for_rpc(params, result):
    """Optional formatting must not turn a completed job into a retryable tool error."""
    try:
        return _compact(params, result)
    except Exception:
        # Only the read-only projection is optional. The handler runs outside this guard.
        return result


def _compact(params, result):
    """Complete responses remain available per request, per server or via direct dispatch."""
    meta = params.get('_meta')
    if ((isinstance(meta, dict) and meta.get('notescope/fullReply') is True)
            or os.environ.get('NOTESCOPE_FULL_REPLY') == '1'
            or not isinstance(result, dict) or result.get('stopped') or result.get('error')
            or result.get('code') or result.get('warning')):
        return result
    name = params.get('name')
    if name == 'notescope_ready':
        profile = result.get('model_profile')
        if (result.get('ready') is True and result.get('test_id') and isinstance(profile, dict)
                and profile.get('matches_public') is True):
            return _networks(result)
    elif name == 'notescope_chart':
        args = result.get('test_args')
        if isinstance(args, dict) and args.get('sync_id') and result.get('events') == 0:
            from core import statistics
            if result.get('statistics') == statistics([]):
                # Pre-judgement counts are in counts/total. No actual grades exist yet.
                return {k: v for k, v in result.items() if k != 'statistics'}
    elif name in ('notescope_test', 'notescope_pending'):
        if (result.get('mode') == 'test' and result.get('review_id')
                and result.get('state') in ('pending_review', 'done')):
            return _usage(_review(result))
    elif name in ('notescope_render', 'notescope_status'):
        review = result.get('model_review')
        if (result.get('state') == 'done' and isinstance(review, dict)
                and review.get('mode') == 'test' and review.get('review_id')):
            return _usage(dict(result, model_review=_review(review)))
    return result
