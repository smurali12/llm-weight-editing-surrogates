"""Variant declarations and executable policy for active paper ablations and tasks."""
import argparse
import os

VARIANTS = {
    'nophysics': {'prompt': 'nophysics_variant.md', 'theory': False},
    'singleshot': {'prompt': 'singleshot_variant.md'},
    'weights_only': {'allowed_tools': 'Read,Write'},
    'struct': {'prompt': 't4_structural.md', 'report_schema': 'structural'},
}

CONSUMERS = {
    'prompt': ('make_sandbox.py', '_prompt_text'),
    'theory': ('make_sandbox.py', 'build'),
    'allowed_tools': ('variant_policy.py', 'allowed_tools'),
    'report_schema': ('make_sandbox.py', 'build'),
}


def settings(variant):
    config = dict(VARIANTS.get(variant or '', {}))
    unknown = set(config) - set(CONSUMERS)
    if unknown:
        raise ValueError(f'Variant has unconsumed settings: {sorted(unknown)}')
    return config


def allowed_tools(variant, override=None):
    declared = settings(variant).get('allowed_tools')
    if declared:
        names = [name.strip() for name in declared.split(',') if name.strip()]
        if set(names) != {'Read', 'Write'}:
            raise ValueError(f'Unsupported restricted tool policy: {declared}')
        if override and set(override.split(',')) != set(names):
            raise ValueError('Environment override may not broaden a restricted variant')
        return ','.join(names)
    return override


def variant_from_id(rid):
    parts = rid.split('_')
    index = next(i for i, value in enumerate(parts) if value in ('T1', 'T2', 'T3', 'T4'))
    return '_'.join(parts[index + 3:]) or None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_id')
    args = parser.parse_args()
    value = allowed_tools(variant_from_id(args.run_id), os.environ.get('WSP_ALLOWED_TOOLS'))
    print(value or '')


if __name__ == '__main__':
    main()
