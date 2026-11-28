"""Validate source evidence and documentation only; does not execute legacy business."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

from inventory_legacy import INDEXES, OUTPUT_NAMES, file_hash, git, git_names

ROOT = Path(__file__).resolve().parents[1]


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def duplicates(rows, key):
    return [value for value, count in Counter(row[key] for row in rows if key in row).items() if count > 1]


def fragment_hash(lines, start, end):
    if not (isinstance(start, int) and isinstance(end, int) and 1 <= start <= end <= len(lines)):
        raise ValueError(f'Invalid evidence range {start}-{end}; total={len(lines)}')
    return hashlib.sha256('\n'.join(lines[start-1:end]).encode()).hexdigest()


def markdown_link_errors(root):
    errors = []
    for path in root.rglob('*.md'):
        if '.git' in path.parts:
            continue
        text = path.read_text(encoding='utf-8')
        for target in re.findall(r'\[[^\]\n]*\]\(([^)\s]+)\)', text):
            if target.startswith(('http:', 'https:', 'mailto:', '#')):
                continue
            target = target.split('#', 1)[0]
            if not (path.parent / target).exists():
                errors.append(f'Broken Markdown link in {path.relative_to(root)}: {target}')
    return errors


def validate(root: Path, source: Path):
    generated = root / 'ledger/generated'
    errors = []
    for name in OUTPUT_NAMES:
        if not (generated / name).is_file():
            errors.append('Missing generated output: ' + name)
    if errors:
        return {'passed': False, 'errors': errors}
    baseline = load_json(generated / 'baseline.json')
    indexes = {name: load_jsonl(generated / (name + '.jsonl')) for name in INDEXES}
    errors.extend(baseline['errors'])
    if Path(baseline['source_root']).resolve() != source.resolve():
        errors.append('Source root differs from recorded baseline')
    if git(source, 'rev-parse', 'HEAD').decode().strip() != baseline['git_head']:
        errors.append('Legacy HEAD changed')
    if git(source, 'status', '--porcelain=v1', '-z').decode('utf-8', 'surrogateescape') != baseline['git_status_porcelain_z']:
        errors.append('Legacy Git status changed')
    current_paths = set(git_names(source, 'ls-files', '-z') + git_names(source, 'ls-files', '--others', '--exclude-standard', '-z'))
    recorded = {row['path'] for row in indexes['files']}
    if current_paths != recorded:
        errors.append(f'File coverage changed; missing={sorted(current_paths-recorded)}, stale={sorted(recorded-current_paths)}')
    file_rows = {row['path']: row for row in indexes['files']}
    hashes = {}
    texts = {}
    hash_count = 0
    for rel, row in file_rows.items():
        path = source / rel
        if row.get('sha256'):
            if not path.is_file() or path.is_symlink():
                errors.append('Missing/changed file type: ' + rel)
                continue
            hashes[rel] = file_hash(path)
            hash_count += 1
            if hashes[rel] != row['sha256']:
                errors.append('Source file hash changed: ' + rel)
        if row.get('scan_status') == 'parse_failed':
            errors.append('Unresolved parse failure: ' + rel)
        if rel.endswith('.py') and row.get('scan_status') != 'python_ast_indexed':
            errors.append('Python source was not indexed: ' + rel)

    def check_ref(ref, label):
        rel = ref['path']
        if rel not in file_rows:
            errors.append(f'{label}: reference not in file inventory: {rel}')
            return
        if ref.get('file_sha256') and ref['file_sha256'] != hashes.get(rel):
            errors.append(f'{label}: evidence file hash changed: {rel}')
        if ref.get('fragment_sha256'):
            if rel not in texts:
                texts[rel] = (source / rel).read_text(encoding='utf-8-sig').splitlines()
            try:
                actual = fragment_hash(texts[rel], ref['line'], ref['end_line'])
            except ValueError as exc:
                errors.append(f'{label}: {rel}: {exc}')
            else:
                if actual != ref['fragment_sha256']:
                    errors.append(f'{label}: fragment changed: {rel}:{ref["line"]}')

    for name, rows in indexes.items():
        if len(rows) != baseline['counts'][name]:
            errors.append(f'Index count mismatch: {name}')
        if duplicates(rows, 'id'):
            errors.append(f'Duplicate record IDs: {name}')
        for row in rows:
            check_ref(row, name)
    if duplicates(indexes['files'], 'path'):
        errors.append('Duplicate file inventory paths')
    stages = load_json(generated / 'stages.json')
    if set(stages.get('order', [])) != set(stages.get('definitions', {})):
        errors.append('Stage order and definitions disagree')
    work_fields = {x['name'] for x in indexes['workpaths']}
    for name, definition in stages['definitions'].items():
        attrs = [a for k in ('input_attrs', 'output_attrs', 'force_delete_attrs') for a in definition.get(k, [])]
        attrs += [a for group in definition.get('any_input_groups', []) for a in group]
        if set(attrs) - work_fields:
            errors.append(f'Stage {name} has unknown WorkPaths attributes: {set(attrs)-work_fields}')
    behaviors = load_json(root / 'ledger/behaviors.json')
    gaps = load_json(root / 'ledger/gaps.json')
    req_path = root / 'docs/archive/01-requirements.md'
    if not req_path.is_file():
        req_path = root / 'docs/01-requirements.md'
    req_text = req_path.read_text(encoding='utf-8')
    requirements = set(re.findall(r'REQ-\d{3}', req_text))
    if duplicates(behaviors, 'id') or duplicates(gaps, 'id'):
        errors.append('Duplicate behavior/gap ID')
    required = {'id', 'category', 'behavior', 'source_refs', 'proposed_modules', 'compatibility_risk', 'verification_plan', 'test_candidates', 'requirements', 'review_status', 'execution_status', 'migration_status'}
    behavior_md = (root / 'ledger/behaviors.md').read_text(encoding='utf-8')
    for row in behaviors:
        label = row.get('id', '<missing id>')
        if not required.issubset(row):
            errors.append(f'{label}: missing fields {required-set(row)}')
            continue
        if not row['source_refs'] or not row['proposed_modules'] or not row['verification_plan']:
            errors.append(f'{label}: missing evidence/owner/verification')
        if row['review_status'] != 'static_reviewed' or row['execution_status'] != 'not_run' or row['migration_status'] != 'not_started':
            errors.append(f'{label}: unsupported execution/migration claim in initialization ledger')
        if set(row['requirements']) - requirements:
            errors.append(f'{label}: unknown requirement IDs')
        for ref in row['source_refs']:
            check_ref(ref, label)
        for test in row['test_candidates']:
            if test not in file_rows or not (source / test).is_file():
                errors.append(f'{label}: missing test candidate {test}')
        if f'## {label} · ' not in behavior_md or row['behavior'] not in behavior_md:
            errors.append(f'{label}: Markdown view does not match JSON')
    errors.extend(markdown_link_errors(root))
    return {
        'passed': not errors, 'errors': errors,
        'source_head': baseline['git_head'],
        'files_registered': len(file_rows), 'source_hashes_checked': hash_count,
        'python_files_indexed': sum(r.get('scan_status') == 'python_ast_indexed' for r in file_rows.values()),
        'generated_records_checked': sum(len(v) for v in indexes.values()),
        'behavior_records_checked': len(behaviors),
        'open_gaps': sum(g.get('status') == 'open' for g in gaps),
        'legacy_business_tests_run': False,
        'scope': 'Evidence integrity / source preservation / document consistency only, not semantic completeness or runtime equivalence.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    args = parser.parse_args()
    try:
        result = validate(ROOT, args.source.resolve())
    except (OSError, KeyError, ValueError) as exc:
        print(json.dumps({'passed': False, 'errors': [f'{type(exc).__name__}: {exc}']}, ensure_ascii=False, indent=2))
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
