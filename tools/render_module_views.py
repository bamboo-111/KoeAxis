#!/usr/bin/env python
"""Render offline declaration views; never infer runtime calls."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAYERS = ('production', 'governance', 'experiment', 'maintenance', 'unknown')
GOVERNANCE = {'assembly', 'module.registry', 'policy.module_admission', 'workflow.module_management', 'verification'}
EXPERIMENT = {'experiment.catalog', 'workflow.experiment', 'stage.synthetic', 'stage.fixed', 'verification.gold54', 'verification.seam.a'}
MAINTENANCE = {'maintenance.docs', 'maintenance.ledger'}
# Explicitly reviewed probe IDs; new IDs default to unknown except test.*.
PRODUCTION_IDS = set('assets.catalog config.manager config.resolve.ci config.resolve.ci_settings config.resolve.cli config.resolve.defaults config.resolve.llm_endpoints config.resolve.preset config.resolve.web config.source.ci_settings config.source.defaults config.source.environment config.source.preset context.program control.branch control.loop control.parallel control.retry control.sequence credentials distribution entry.ci entry.cli entry.tools entry.web_api glossary method.alignment method.asr_batch method.asr_context method.audio method.clip_planning method.edit_application method.program_memory method.speaker method.subtitle_layout method.subtitle_split method.translation observe policy.execution policy.recovery policy.resources policy.source program.japanese_generic program.togeradi prompt.audio_review prompt.clips prompt.correct prompt.loader prompt.render prompt.split_merge prompt.text_review prompt.translate provider.aligner provider.asr provider.audio_llm provider.mfa provider.speaker provider.text_llm quality resource.execution resource.models review.drafts rules.general service.access service.ci service.jobs stage.align stage.audio_review stage.correct stage.export stage.normalize stage.prepare stage.program_memory stage.proofread_realign stage.split stage.text_review stage.transcribe stage.translate stage.speaker stage.text_proofread state.cache state.stage storage.artifacts storage.ci storage.workspace transport.llm ui.file_picker ui.web workflow.batch workflow.ci workflow.clips workflow.pipeline workflow.recovery workflow.review workflow.single_stage workflow.handoff workspace.operations'.split())
def layer(mid):
    if mid in GOVERNANCE: return 'governance'
    if mid in EXPERIMENT or mid.startswith('test.'): return 'experiment'
    if mid in MAINTENANCE: return 'maintenance'
    if mid in PRODUCTION_IDS: return 'production'
    return 'unknown'

def build(spec, catalogs, profiles, baseline=(), retired_baseline=()):
    nodes = {}
    def node(mid):
        return nodes.setdefault(mid, {'id': mid, 'layer': layer(mid), 'spec_sources': [], 'implementations': []})
    edges = []
    for path, data in sorted(spec):
        for record in data.get('records', []):
            mid = record['module_id']; node(mid)['spec_sources'].append(path)
            for op in record.get('operations', []):
                for dep in op.get('dependencies', []):
                    if isinstance(dep, dict) and dep.get('module_id'):
                        edges.append({'from': mid, 'to': dep['module_id'], 'operation': op['operation_id'], 'target_operations': dep.get('resolved_operation_ids', []), 'kind': 'spec_dependency', 'source': path})
    for path, data in sorted(catalogs):
        for item in data.get('implementations', []):
            node(item['module_id'])['implementations'].append({'catalog': path, 'implementation_id': item.get('implementation_id'), 'version': item.get('version'), 'source': item.get('source'), 'content_digest': item.get('content_digest'), 'admission': item.get('admission'), 'profile': data.get('profile')})
    for path, data in sorted(profiles):
        for mid, module in sorted(data.get('modules', {}).items()):
            for op, declaration in sorted(module.get('operations', {}).items()):
                for call in declaration.get('calls', []):
                    if isinstance(call, str) and '/' in call:
                        target, target_op = call.split('/', 1)
                        edges.append({'from': mid, 'to': target, 'operation': op, 'target_operations': [target_op], 'kind': 'profile_call_declaration', 'source': path})
    for n in nodes.values():
        n['spec_sources'] = sorted(set(n['spec_sources']))
        n['implementations'].sort(key=lambda x: json.dumps(x, sort_keys=True))
        n['status'] = 'declared_and_cataloged' if n['spec_sources'] and n['implementations'] else ('declared_no_catalog' if n['spec_sources'] else 'catalog_only')
    edges.sort(key=lambda x: json.dumps(x, sort_keys=True, ensure_ascii=False))
    groups = defaultdict(list)
    for i, edge in enumerate(edges):
        edge['dangling'] = [x for x in ('from', 'to') if edge[x] not in nodes]
        a = nodes[edge['from']]['layer'] if edge['from'] in nodes else 'unresolved'
        b = nodes[edge['to']]['layer'] if edge['to'] in nodes else 'unresolved'
        groups[(a, b)].append(i)
    ids = set(nodes); baseline = set(baseline)
    retired_set = set(retired_baseline) & (baseline - ids)
    return {'schema': 'module-layered-views-v1', 'nodes': [nodes[k] for k in sorted(nodes)], 'edges': edges,
            'aggregate_edges': [{'from_layer': a, 'to_layer': b, 'edge_indexes': indexes} for (a,b), indexes in sorted(groups.items())],
            'baseline_missing': sorted(baseline - ids - retired_set), 'retired_baseline_ids': sorted(retired_set), 'new_ids': sorted(ids - baseline),
            'counts': {'nodes': len(nodes), 'layers': {x: sum(n['layer'] == x for n in nodes.values()) for x in LAYERS}, 'declared_edges': len(edges), 'cross_layer_declared_edges': sum(len(v) for (a,b),v in groups.items() if a != b), 'dangling_edges': sum(bool(e['dangling']) for e in edges)},
            'limitations': 'Declarations only; runtime calls, dynamic consumers, deployment and complete edge coverage unknown.'}

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def generate(root, out):
    sp = root / 'ledger/module-specs/modules.json'
    spec = read(sp)
    probe = root / 'runs/experiments/SIMPLIFY-PROBE-001'
    baseline = {item['module_id'] for p in sorted(probe.glob('*/coverage.json')) for item in read(p)['modules']}
    if len(baseline) != 173: raise ValueError(f'expected 173 probe IDs, got {len(baseline)}')
    retired_ledger = root / 'ledger/module-specs/phase4b-retirement-ledger.json'
    retired_ids = read(retired_ledger).get('retired_module_ids', []) if retired_ledger.is_file() else []
    catalogs = sorted((root / 'module-registry').glob('*/catalog*.json'))
    profiles = sorted((root / 'module-registry').glob('*/contracts*.json'))
    rel = lambda p: p.relative_to(root).as_posix()
    result = build([(rel(sp), spec)], [(rel(p), read(p)) for p in catalogs], [(rel(p), read(p)) for p in profiles], baseline, retired_ids)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'views.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    lines = ['# 离线模块分层视图', '', '静态声明，不是实际调用图；动态消费者和边完整性未知。分组不代表物理合并。', '', f"节点 {result['counts']['nodes']}；声明边 {len(result['edges'])}；跨层声明边 {result['counts']['cross_layer_declared_edges']}；悬空边 {result['counts']['dangling_edges']}。", '']
    for group in LAYERS:
        lines += [f'## {group}', '']
        for n in result['nodes']:
            if n['layer'] != group: continue
            lines.append(f"- `{n['id']}` — {n['status']}; 规范: {', '.join(n['spec_sources']) or '无'}")
            for impl in n['implementations']:
                lines.append(f"  - `{impl['implementation_id']}@{impl['version']}` catalog `{impl['catalog']}` source `{impl['source']}` digest `{impl['content_digest']}`")
        lines.append('')
    lines += ['## 声明边汇总', '', '边索引指向 views.json 的 edges，组内边不表示合并。', '']
    for e in result['aggregate_edges']:
        lines.append(f"- {e['from_layer']} → {e['to_layer']}: {len(e['edge_indexes'])}；索引 {e['edge_indexes']}")
    lines += ['', f"探针基线缺失：{result['baseline_missing']}；STD-19 已退役：{len(result['retired_baseline_ids'])}；新增 ID：{result['new_ids']}", '', 'b16s2 历史入口保留；catalog 未命中不等于 dead。节点减少不证明耦合或性能改善。', '']
    (out / 'views.md').write_text('\n'.join(lines), encoding='utf-8', newline='\n')
    return result

def main():
    p = argparse.ArgumentParser(); p.add_argument('--out-dir', required=True); args = p.parse_args()
    result = generate(ROOT, Path(args.out_dir))
    print(json.dumps(result['counts'], ensure_ascii=False)); print('baseline_missing:', result['baseline_missing']); print('new_ids:', result['new_ids'])
    if result['baseline_missing']: raise SystemExit(1)

if __name__ == '__main__': main()
