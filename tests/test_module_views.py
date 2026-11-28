import copy
import json
import tempfile
import unittest
from pathlib import Path

from tools import render_module_views as views


class ModuleViewsTests(unittest.TestCase):
    def test_empty(self):
        result = views.build([], [], [])
        self.assertEqual(result['nodes'], [])
        self.assertEqual(result['aggregate_edges'], [])

    def test_versions_unknown_dangling_and_aggregation(self):
        spec = [('spec.json', {'records': [{'module_id': 'assembly', 'operations': [{'operation_id': 'go', 'dependencies': [{'module_id': 'missing', 'resolved_operation_ids': ['x']}]}]}]})]
        catalogs = [('cat.json', {'implementations': [{'module_id': 'stage.new', 'implementation_id': 'a', 'version': '1'}, {'module_id': 'stage.new', 'implementation_id': 'a', 'version': '2'}]})]
        profiles = [('profile.json', {'modules': {'assembly': {'operations': {'go': {'calls': ['stage.new/run']}}}}})]
        before = copy.deepcopy((spec, catalogs, profiles))
        result = views.build(spec, catalogs, profiles, ['assembly', 'removed'])
        self.assertEqual(before, (spec, catalogs, profiles))
        self.assertEqual(result['baseline_missing'], ['removed'])
        self.assertEqual(result['new_ids'], ['stage.new'])
        n = next(n for n in result['nodes'] if n['id'] == 'stage.new')
        self.assertEqual(n['layer'], 'unknown')
        self.assertEqual([i['version'] for i in n['implementations']], ['1', '2'])
        self.assertEqual(sum(bool(e['dangling']) for e in result['edges']), 1)
        indices = [i for group in result['aggregate_edges'] for i in group['edge_indexes']]
        self.assertEqual(sorted(indices), list(range(len(result['edges']))))
        self.assertEqual(result, views.build(list(reversed(spec)), list(reversed(catalogs)), list(reversed(profiles)), ['removed', 'assembly']))

    def test_real_generation_deterministic_and_inputs_unchanged(self):
        root = views.ROOT
        if not (root / 'ledger/module-specs/modules.json').is_file() or not (root / 'runs/experiments/SIMPLIFY-PROBE-001').is_dir():
            self.skipTest('process ledger/probe archive excluded in portable release')
        sources = [root / 'ledger/module-specs/modules.json', root / 'ledger/module-specs/phase4b-retirement-ledger.json'] + list((root / 'module-registry').glob('*/catalog*.json')) + list((root / 'module-registry').glob('*/contracts*.json')) + list((root / 'runs/experiments/SIMPLIFY-PROBE-001').glob('*/coverage.json'))
        before = {p: p.read_bytes() for p in sources}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            result = views.generate(root, out)
            first = [(out / name).read_bytes() for name in ('views.json', 'views.md')]
            views.generate(root, out)
            self.assertEqual(first, [(out / name).read_bytes() for name in ('views.json', 'views.md')])
            self.assertEqual(result['baseline_missing'], [])
            self.assertGreaterEqual(result['counts']['nodes'] + len(result.get('retired_baseline_ids', [])), 173)
            self.assertEqual(json.loads(first[0]), result)
        self.assertEqual(before, {p: p.read_bytes() for p in sources})

if __name__ == '__main__': unittest.main()
