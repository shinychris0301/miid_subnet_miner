"""Exercise the deployed budget branch without importing/loading the miner."""
import ast
import copy
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).parent
MINER_ROOT = ROOT.parents[1] / "neurons"
BASELINE = MINER_ROOT / "miner.py.bak_pe_edit_recovery_20261001"
DEPLOYED = MINER_ROOT / "miner.py"


def compile_budget(filename):
    tree = ast.parse((ROOT / filename).read_text())
    helpers = [n for n in tree.body if isinstance(n, ast.FunctionDef)
               and n.name == '_pe_needs_edit_recovery']
    branches = [n for n in ast.walk(tree) if isinstance(n, ast.If)
                and ast.unparse(n.test) == 'retry_no > slot_budget']
    assert len(branches) == 1
    # Compile the exact miner branch in a small loop with inert logging/QA.
    runner = ast.parse('''
def run(candidates, var_type="pose_edit+expression_edit", slot_budget=1,
        max_retries=4, waiters=0, remaining_s=1200):
    self = SimpleNamespace(_gpu_waiter_count=lambda: waiters)
    slot = 4
    attempts = []
    for retry_no in range(1, max_retries + 1):
        pass
        if remaining_s < 120:
            break
        attempts.append(retry_no)
    return attempts
''').body[0]
    runner.body[3].body[0] = copy.deepcopy(branches[0])
    mod = ast.fix_missing_locations(ast.Module(body=helpers + [runner], type_ignores=[]))
    ns = dict(math=math, SimpleNamespace=SimpleNamespace,
              LAST_RESORT_ADAFACE_MIN=.60,
              bt=SimpleNamespace(logging=SimpleNamespace(info=lambda *a: None)),
              is_pose_expression_combo=lambda vt: set(vt.split('+')) == {'pose_edit', 'expression_edit'},
              _required_qa_ok=lambda ev, vt: ev.get('required_qa', True))
    exec(compile(mod, str(ROOT / filename), 'exec'), ns)
    return ns['run'], ns.get('_pe_needs_edit_recovery')


OLD, _ = compile_budget(BASELINE)
NEW, NEEDS = compile_budget(DEPLOYED)


def candidate(pose=.05, expression=.5, identity=.70, **extra):
    return dict(score=identity, geom={'detector_ok': True},
                component_edits={'pose_edit': {'score': pose, 'floor': .14},
                                 'expression_edit': {'score': expression, 'floor': .40}}, **extra)


class BudgetTests(unittest.TestCase):
    def test_every_other_guard_and_behavior_is_unchanged(self):
        baseline = ast.parse(BASELINE.read_text())
        staged = ast.parse(DEPLOYED.read_text())
        staged.body = [n for n in staged.body if not (
            isinstance(n, ast.FunctionDef) and n.name == '_pe_needs_edit_recovery')]
        old_branch = next(n for n in ast.walk(baseline) if isinstance(n, ast.If)
                          and ast.unparse(n.test) == 'retry_no > slot_budget')
        class RestoreBranch(ast.NodeTransformer):
            def visit_If(self, node):
                if ast.unparse(node.test) == 'retry_no > slot_budget':
                    return copy.deepcopy(old_branch)
                return self.generic_visit(node)
        restored = RestoreBranch().visit(staged)
        self.assertEqual(ast.dump(restored), ast.dump(baseline))

    def test_real_failure_retains_one_extra_attempt(self):
        c = [candidate(pose=.035, expression=.4143, identity=.6238)]
        self.assertEqual(OLD(c), [1])
        self.assertEqual(NEW(c), [1, 2])

    def test_visible_candidate_stops_at_current_budget(self):
        self.assertEqual(NEW([candidate(pose=.2)]), [1])

    def test_components_must_pass_on_the_same_candidate(self):
        c = [candidate(pose=.05, expression=.5), candidate(pose=.2, expression=.1)]
        self.assertEqual(NEW(c), [1, 2])

    def test_low_identity_recovery_is_unchanged(self):
        c = [candidate(identity=.59)]
        self.assertEqual(NEW(c), OLD(c))
        self.assertEqual(NEW(c), [1, 2, 3, 4])

    def test_identity_safe_joint_candidate_stops_even_with_other_rejects(self):
        c = [candidate(pose=.3), candidate(identity=.55)]
        self.assertEqual(NEW(c), [1])

    def test_no_extra_attempt_for_queued_requests(self):
        for waiters in (1, 2, 4):
            self.assertEqual(NEW([candidate()], waiters=waiters), [1])

    def test_other_variation_types_are_unchanged(self):
        for vt in ('background_in', 'background_out', 'background_edit',
                   'lighting_edit+expression_edit', 'lighting_edit+pose_edit'):
            self.assertEqual(NEW([candidate()], var_type=vt), OLD([candidate()], var_type=vt))

    def test_only_one_attempt_beyond_any_budget(self):
        self.assertEqual(NEW([candidate()], slot_budget=2), [1, 2, 3])
        self.assertEqual(NEW([candidate()], slot_budget=4), [1, 2, 3, 4])

    def test_invalid_component_metrics_do_not_count_as_visible(self):
        for value in (float('nan'), float('inf'), None, 'bad'):
            c = candidate(pose=value)
            self.assertTrue(NEEDS([c]))
        c = candidate(pose=.3)
        c['component_edits']['pose_edit']['floor'] = 0
        self.assertTrue(NEEDS([c]))
        self.assertTrue(NEEDS([{'component_edits': {}}]))

    def test_detector_and_required_qa_failures_keep_existing_rescue(self):
        c = candidate(required_qa=False)
        self.assertEqual(NEW([c]), OLD([c]))
        c = candidate()
        c['geom']['detector_ok'] = False
        self.assertEqual(NEW([c]), OLD([c]))

    def test_below_120_seconds_cannot_start_an_attempt(self):
        self.assertEqual(NEW([candidate()], remaining_s=119), [])

    def test_candidates_are_preserved_for_existing_fallback(self):
        c = [candidate()]
        before = copy.deepcopy(c)
        NEW(c)
        self.assertEqual(c, before)


if __name__ == '__main__':
    unittest.main(verbosity=2)
