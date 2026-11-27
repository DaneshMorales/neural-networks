"""Site lineage reconstruction: exact restart parents and explicit scout display slots."""
from copy import deepcopy
import unittest

import torch

from optimizer.bee_lineage import trace_site_lineages


def state(epoch, ids, scores, *, event='update', links=(), candidates=(), values=(), version=0, p=.1):
    return dict(epoch=epoch, event=event, objective_version=version, p=p,
                site_ids=torch.tensor(ids, dtype=torch.int64),
                site_objectives=torch.tensor(scores, dtype=torch.float64),
                candidate_site_ids=torch.tensor(candidates, dtype=torch.int64),
                candidate_objectives=torch.tensor(values, dtype=torch.float64),
                restart_links=list(links))


class SiteLineageTests(unittest.TestCase):
    def test_empty_history_keeps_initial_roots(self):
        history = trace_site_lineages([], [1, 0])
        self.assertEqual(history.roots, [0, 1])
        self.assertEqual(history.members, {0: [0], 1: [1]})
        self.assertEqual(history.events, [])

    def test_ci_rank_changes_do_not_reassign_lineages(self):
        records = [state(0, [0, 1], [.4, .3], event='initial'),
                   state(1, [1, 0], [.8, .5])]
        history = trace_site_lineages(records, [0, 1])
        self.assertEqual(history.current_site, {0: 0, 1: 1})
        self.assertEqual(history.members, {0: [0], 1: [1]})
        self.assertEqual(history.events, [])

    def test_restart_child_inherits_its_actual_parent_root(self):
        records = [state(0, [0, 1], [.4, .3], event='initial'),
                   state(1, [2, 1], [.5, .3], links=[dict(old_site_id=0, new_site_id=2, new_ci=.5)]),
                   state(2, [3, 1], [.6, .3], links=[dict(old_site_id=2, new_site_id=3, new_ci=.6)])]
        history = trace_site_lineages(records, [0, 1])
        self.assertEqual(history.members, {0: [0, 2, 3], 1: [1]})
        self.assertEqual(history.root_for_site[3], 0)
        self.assertEqual(history.current_site, {0: 3, 1: 1})
        self.assertEqual([e['kind'] for e in history.events], ['restart', 'restart'])
        self.assertTrue(all(e['relationship'] == 'restart_parent' for e in history.events))

    def test_scout_fills_a_vacant_display_slot_without_claiming_search_ancestry(self):
        records = [state(0, [0, 1], [.4, .3], event='initial'),
                   state(1, [2, 1], [.8, .3], candidates=[0, 2], values=[.6, .8])]
        history = trace_site_lineages(records, [0, 1])
        self.assertEqual(history.members, {0: [0, 2], 1: [1]})
        event = history.events[0]
        self.assertEqual((event['old_site_id'], event['new_site_id']), (0, 2))
        self.assertEqual(event['old_ci'], .6)  # Include the displaced site's final local winner.
        self.assertEqual(event['kind'], 'scout_replacement')
        self.assertEqual(event['relationship'], 'display_slot')

    def test_restart_immediately_displaced_by_scout_logs_both_transitions(self):
        records = [state(0, [0], [.4], event='initial'),
                   state(1, [2], [.8], links=[dict(old_site_id=0, new_site_id=1, new_ci=.2)])]
        history = trace_site_lineages(records, [0])
        self.assertEqual(history.members, {0: [0, 1, 2]})
        self.assertEqual([e['kind'] for e in history.events], ['restart', 'scout_replacement'])
        self.assertEqual([e['retained'] for e in history.events], [False, True])
        self.assertEqual(history.events[1]['old_ci'], .2)
        self.assertEqual(history.current_site, {0: 2})

    def test_multiple_scout_arrivals_have_deterministic_vacant_slot_assignment(self):
        records = [state(0, [0, 1], [.4, .3], event='initial'), state(1, [3, 2], [.9, .8])]
        history = trace_site_lineages(records, [0, 1])
        self.assertEqual(history.members, {0: [0, 2], 1: [1, 3]})
        self.assertTrue(all(e['kind'] == 'scout_replacement' for e in history.events))

    def test_objective_refresh_changes_scores_without_creating_replacements(self):
        records = [state(0, [0, 1], [.4, .3], event='initial'),
                   state(0, [1, 0], [.6, .2], event='refresh', version=1, p=.2)]
        history = trace_site_lineages(records, [0, 1])
        self.assertEqual(history.members, {0: [0], 1: [1]})
        self.assertEqual(history.events, [])

    def test_does_not_modify_input_and_rejects_inconsistent_history(self):
        records = [state(0, [0], [.4], event='initial'), state(1, [1], [.5])]
        before = deepcopy(records)
        trace_site_lineages(records, [0])
        for left, right in zip(records, before):
            for key in left:
                if isinstance(left[key], torch.Tensor):
                    torch.testing.assert_close(left[key], right[key])
                else:
                    self.assertEqual(left[key], right[key])
        with self.assertRaises(ValueError):
            trace_site_lineages([state(0, [5], [.4], event='initial')], [0])
        bad = [state(0, [0], [.4], event='initial'),
               state(1, [1], [.5], links=[dict(old_site_id=9, new_site_id=1, new_ci=.5)])]
        with self.assertRaises(ValueError):
            trace_site_lineages(bad, [0])


if __name__ == '__main__':
    unittest.main()
