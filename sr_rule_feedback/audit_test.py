"""Run with python -m unittest sr_rule_feedback.audit_test."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from .audit import durable, main_root, match, oracle, unique


class AuditTests(unittest.TestCase):
    def test_request_key_join_and_duplicate_rejection(self):
        rows = [dict(request_id=f'd{j}', J=j % 2) for j in range(8)]
        index = unique(reversed(rows), 'request_id', 8)
        self.assertEqual([index[r['request_id']] for r in rows], rows)
        with self.assertRaises(ValueError):
            unique([*rows[:-1], rows[0]], 'request_id', 8)
        with self.assertRaises(ValueError):
            unique(rows[:-1], 'request_id', 8)
        with self.assertRaises(ValueError):
            match(dict(group_seed=5), dict(group_seed=4), 'g0')

    def test_interrupted_attempt_still_has_to_match_digest(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / 'attempt-0.jsonl'
            data = json.dumps({'key':'a'}).encode() + b'\n{"k'
            f.write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()
            self.assertEqual(list(durable(f, digest)), [dict(key='a')])
            f.write_bytes(data[:-1])
            with self.assertRaises(ValueError):
                list(durable(f, digest))

    def test_paired_not_independent_product(self):
        pairs = {(a, d): (int((d < 2) == (a == 'chart')), 0)
                 for a in ('chart', 'list') for d in range(4)}
        metrics = main_root(pairs, 'list')
        self.assertEqual((metrics['Q_pair'], metrics['Q_ind'], metrics['Q_SBA']), (0, .25, 0))
        self.assertEqual((metrics['N01'], metrics['N10']), (2, 2))
        del pairs['chart', 2]
        with self.assertRaises(ValueError):
            main_root(pairs, 'list')

    def test_authorized_tie_and_binding_oracles(self):
        world = dict(categories=['a', 'b', 'c'], series=dict(Alpha=[6, 6, 8], Beta=[5, 6, 10]))
        task = dict(root_id='root', world=world, boundary=['a','b'],
                    query=dict(k=2, direction='largest', aggregate='mean'))
        case = dict(task_name='A_TIES', task=task, authority='list', audit=dict(list_order=['b','c','a']),
                    gold=dict(selected=['c','b'], bindings={'c':'10','b':'6'}, answer='8'))
        self.assertEqual(oracle(case)['chart'], {'c':10, 'a':5})
        with self.assertRaises(ValueError):
            oracle(dict(case, authority='chart'))
        report = dict(task_name='B_VALUES', authority='report', gold=case['gold'],
                      task=dict(root_id='root', world=world, authority='report',
                                report_beta=dict(a=7,b=6,c=10), query=dict(selected_categories=['b','c'],
                                                                           aggregate='mean')))
        self.assertEqual(oracle(report)['report'], {'b':6, 'c':10})
        # An equal numerical answer cannot substitute for a matching vector.
        report['task']['report_beta'].update(b=5,c=11)
        with self.assertRaises(ValueError):
            oracle(report)


if __name__ == '__main__':
    unittest.main()
