"""Check slot-specific packing and the frozen scheduler's actual claim path."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from sr_rule_mechanism.runtime import queue
from sr_rule_speed.activation import ServerLane


def row(job, n):
    return (dict(id=job,gpus=n),queue.key(job),set())


class ServerLaneTest(unittest.TestCase):
    def test_real_lock_and_dependency_checks_do_not_reserve_or_starve_another_slot(self):
        long=row('evaluate/A/b0/r0/START/00',1)
        short=row('evaluate/A/b1/r1/X/08',1)
        two=row('train/A/b1/r1/X/02',2)
        two[2].add('prior')
        active={long[1]:(None,None,['0'],long[0],1)}
        with TemporaryDirectory() as t:
            q=Path(t)
            def choices(done, failed=()):
                return ServerLane([long,short,two]).choices(q,set(done),set(failed),active,['1'])
            self.assertEqual(choices([]),[two,short,long])
            with queue.take_lock(q/'locks'/two[1]):
                self.assertEqual(choices(['prior']),[two,short,long])
            self.assertEqual(choices(['prior']),[short])
            # The lock test never retains a two-card task on a half-free node.
            with queue.take_lock(q/'locks'/two[1]):
                pass
            active={short[1]:(None,None,['1'],short[0],1)}
            self.assertEqual(choices(['prior']),[])
            self.assertEqual(choices(['prior',two[1]]),[two,short,long])
            self.assertEqual(choices(['prior'],[two[1]]),[two,short,long])

    def test_only_project_slot_one_overrides_dispatch_order(self):
        for suffix,first in [('1','train/first'),('0','evaluate/left'),('extra-0','evaluate/left')]:
            with self.subTest(slot=suffix),TemporaryDirectory() as t:
                root=Path(t).resolve()
                entries=[]
                for i,(job,n) in enumerate([('evaluate/left',1),('evaluate/right',1),('train/first',2)]):
                    path=root/f'{i}.json'
                    script=("import json,os,pathlib,sys,time; "
                            "pathlib.Path(sys.argv[1]).write_text(json.dumps(dict("
                            "ok=True,started=time.monotonic(),cards=os.environ['CUDA_VISIBLE_DEVICES'])))")
                    entries.append(dict(id=job,deps=[],gpus=n,receipt=str(path),
                                argv=[sys.executable,'-c',script,str(path)]))
                queue.write_json(root/'queue/plan.json',entries)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='6,7',SLURM_JOB_ID='123',
                         SLURM_JOB_NAME='lhan-srrm-'+queue.key(str(root))[:10]+'-'+suffix)
                proc=subprocess.run([sys.executable,'-m','sr_rule_mechanism.runtime.queue','drain',
                                    '--run',str(root)],env=env,timeout=20)
                self.assertEqual(proc.returncode,0)
                out=[json.loads(Path(r['receipt']).read_text()) for r in entries]
                for result,count in zip(out,[1,1,2]):
                    self.assertEqual(len(result['cards'].split(',')),count)
                times=[v['started'] for v in out]
                if first=='train/first':
                    self.assertLess(times[2],min(times[:2]))
                else:
                    self.assertGreater(times[2],max(times[:2]))
                self.assertEqual(len(list((root/'queue/done').iterdir())),3)


if __name__=='__main__':
    unittest.main()
