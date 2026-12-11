"""Contract tests; backend numerical checks are provided by smoke.json."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
import blocks

class Contracts(unittest.TestCase):
    def test_catalog(self):
        rows=blocks.catalog()
        self.assertEqual(len(rows),18)
        self.assertEqual(len({r['id'] for r in rows}),18)
        self.assertEqual(sum(r['category']!='synthetic_extra' for r in rows),9)
        self.assertEqual(sum(r['category']!='model_shape' for r in rows),14)
        self.assertEqual(sum(r['category']=='synthetic_extra' for r in rows),9)
        b2=next(r for r in rows if r['id']=='model_b2_n2')
        self.assertEqual(b2['channel_sequence'],[64,128,128])
        self.assertEqual(len(b2['model_associations']),3)
        self.assertTrue(all(not r['model_associations'] for r in rows if r['category'].startswith('fake')))
        self.assertEqual({r['height'] for r in rows},{448,224,112,56})

    def test_channel_and_filter_semantics(self):
        x=np.stack([np.ones((2,4)),np.full((2,4),3)]).astype(np.float16)
        w=np.zeros((3,2,3,3),np.float16)
        w[0,0,1,1]=2;w[0,1,1,1]=1
        w[1,0,1,1]=-2;w[2,1,1,1]=2
        stages,out=blocks.reference(x,[w])
        np.testing.assert_array_equal(stages[0],np.stack([np.full((2,4),5),np.zeros((2,4)),np.full((2,4),6)]))
        self.assertEqual(out.shape,(3,1,2))
        bad=out.copy();bad[0,0,0]+=1
        self.assertFalse(blocks.validate([stages[0],bad],[stages[0],out],.003,.02)['passed'])

    def test_dataset_mismatch_rejected(self):
        case=dict(id='tiny',height=2,width=4,channel_sequence=[2,3])
        with tempfile.TemporaryDirectory() as d:
            a=blocks.dataset(case,Path(d))
            self.assertEqual(a[-1],blocks.dataset(case,Path(d))[-1])
            with self.assertRaises(AssertionError):
                blocks.dataset(dict(case,channel_sequence=[2,4]),Path(d))

if __name__=='__main__':unittest.main()
