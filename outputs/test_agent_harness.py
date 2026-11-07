"""Verify weight-only application and rejection before evaluating generated edits."""
import tempfile
from pathlib import Path
import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from agent_loop import checked_code,resolve_references
from evaluate_candidate import patch_model,matched_random_control,summarize


class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=[nn.Linear(2,2,bias=False),nn.Linear(2,2,bias=False)]
        for layer in self.layers:layer.weight=mx.ones((2,2))


class Tiny(nn.Module):
    def __init__(self):
        super().__init__();self.model=Body()


class HarnessTests(unittest.TestCase):
    def test_pruning_uses_best_possible_final_correct_count(self):
        rows=[dict(correct=i<8,output_tokens=10,hit_token_limit=False) for i in range(11)]
        summary=summarize(rows,12,must_beat=9)
        self.assertEqual(summary['max_possible_correct'],9)
        self.assertTrue(summary['early_rejected'])
        self.assertEqual(summary['completed'],11)
        self.assertFalse(summarize(rows[:9],12,must_beat=9)['early_rejected'])
        self.assertFalse(summarize(rows,12)['early_rejected'])
    def apply(self,model,code,budget=10):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'candidate.py';path.write_text(checked_code(code))
            return patch_model(model,path,max_changed=budget)

    def test_sparse_update_preserves_other_layers(self):
        model=Tiny()
        result=self.apply(model,"def propose(weights):\n w=weights['model.layers.1.weight'].copy()\n w[0,0]+=1\n return {'model.layers.1.weight':w}\n")
        self.assertEqual(result['weights_changed'],1)
        np.testing.assert_array_equal(np.array(model.model.layers[0].weight),np.ones((2,2)))
        np.testing.assert_array_equal(np.array(model.model.layers[1].weight),[[2,1],[1,1]])

    def test_rejected_budget_does_not_mutate_model(self):
        model=Tiny()
        with self.assertRaises(ValueError):
            self.apply(model,"def propose(weights):\n return {'model.layers.1.weight':weights['model.layers.1.weight']*2}\n",budget=1)
        np.testing.assert_array_equal(np.array(model.model.layers[1].weight),np.ones((2,2)))

    def test_original_numpy_arrays_are_read_only(self):
        model=Tiny()
        with self.assertRaises(ValueError):
            self.apply(model,"def propose(weights):\n weights['model.layers.1.weight'][0,0]=2\n return {}\n")
        np.testing.assert_array_equal(np.array(model.model.layers[1].weight),np.ones((2,2)))

    def test_nonfinite_edit_rejected(self):
        with self.assertRaises(ValueError):
            self.apply(Tiny(),"def propose(weights):\n return {'model.layers.1.weight':weights['model.layers.1.weight']*np.nan}\n")

    def test_disallowed_file_io_rejected(self):
        with self.assertRaises(ValueError):checked_code("def propose(weights):\n open('file','w')\n return {}\n")

    def test_descriptive_source_references(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'source.py').write_text('pass\n')
            self.assertEqual(resolve_references(root,['source.py:1 — inspected code']),[(root/'source.py').resolve()])
            with self.assertRaises(ValueError):resolve_references(root,['../outside.py'])

    def test_random_control_preserves_support_and_norm(self):
        from mlx.utils import tree_flatten
        model=Tiny();original=dict(tree_flatten(model.parameters()))
        self.apply(model,"def propose(weights):\n w=weights['model.layers.1.weight'].copy()\n w[0,0]+=0.2\n w[1,1]-=0.2\n return {'model.layers.1.weight':w}\n")
        target=np.array(model.model.layers[1].weight)-1
        matched_random_control(model,original,['model.layers.1.weight'])
        randomized=np.array(model.model.layers[1].weight)-1
        np.testing.assert_array_equal(target!=0,randomized!=0)
        self.assertAlmostEqual(float(np.linalg.norm(target)),float(np.linalg.norm(randomized)),places=6)
        np.testing.assert_array_equal(np.array(model.model.layers[0].weight),np.ones((2,2)))


if __name__=='__main__':unittest.main()
