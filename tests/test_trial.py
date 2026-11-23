import random
import tempfile
import unittest
from pathlib import Path
import torch
from mengmiao import trial


class TrialTests(unittest.TestCase):
    def test_weighted_gradient_accumulation_matches_effective_batch(self):
        logits=torch.randn(3,4,5,requires_grad=True)
        labels=torch.tensor([[1,2,-100,4],[3,1,0,-100],[0,4,2,1]])
        weights=torch.tensor([[8.,1.,0.,1.],[1.,8.,1.,0.],[8.,8.,1.,1.]])
        full=trial.weighted_ce(logits,labels,weights)
        grad=torch.autograd.grad(full,logits)[0]
        split=sum(trial.weighted_ce(logits[i:i+1],labels[i:i+1],weights[i:i+1])*weights[i:i+1].sum()/weights.sum() for i in range(3))
        split_grad=torch.autograd.grad(split,logits)[0]
        self.assertTrue(torch.allclose(grad,split_grad,atol=1e-7))

    def test_entity_weights_shift_with_labels_and_ignore_context(self):
        from mengmiao.tokenizer import load_tokenizer
        from mengmiao.data import SFTDataset, special_ids
        tok=load_tokenizer('data/tokenizer/char16k.json');sid=special_ids(tok)
        rows=[{'messages':[{'role':'user','content':'猫的名字是小白'},
                           {'role':'assistant','content':'小白喵。'}], 'answer_entity':'小白'}]
        ds=SFTDataset([r['messages'] for r in rows],tok,sid,None,512)
        trial.mask_to_last_answer(ds.items,sid['<|assistant|>'])
        weights=trial.build_entity_weights(ds,rows,tok,sid,8.0)
        x,y,w=trial.collate_weighted(ds.items,[0],weights)
        targets=y[0][w[0]>1].tolist()
        self.assertEqual(targets,tok.encode('小白',add_special_tokens=False).ids)
        self.assertTrue(torch.all(w[y==-100]==0))

    def test_anchor_kl_uses_only_mask_and_teacher_is_detached(self):
        student=torch.tensor([[[1.,2.],[3.,1.]]],requires_grad=True)
        teacher=torch.tensor([[[2.,1.],[0.,5.]]],requires_grad=True)
        loss=trial.anchor_kl(student,teacher,torch.tensor([[True,False]]))
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertTrue(torch.equal(student.grad[0,1],torch.zeros(2)))
        self.assertGreater(loss.item(),0)

    def test_leakage_checks_context_not_shared_short_question(self):
        cases=[{'history':[['user','我的猫叫团子'],['assistant','知道了'],['user','叫什么？']]}]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'rows.jsonl'
            import json
            def write(name):
                p.write_text(json.dumps({'messages':[
                    {'role':'user','content':f'我的猫叫{name}'},
                    {'role':'assistant','content':'知道了'},
                    {'role':'user','content':'叫什么？'},
                    {'role':'assistant','content':name}]},ensure_ascii=False)+'\n',encoding='utf-8')
            write('豆包')
            self.assertFalse(trial.find_scenario_overlaps(cases,[p]))
            write('团子')
            self.assertTrue(trial.find_scenario_overlaps(cases,[p]))

    def test_final_answer_only_masks_earlier_assistant(self):
        items = [([1, 4, 8, 6, 3, 9, 6, 4, 7, 6, 3, 5, 6, 2],
                  [-100, -100, -100, -100, -100, 9, 6, -100, -100, -100, -100, 5, 6, 2])]
        trial.mask_to_last_answer(items, assistant_id=3)
        self.assertEqual(items[0][1][5], -100)
        self.assertEqual(items[0][1][11:], [5, 6, 2])

    def test_sampler_covers_each_example_before_repeat(self):
        order, cursor, indices = trial.take_indices(list(range(5)), 0, 5, 3, random.Random(7))
        self.assertEqual(indices, [0, 1, 2])
        order, cursor, more = trial.take_indices(order, cursor, 5, 2, random.Random(7))
        self.assertEqual(set(indices + more), set(range(5)))
        self.assertEqual(cursor, 5)

    def test_collate_predicts_next_assistant_token_and_masks_padding(self):
        items = [([1, 4, 8, 9], [-100, -100, 8, 9]), ([1, 4, 7], [-100, -100, 7])]
        x, y = trial.collate(items, [0, 1])
        self.assertEqual(y.tolist(), [[-100, 8, 9, -100], [-100, 7, -100, -100]])
        self.assertEqual(x[1, -1].item(), 0)

    def test_checkpoint_keeps_optimizer_and_sampler(self):
        model = torch.nn.Linear(2, 2)
        opt = torch.optim.AdamW(model.parameters())
        model(torch.ones(1, 2)).sum().backward(); opt.step()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'last.pt'
            trial.save_checkpoint(path, model, opt, 3, 1.2, [1, 0], 1, random.Random(9), {'test': True})
            c = torch.load(path, weights_only=False)
            self.assertTrue(c['optimizer']['state'])
            self.assertTrue(torch.equal(c['model']['weight'], model.weight.detach().cpu()))
            self.assertEqual((c['step'], c['cursor'], c['order']), (3, 1, [1, 0]))
            self.assertIn('torch_rng', c)
            self.assertFalse(path.with_suffix('.pt.tmp').exists())


if __name__ == '__main__':
    unittest.main()
