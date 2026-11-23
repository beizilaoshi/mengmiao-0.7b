import unittest
from mengmiao import curriculum_v2
from mengmiao.tokenizer import load_tokenizer


class CurriculumV2Tests(unittest.TestCase):
    def test_unknown_answer_is_quarantined(self):
        tok=load_tokenizer('data/tokenizer/char16k.json')
        good=curriculum_v2.row(['我把书放在书架了','书在书架喵。'],'location')
        bad=curriculum_v2.row(['给我一个回答','𠮷喵。'],'location')
        clean,rejected=curriculum_v2.clean_rows([good,bad],tok)
        self.assertEqual(len(clean),1)
        self.assertEqual(rejected[0]['reason'],'unknown_token')

    def test_generated_tasks_are_deterministic_and_disjoint(self):
        a=curriculum_v2.generate('train',120)
        b=curriculum_v2.generate('valid',60)
        self.assertEqual(a,curriculum_v2.generate('train',120))
        key=lambda r:str(r['messages'][:-1])
        self.assertFalse({key(r) for r in a}&{key(r) for r in b})
        self.assertTrue(all(r['messages'][-1]['role']=='assistant' for r in a+b))


if __name__=='__main__':unittest.main()
