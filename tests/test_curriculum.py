import unittest
from mengmiao import curriculum


class CurriculumTests(unittest.TestCase):
    def test_train_dev_dialogs_and_entities_disjoint(self):
        train = curriculum.generate('train')
        dev = curriculum.generate('valid')
        key = lambda r: tuple((m['role'],m['content']) for m in r['messages'])
        self.assertFalse({key(r) for r in train} & {key(r) for r in dev})
        self.assertTrue(len(train)>1000)
        self.assertFalse(set(curriculum.VALUES['train']) & set(curriculum.VALUES['valid']))
        self.assertTrue(all(r['messages'][-1]['role']=='assistant' for r in train+dev))


if __name__=='__main__':
    unittest.main()
