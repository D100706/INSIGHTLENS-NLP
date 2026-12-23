import unittest
from nlp_core import clean_text, summarize, entities, keywords

class CoreTests(unittest.TestCase):
    def test_clean(self):
        self.assertEqual(clean_text('Hello  <b>world</b> https://example.com'), 'Hello world')
    def test_summary(self):
        self.assertEqual(summarize('One sentence.'), 'One sentence.')
    def test_entities(self):
        self.assertIn('New Delhi', entities('A report from New Delhi.'))
    def test_keywords(self):
        self.assertEqual(keywords('robot robot and data')[0], ('robot', 2))

if __name__ == '__main__':
    unittest.main()
