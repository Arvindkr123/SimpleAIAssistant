import unittest

from query_classifier import is_company_query


class QueryClassifierTests(unittest.TestCase):
    def test_personal_statements_go_to_general_chat(self):
        self.assertFalse(is_company_query("my name is arvind"))
        self.assertFalse(is_company_query("my name is arvind kumar"))
        self.assertFalse(is_company_query("what is your name"))

    def test_identity_words_do_not_match_substrings(self):
        self.assertFalse(is_company_query("I am a software developer"))
        self.assertFalse(is_company_query("I am Zorvex Technologies"))

    def test_company_questions_use_knowledge_base(self):
        self.assertTrue(is_company_query("How much maternity leave is available?"))
        self.assertTrue(is_company_query("What are the HR working hours?"))
        self.assertTrue(is_company_query("What is the travel expense policy?"))


if __name__ == "__main__":
    unittest.main()
