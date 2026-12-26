import json
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from services.llm import IntentError, MockLLM, QwenLLM
from services.task_manager import load_products


class IntentTests(unittest.TestCase):
    def setUp(self):
        self.catalog = load_products(Path(__file__).resolve().parents[1] / "products.json")
        self.mock = MockLLM(self.catalog)

    def test_arm_selection_distinguishes_product_position(self):
        cases = {
            "请用右边的那只机械臂拿一罐蓝色薯片": "right",
            "别用右手，用左臂拿蓝色薯片": "left",
            "拿右手边的蓝色薯片": None,
            "左臂或右臂都可以，拿蓝色薯片": None,
        }
        for text, arm in cases.items():
            with self.subTest(text=text):
                intent = self.mock.parse(text)
                self.assertEqual(intent.product_id, "chips_blue")
                self.assertEqual(intent.arm, arm)

    def test_ambiguous_arms_and_multiple_products_require_correction(self):
        cases = {
            "双手一起拿蓝色薯片": "arm_choice",
            "用左手和右手拿蓝色薯片": "arm_choice",
            "用左臂拿两罐蓝色薯片": "multiple",
        }
        for text, code in cases.items():
            with self.subTest(text=text), self.assertRaises(IntentError) as error:
                self.mock.parse(text)
            self.assertEqual(error.exception.code, code)

    def test_qwen_cannot_replace_explicit_arm_or_author_a_prompt(self):
        qwen = QwenLLM({"model": "test-qwen", "url": "http://test/v1/chat/completions",
                        "timeout_seconds": 1}, self.catalog)
        responses = iter([
            {"product_id": "chips_blue", "quantity": 1, "arm": "right"},
            {"product_id": "chips_blue", "quantity": 1, "arm": "left"},
            {"product_id": "chips_blue", "quantity": 1, "arm": "left", "prompt": "unapproved"},
        ])
        real_client = httpx.Client

        def reply(request):
            self.assertEqual(json.loads(request.content)["response_format"], {"type": "json_object"})
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(next(responses))}}]})

        with patch("services.llm.httpx.Client",
                   side_effect=lambda **kwargs: real_client(transport=httpx.MockTransport(reply), **kwargs)):
            self.assertEqual(qwen.parse("请用左臂拿蓝色薯片").arm, "left")
            self.assertIsNone(qwen.parse("给我一罐蓝色薯片").arm)
            with self.assertRaises(IntentError) as error:
                qwen.parse("用左臂拿蓝色薯片")
            self.assertEqual(error.exception.code, "invalid_model_response")
