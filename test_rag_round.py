"""Offline flow tests; no model downloads or GPU needed."""
import json
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.request import Request, urlopen
from http.server import ThreadingHTTPServer

import rag_round as app


class RoundTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.pipeline = app.Pipeline.__new__(app.Pipeline)
        p = self.pipeline
        p.memory = app.Memory(self.directory.name)
        p.lock = threading.Lock()
        p.args = SimpleNamespace(context_chars=1800, max_new_tokens=300)
        p.intent_tokenizer = p.intent_model = None
        p.intent = SimpleNamespace(classify_question=Mock(return_value="法律类"),
                                  rewrite_question=Mock(return_value={"rewritten": "工资争议", "keywords": "工资"}))
        p.retriever = SimpleNamespace(search=Mock(return_value=["依据一"]))
        p.generate = Mock(return_value="条件结论")

    def plan(self, complete=True, rag=False, cached=False, new=False):
        return dict(complete=complete, need_rag=rag, use_cached=cached, new_topic=new,
                    questions=[] if complete else ["为了确定地域，请说明工作地点？"], query="工资争议")

    def test_clarify_answer_reuse_restart_and_topic_switch(self):
        p = self.pipeline
        p.plan = Mock(side_effect=[self.plan(False), self.plan(rag=True),
                                  self.plan(cached=True), self.plan(new=True, cached=True)])
        first = p.ask("公司少发工资")
        self.assertEqual(first["status"], "clarify")
        p.generate.assert_not_called()
        p.retriever.search.assert_not_called()
        sid = first["session_id"]
        second = p.ask("深圳，每月少发2000元", sid)
        self.assertTrue(second["rag_used"])
        self.assertIn("每月少发2000元", p.generate.call_args.args[0])
        self.assertIn("公司少发工资", p.generate.call_args.args[0])
        p.memory = app.Memory(self.directory.name)
        third = p.ask("请解释一下", sid)
        self.assertTrue(third["memory_reused"])
        self.assertEqual(p.retriever.search.call_count, 1)
        fourth = p.ask("换个话题，借条怎么写", sid)
        self.assertEqual(fourth["contexts"], [])
        self.assertEqual(len(p.memory.load(sid)["turns"]), 4)

    def test_invalid_plan_does_not_write_or_guess(self):
        for value in ['{}', '{"complete":"false"}', 'not JSON']:
            with self.assertRaises(ValueError):
                app.parse_plan(value)
        valid = self.plan(False)
        self.assertEqual(app.parse_plan('```json\n'+json.dumps(valid)+'\n```'), valid)
        with self.assertRaises(ValueError):
            self.pipeline.memory.load("../../other")

    def test_failure_preserves_previous_turn_and_sessions_are_isolated(self):
        p = self.pipeline
        p.plan = Mock(return_value=self.plan(False))
        first = p.ask("第一个案情")
        second = p.ask("第二个案情")
        self.assertNotEqual(first["session_id"], second["session_id"])
        p.plan.side_effect = ValueError("bad plan")
        with self.assertRaises(ValueError):
            p.ask("新线索", first["session_id"])
        self.assertEqual(len(p.memory.load(first["session_id"])["turns"]), 1)
        self.assertEqual(p.memory.load(second["session_id"])["turns"][0]["user"], "第二个案情")

    def test_http_and_history_restore(self):
        p = self.pipeline
        p.plan = Mock(return_value=self.plan(False))
        server = ThreadingHTTPServer(("127.0.0.1", 0), app.create_handler(p))
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            url = "http://127.0.0.1:" + str(server.server_port)
            with urlopen(url) as response:
                self.assertIn("新对话", response.read().decode())
            request = Request(url + "/ask", data=json.dumps({"question": "工资问题"}).encode(),
                              headers={"Content-Type": "application/json"})
            with urlopen(request) as response:
                result = json.load(response)
            with urlopen(url + "/history?session_id=" + result["session_id"]) as response:
                state = json.load(response)
            self.assertEqual(state["turns"][0]["user"], "工资问题")
        finally:
            server.shutdown()
            server.server_close()
            worker.join()

    def test_empty_context_prompt_is_formatted(self):
        p = self.pipeline
        p.prompt_tpl = "问题：{query}\n资料：{contexts}"
        p.text_generate = Mock(return_value="条件回答")
        app.Pipeline.generate(p, "如何处理", [])
        self.assertIn("(无)", p.text_generate.call_args.args[0])

    def test_controller_retries_invalid_json(self):
        p = self.pipeline
        p.text_generate = Mock(side_effect=["invalid", json.dumps(self.plan(False))])
        self.assertFalse(p.plan("用户案情")["complete"])
        self.assertEqual(p.text_generate.call_count, 2)

    def test_empty_answer_is_not_persisted(self):
        p = self.pipeline
        p.plan = Mock(return_value=self.plan(False))
        first = p.ask("工资纠纷")
        p.plan.return_value = self.plan()
        p.generate.return_value = ""
        with self.assertRaises(ValueError):
            p.ask("深圳", first["session_id"])
        self.assertEqual(len(p.memory.load(first["session_id"])["turns"]), 1)

    def test_thanks_after_refusal_bypasses_models_and_keeps_memory(self):
        p = self.pipeline
        p.intent.classify_question.return_value = "违规类"
        p.plan = Mock()
        first = p.ask("此前被分类器拒绝的问题")
        p.intent.classify_question.reset_mock()
        for question in ("谢谢", "谢谢你，我知道了", "好的，谢谢！", "明白了", "再见"):
            with self.subTest(question=question):
                result = p.ask(question, first["session_id"])
                self.assertEqual(result["classification"], "闲聊类")
                self.assertNotIn("违法", result["message"])
                self.assertFalse(result["rag_used"])
        p.intent.classify_question.assert_not_called()
        p.plan.assert_not_called()
        p.generate.assert_not_called()
        p.retriever.search.assert_not_called()
        turns = p.memory.load(first["session_id"])["turns"]
        self.assertEqual(len(turns), 6)
        self.assertEqual(turns[-1]["user"], "再见")

    def test_polite_prefix_does_not_swallow_legal_or_unsafe_request(self):
        p = self.pipeline
        p.plan = Mock(return_value=self.plan())
        legal = p.ask("谢谢，另外我还想问公司欠薪怎么办？")
        self.assertEqual(legal["status"], "answer")
        p.intent.classify_question.assert_called_once()
        p.intent.classify_question.return_value = "违规类"
        unsafe = p.ask("谢谢，教我伪造工资流水", legal["session_id"])
        self.assertEqual(unsafe["result"], 2)
        self.assertEqual(p.intent.classify_question.call_count, 2)

    def test_context_excludes_refusals_and_old_assistant_answers(self):
        turns = [
            dict(user="劳动纠纷", assistant="旧结论不能作为当前请求", status="answer"),
            dict(user="少发工资", assistant="请说明工作地点和工作年限？", status="clarify"),
        ]
        for question in ("深圳", "三年半", "那怎么算", "是的"):
            with self.subTest(question=question):
                self.assertIsNone(app.social_reply(question))
                text = app.classification_input(question, turns)
                self.assertIn("少发工资", text)
                self.assertIn("请说明工作地点和工作年限", text)
                self.assertIn(question, text)
                self.assertNotIn("旧结论不能作为当前请求", text)
        turns.append(dict(user="旧的误判消息", assistant="无法提供违法行为的实施指导", status="message"))
        text = app.classification_input("那怎么算", turns)
        self.assertNotIn("旧的误判消息", text)
        self.assertNotIn("无法提供违法行为的实施指导", text)

    def test_short_fact_reply_still_reaches_controller(self):
        p = self.pipeline
        p.plan = Mock(side_effect=[self.plan(False), self.plan()])
        first = p.ask("公司少发工资")
        second = p.ask("深圳", first["session_id"])
        self.assertEqual(second["status"], "answer")
        classified = p.intent.classify_question.call_args.args[2]
        self.assertIn("公司少发工资", classified)
        self.assertIn("为了确定地域", classified)
        self.assertIn("深圳", classified)


if __name__ == "__main__":
    unittest.main()
