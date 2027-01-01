import unittest
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from team import build
from agent import run

class Workflow(unittest.TestCase):
    def graph(self, *answers):
        q = iter(answers)
        self.cfg = {"configurable":{"thread_id":"test"}}
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.addCleanup(conn.close)
        return build(lambda prompt, data: next(q), SqliteSaver(conn))

    def test_chain(self):
        g = self.graph('{"action":"calculate","a":15,"op":"%","b":2400}',
                       '{"action":"calculate","a":2400,"op":"-","b":360}',
                       '{"action":"write"}', '2100','Fix the total','2040')
        s = g.invoke({"request":"discount"}, self.cfg)
        self.assertEqual(s["draft"],"2040")
        self.assertEqual(s["evidence"],["15% of 2400 = 360","2400 - 360 = 2040"])

    def test_resume(self):
        g = self.graph('{"action":"ask","question":"When?"}', '{"action":"write"}', 'Friday', 'OK')
        g.invoke({"request":"leave"}, self.cfg)
        self.assertEqual(g.get_state(self.cfg).interrupts[0].value, "When?")
        s = g.invoke(Command(resume="Friday"), self.cfg)
        self.assertEqual(s["history"], [["leave","Friday","Friday"]])
        self.assertFalse(g.get_state({"configurable":{"thread_id":"other"}}).values)

    def test_limit(self):
        g = self.graph(*(['{"action":"calculate","a":1,"op":"/","b":0}']*5), 'undefined','OK')
        s = g.invoke({"request":"divide"}, self.cfg)
        self.assertEqual(len(s["evidence"]),5)
        self.assertTrue(s["evidence"][0].startswith("Tool failed"))

    def test_fallback(self):
        g = self.graph("invalid", "hello","OK")
        self.assertEqual(g.invoke({"request":"hi"},self.cfg)["draft"],"hello")

    def test_date(self):
        self.assertIn("2028-02-29", run(dict(action="date",start="2028-02-28",days=1)))

    def test_ui(self):
        from streamlit.testing.v1 import AppTest
        from unittest.mock import patch
        g = self.graph('{"action":"ask","question":"When?"}', '{"action":"write"}', 'Friday', 'OK')
        with patch("team.create_team",return_value=g):
            ui = AppTest.from_file("app.py", default_timeout=15).run()
            ui.chat_input[0].set_value("leave").run()
            self.assertEqual(ui.info[0].value,"When?")
            ui.chat_input[0].set_value("Friday").run()
            self.assertFalse(ui.exception)
            self.assertEqual(ui.session_state["log"][-1][1],"Friday")
            ui.button[0].click().run()
            self.assertEqual(ui.session_state["log"],[])

    def test_recovery(self):
        seq = iter(['{"action":"write"}', RuntimeError(), 'Recovered', 'OK'])
        def respond(prompt, data):
            answer = next(seq)
            if isinstance(answer, Exception):
                raise answer
            return answer
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.addCleanup(conn.close)
        g = build(respond, SqliteSaver(conn))
        cfg = {"configurable":{"thread_id":"retry"}}
        with self.assertRaises(RuntimeError):
            g.invoke({"request":"hello"},cfg)
        self.assertEqual(g.invoke(None,cfg)["draft"], "Recovered")
