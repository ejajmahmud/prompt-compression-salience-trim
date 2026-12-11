import contextlib
import io
import json
import os
import tempfile
import unittest
from prompt_compression_salience_trim import (
    CompressionConfig,
    CompressionError,
    PromptSalienceTrimmer,
    TrajectoryClause,
)
from prompt_compression_salience_trim.cli import main


class TestPromptCompressionSalienceTrim(unittest.TestCase):
    def test_prunes_duplicate_tool_headers_and_boilerplate(self):
        clauses = [
            TrajectoryClause("sys", "system", "Follow strict security policy."),
            TrajectoryClause("h1", "tool_header", "Tool: run_sql_query params=[db,sql,timeout] format=json"),
            TrajectoryClause("b1", "assistant", "Certainly! Let me check that for you right away."),
            TrajectoryClause("ev", "tool_output", "Deadlock found in checkout_orders transaction tx_991."),
            TrajectoryClause("h2", "tool_header", "Tool: run_sql_query params=[db,sql,timeout] format=json"),
            TrajectoryClause("usr", "user", "Explain the deadlock in checkout_orders tx_991."),
        ]
        res = PromptSalienceTrimmer(CompressionConfig(target_ratio=0.72, keep_recent_turns=1)).compress(clauses)
        retained_ids = {c.clause_id for c in res.retained_clauses}
        self.assertIn("sys", retained_ids)
        self.assertIn("usr", retained_ids)
        self.assertIn("ev", retained_ids)
        self.assertNotIn("h2", retained_ids)
        self.assertGreaterEqual(res.duplicates_pruned, 1)

    def test_preserves_chronological_order_and_pins_system_user(self):
        clauses = [
            TrajectoryClause("c1", "system", "System rules."),
            TrajectoryClause("c2", "assistant", "Unrelated filler text about weather."),
            TrajectoryClause("c3", "tool_output", "Critical memory leak in cache_evictor."),
            TrajectoryClause("c4", "user", "Fix the cache_evictor memory leak."),
        ]
        res = PromptSalienceTrimmer(CompressionConfig(target_ratio=0.75, keep_recent_turns=1)).compress(clauses)
        ids = [c.clause_id for c in res.retained_clauses]
        self.assertEqual(ids, ["c1", "c3", "c4"])

    def test_max_tokens_hard_cap_enforced(self):
        clauses = [
            TrajectoryClause("s1", "system", "Keep it brief."),
            TrajectoryClause("a1", "assistant", "Long verbose output " * 20),
            TrajectoryClause("u1", "user", "Summarize."),
        ]
        res = PromptSalienceTrimmer(CompressionConfig(target_ratio=0.9, max_tokens=20, keep_recent_turns=1)).compress(clauses)
        self.assertLessEqual(res.compressed_tokens, 20)

    def test_query_anchor_boosts_relevant_evidence(self):
        clauses = [
            TrajectoryClause("r1", "tool_output", "Disk usage on /var/log is 42 percent nominal."),
            TrajectoryClause("r2", "tool_output", "Redis cluster timeout on shard-04 connection pool."),
            TrajectoryClause("r3", "assistant", "Checking cluster metrics."),
        ]
        res = PromptSalienceTrimmer(CompressionConfig(target_ratio=0.5, keep_recent_turns=0, pin_user_queries=False)).compress(
            clauses,
            query_anchor="Diagnose Redis cluster timeout on shard-04",
        )
        retained_ids = [c.clause_id for c in res.retained_clauses]
        self.assertIn("r2", retained_ids)

    def test_validation_errors(self):
        with self.assertRaises(CompressionError):
            CompressionConfig(target_ratio=0.01)
        with self.assertRaises(CompressionError):
            TrajectoryClause("", "user", "hello")
        with self.assertRaises(CompressionError):
            PromptSalienceTrimmer().compress([])

    def test_cli_demo_and_file_mode(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(main([]), 0)
        out = json.loads(buf.getvalue())
        self.assertGreater(out["originalTokens"], out["compressedTokens"])
        self.assertGreaterEqual(out["duplicatesPruned"], 1)

        payload = {
            "target_ratio": 0.6,
            "clauses": [
                {"clause_id": "1", "role": "system", "text": "Be concise."},
                {"clause_id": "2", "role": "assistant", "text": "Certainly! Happy to help you with anything."},
                {"clause_id": "3", "role": "user", "text": "Analyze latency."},
            ],
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
            json.dump(payload, fh)
            path = fh.name
        try:
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                self.assertEqual(main(["--input", path]), 0)
            self.assertIn("3", json.loads(buf2.getvalue())["retainedClauseIds"])
        finally:
            os.remove(path)
