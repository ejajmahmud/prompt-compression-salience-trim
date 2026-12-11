"""CLI for Prompt Compression Salience Trim."""
import argparse
import json
from typing import List, Optional
from .core import CompressionConfig, PromptSalienceTrimmer, TrajectoryClause


def _demo_clauses() -> List[TrajectoryClause]:
    return [
        TrajectoryClause("c1", "system", "You are a database reliability engineer. Always return SQL root causes."),
        TrajectoryClause("c2", "tool_header", "Tool: query_pg_stat_activity version=2.1 args=[database,limit,state]"),
        TrajectoryClause("c3", "assistant", "Certainly! Let me check that for you right away."),
        TrajectoryClause("c4", "tool_output", "Active lock detected on orders_table pid=4812 waiting on ShareLock."),
        TrajectoryClause("c5", "tool_header", "Tool: query_pg_stat_activity version=2.1 args=[database,limit,state]"),
        TrajectoryClause("c6", "assistant", "Please let me know if you need anything else!"),
        TrajectoryClause("c7", "user", "Why is orders_table deadlocking during checkout?"),
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Compress long agent trajectories via TF-IDF salience trimming")
    parser.add_argument("--input", help="JSON file with target_ratio, query_anchor, and clauses")
    parser.add_argument("--target-ratio", type=float, default=0.65, help="Target retained token ratio")
    args = parser.parse_args(argv)

    if args.input:
        with open(args.input, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        clauses = [TrajectoryClause(**c) for c in payload["clauses"]]
        ratio = float(payload.get("target_ratio", args.target_ratio))
        anchor = payload.get("query_anchor")
    else:
        clauses = _demo_clauses()
        ratio = args.target_ratio
        anchor = None

    res = PromptSalienceTrimmer(CompressionConfig(target_ratio=ratio)).compress(clauses, query_anchor=anchor)
    print(json.dumps({
        "originalTokens": res.original_tokens,
        "compressedTokens": res.compressed_tokens,
        "tokenBudget": res.token_budget,
        "achievedRatio": res.achieved_ratio,
        "duplicatesPruned": res.duplicates_pruned,
        "boilerplatePruned": res.boilerplate_pruned,
        "retainedClauseIds": [c.clause_id for c in res.retained_clauses],
        "droppedClauseIds": list(res.dropped_clause_ids),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
