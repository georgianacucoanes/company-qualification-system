"""
Veridion Company Qualification System — Entry Point
----------------------------------------------------
Run all queries:
    python solution.py

Run a single custom query:
    python solution.py --query "Renewable energy companies in Germany"

Options:
    --top-n     N        Max results per query       (default: 3)
    --threshold FLOAT    Min semantic score 0-1      (default: 0.25)
    --output    FILE     Output JSON file path       (default: results.json)

Tier 3 (Validation Layer) activates automatically when ANTHROPIC_API_KEY is set.
"""

from main import run_challenge

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Veridion Company Qualification System")
    parser.add_argument("--query", "-q", type=str, help="Run a single custom query")
    parser.add_argument("--top-n", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--output", "-o", type=str, default="results.json")
    args = parser.parse_args()

    run_challenge(
        queries=[args.query] if args.query else None,
        top_n=args.top_n,
        threshold=args.threshold,
        output_file=args.output,
    )
