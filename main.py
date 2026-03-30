import argparse
import json
import sys

# Ensure Unicode characters (e.g. accented company names) print safely on Windows
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd
from sentence_transformers import util

from validation_layer import validate_candidates, validation_layer_available
from processor import build_company_text, extract_country, get_model, simple_filter
from queries import QUERIES
from query_parser import parse_query

COUNTRY_NAMES = {
    "ro": "Romania", "fr": "France", "ch": "Switzerland", "de": "Germany",
    "us": "United States", "gb": "United Kingdom", "it": "Italy", "es": "Spain",
    "nl": "Netherlands", "be": "Belgium", "at": "Austria", "pl": "Poland",
    "se": "Sweden", "dk": "Denmark", "no": "Norway", "fi": "Finland",
    "pt": "Portugal", "gr": "Greece", "cz": "Czech Republic", "hu": "Hungary",
    "ie": "Ireland", "cn": "China", "jp": "Japan", "in": "India",
    "ca": "Canada", "au": "Australia", "is": "Iceland", "sk": "Slovakia",
    "hr": "Croatia", "si": "Slovenia", "ee": "Estonia", "lv": "Latvia",
    "lt": "Lithuania", "lu": "Luxembourg", "mt": "Malta", "cy": "Cyprus",
    "bg": "Bulgaria", "rs": "Serbia", "ua": "Ukraine",
}

# Validation Layer fetches more candidates than we show, then filters them
_LLM_CANDIDATE_POOL = 5


def run_challenge(
    queries: list[str] | None = None,
    top_n: int = 3,
    threshold: float = 0.25,
    output_file: str = "results.json",
) -> None:
    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    print("Loading data...")
    try:
        df = pd.read_json("data/companies.jsonl", lines=True)
        df = df.drop_duplicates(subset=["operational_name"]).reset_index(drop=True)
        print(f"Loaded {len(df)} unique companies.\n")
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # ------------------------------------------------------------------
    # 2. Pre-process once (country extraction + text building)
    # ------------------------------------------------------------------
    print("Pre-processing...")
    df["extracted_country"] = df["address"].apply(extract_country)
    company_texts = df.apply(build_company_text, axis=1).tolist()

    # ------------------------------------------------------------------
    # 3. Compute ALL embeddings once — reuse across every query
    # ------------------------------------------------------------------
    model = get_model()
    print("Computing embeddings for all companies (one-time)...")
    all_embeddings = model.encode(
        company_texts, convert_to_tensor=True, show_progress_bar=True
    )
    print(f"Done. {len(df)} embeddings ready.\n")

    use_llm = validation_layer_available()
    tier3_label = "Tier 3 (Validation Layer): ON" if use_llm else "Tier 3 (Validation Layer): OFF — set ANTHROPIC_API_KEY to enable"
    print(f"{tier3_label}")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 4. Process each query
    # ------------------------------------------------------------------
    active_queries = queries or QUERIES
    final_output = []

    for i, q_text in enumerate(active_queries, 1):
        print(f"\nQuery #{i}: {q_text}")
        filters = parse_query(q_text)

        active_filters = {k: v for k, v in filters.items() if v}
        if active_filters:
            print(f"  Filters : {active_filters}")

        filtered_df = simple_filter(
            df,
            country_codes=filters["country_codes"],
            min_employees=filters["min_employees"],
            max_employees=filters["max_employees"],
            min_revenue=filters["min_revenue"],
            founded_after=filters["founded_after"],
            is_public=filters["is_public"],
        )

        query_result = {
            "query_number": i,
            "query_text": q_text,
            "filters_applied": active_filters,
            "candidates_after_filters": len(filtered_df),
            "matches": [],
        }

        if filtered_df.empty:
            print("  No companies passed the hard filters.")
        else:
            # ---- Tier 2: Semantic scoring ----
            comp_embeddings = all_embeddings[filtered_df.index]
            query_embedding = model.encode(q_text, convert_to_tensor=True)
            scores = util.cos_sim(query_embedding, comp_embeddings)[0]

            scored_df = filtered_df.copy()
            scored_df["score"] = scores.tolist()

            # Take more candidates when Validation Layer is active
            pool_size = _LLM_CANDIDATE_POOL if use_llm else top_n
            top_pool = scored_df.sort_values("score", ascending=False).head(pool_size)
            top_pool = top_pool[top_pool["score"] > threshold]

            if top_pool.empty:
                print(f"  No matches above threshold ({threshold}).")
            else:
                # Build candidate dicts (include description for LLM context)
                candidates = []
                for _, row in top_pool.iterrows():
                    candidates.append({
                        "company_name": row["operational_name"],
                        "score": round(float(row["score"]), 4),
                        "website": row["website"] if pd.notna(row.get("website")) else None,
                        "country": row.get("extracted_country") or None,
                        "employee_count": (
                            int(row["employee_count"])
                            if pd.notna(row.get("employee_count")) else None
                        ),
                        "revenue": (
                            int(row["revenue"])
                            if pd.notna(row.get("revenue")) else None
                        ),
                        "year_founded": (
                            int(row["year_founded"])
                            if pd.notna(row.get("year_founded")) else None
                        ),
                        "is_public": (
                            bool(row["is_public"])
                            if pd.notna(row.get("is_public")) else None
                        ),
                        "description": str(row.get("description") or ""),
                    })

                # ---- Tier 3: Validation Layer ----
                if use_llm:
                    try:
                        print(f"  Validation Layer checking {len(candidates)} candidates...")
                        candidates = validate_candidates(q_text, candidates)
                        before = len(candidates)
                        candidates = [c for c in candidates if c.get("qualifies", True)]
                        rejected = before - len(candidates)
                        if rejected:
                            print(f"  Validation Layer rejected {rejected} false positive(s).")
                    except Exception as e:
                        print(f"  Validation Layer error (falling back to semantic): {e}")

                # Final top_n, description excluded from saved output
                for c in candidates[:top_n]:
                    entry = {k: v for k, v in c.items() if k != "description"}
                    query_result["matches"].append(entry)

                    country_display = COUNTRY_NAMES.get(entry["country"] or "", "Necunoscuta")
                    emp_display = entry["employee_count"] if entry["employee_count"] else "necunoscut"
                    name = entry["company_name"].replace("|", "-")
                    llm_tag = ""
                    if "reason" in entry:
                        llm_tag = f"\n      Validation: {entry['reason']}"
                    print(f"  [{entry['score']:.2f}] {name} | {country_display} | Angajati: {emp_display}{llm_tag}")

        final_output.append(query_result)
        print("-" * 60)

    # ------------------------------------------------------------------
    # 5. Save results
    # ------------------------------------------------------------------
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to '{output_file}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Veridion Company Qualification System")
    parser.add_argument("--query", "-q", type=str, help="Run a single custom query")
    parser.add_argument(
        "--top-n", type=int, default=3, help="Max results per query (default: 3)"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.25,
        help="Minimum similarity score 0-1 (default: 0.25)",
    )
    parser.add_argument(
        "--output", "-o", type=str, default="results.json", help="Output JSON file"
    )
    args = parser.parse_args()

    run_challenge(
        queries=[args.query] if args.query else None,
        top_n=args.top_n,
        threshold=args.threshold,
        output_file=args.output,
    )
