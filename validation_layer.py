"""
Tier 3: Validation Layer
------------------------
Uses Claude to validate whether the top semantic candidates truly match the query.
Applied only to top candidates to keep cost low — acts as a final quality filter.
"""

import os

import anthropic
from pydantic import BaseModel


class _CompanyJudgement(BaseModel):
    company_name: str
    qualifies: bool
    reason: str


class _ValidationResponse(BaseModel):
    judgements: list[_CompanyJudgement]


def validate_candidates(query: str, candidates: list[dict]) -> list[dict]:
    """
    Validate candidates against the query using Claude.

    Args:
        query:      The original natural-language query.
        candidates: List of company dicts, each with at least 'company_name' and
                    'description'. Extra fields (country, employee_count, ...) are
                    included in the prompt for richer context.

    Returns:
        Same list with two extra keys per item:
          - qualifies (bool) — whether Claude thinks this company matches
          - reason    (str)  — one-sentence explanation
    """
    client = anthropic.Anthropic()

    profiles = []
    for i, c in enumerate(candidates, 1):
        emp = c.get("employee_count")
        rev = c.get("revenue")
        profile_lines = [
            f"[{i}] {c['company_name']}",
            f"  Country   : {c.get('country') or 'unknown'}",
            f"  Employees : {f'{emp:,}' if emp else 'unknown'}",
            f"  Revenue   : ${rev:,}" if rev else "  Revenue   : unknown",
            f"  Founded   : {c.get('year_founded') or 'unknown'}",
            f"  Public    : {c.get('is_public')}",
            f"  Description: {(c.get('description') or 'N/A')[:400]}",
        ]
        profiles.append("\n".join(profile_lines))

    candidates_block = "\n\n".join(profiles)

    response = client.messages.parse(
        model="claude-opus-4-6",
        max_tokens=2000,
        system=(
            "You are a senior procurement analyst. "
            "Your job is to rigorously evaluate whether companies satisfy a "
            "specific business requirement. Be accurate and concise."
        ),
        messages=[
            {
                "role": "user",
                "content": (
                    f'Requirement: "{query}"\n\n'
                    f"Evaluate each company below and decide if it truly satisfies "
                    f"the requirement:\n\n{candidates_block}\n\n"
                    "Return one judgement per company, in the same order. "
                    "Each reason must be a single sentence."
                ),
            }
        ],
        output_format=_ValidationResponse,
    )

    judgements = response.parsed_output.judgements

    result = []
    for i, c in enumerate(candidates):
        if i < len(judgements):
            j = judgements[i]
            result.append({**c, "qualifies": j.qualifies, "reason": j.reason})
        else:
            result.append({**c, "qualifies": True, "reason": "No validation available"})

    return result


def validation_layer_available() -> bool:
    """Return True if ANTHROPIC_API_KEY is set in the environment."""
    return bool(os.environ.get("ANTHROPIC_API_KEY"))
