import re

# Map country/region names to ISO country codes
COUNTRY_MAP = {
    'romania': ['ro'],
    'france': ['fr'],
    'switzerland': ['ch'],
    'germany': ['de'],
    'united states': ['us'],
    'usa': ['us'],
    'united kingdom': ['gb'],
    'uk': ['gb'],
    'italy': ['it'],
    'spain': ['es'],
    'netherlands': ['nl'],
    'belgium': ['be'],
    'austria': ['at'],
    'poland': ['pl'],
    'sweden': ['se'],
    'denmark': ['dk'],
    'norway': ['no'],
    'finland': ['fi'],
    'portugal': ['pt'],
    'greece': ['gr'],
    'czech republic': ['cz'],
    'hungary': ['hu'],
    'ireland': ['ie'],
    'china': ['cn'],
    'japan': ['jp'],
    'india': ['in'],
    'canada': ['ca'],
    'australia': ['au'],
    # Regions map to multiple country codes
    'europe': [
        'de', 'fr', 'ro', 'ch', 'gb', 'it', 'es', 'nl', 'be', 'at',
        'pl', 'cz', 'hu', 'pt', 'se', 'dk', 'no', 'fi', 'ie', 'gr',
        'sk', 'hr', 'si', 'ee', 'lv', 'lt', 'lu', 'mt', 'cy', 'bg',
        'rs', 'ua',
    ],
    'scandinavia': ['se', 'dk', 'no', 'fi', 'is'],
    'nordic': ['se', 'dk', 'no', 'fi', 'is'],
}


def _parse_numeric(text: str) -> int | None:
    """Parse a number string like '50 million', '1,000', '1.5 billion'."""
    text = text.strip().replace(',', '')
    match = re.match(r'([\d.]+)\s*(million|billion|thousand)?', text, re.IGNORECASE)
    if not match:
        return None
    value = float(match.group(1))
    suffix = (match.group(2) or '').lower()
    multipliers = {'thousand': 1_000, 'million': 1_000_000, 'billion': 1_000_000_000}
    return int(value * multipliers.get(suffix, 1))


def parse_query(query_text: str) -> dict:
    """
    Parse a natural-language query and extract structured filters.

    Returns a dict with:
        country_codes  : list[str] — ISO codes, empty means no geo filter
        min_employees  : int | None
        max_employees  : int | None
        min_revenue    : int | None
        founded_after  : int | None — year (exclusive)
        is_public      : bool | None
    """
    filters = {
        'country_codes': [],
        'min_employees': None,
        'max_employees': None,
        'min_revenue': None,
        'founded_after': None,
        'is_public': None,
    }

    q = query_text.lower()

    # --- Country / Region ---
    # Sort by length descending so "united states" is matched before "states"
    for name in sorted(COUNTRY_MAP, key=len, reverse=True):
        if name in q:
            filters['country_codes'] = COUNTRY_MAP[name]
            break

    # --- Revenue (explicit) ---
    # "revenue over $50 million", "revenue above 10 million"
    revenue_match = re.search(
        r'revenue\s+(?:over|above|more than|of|exceeding)\s+\$?([\d,]+(?:\.\d+)?\s*(?:million|billion|thousand)?)',
        q,
    )
    if revenue_match:
        filters['min_revenue'] = _parse_numeric(revenue_match.group(1))

    # --- General "more than / over / above X" ---
    general_match = re.search(
        r'(?:more than|over|above|at least|exceeding)\s+\$?([\d,]+(?:\.\d+)?\s*(?:million|billion|thousand)?)',
        q,
    )
    if general_match and not revenue_match:
        value = _parse_numeric(general_match.group(1))
        if value is not None:
            # Heuristic: values >= 1M are revenue, smaller are employee counts
            if value >= 1_000_000:
                filters['min_revenue'] = value
            else:
                filters['min_employees'] = value

    # --- Max employees: "fewer than X", "less than X", "under X" ---
    max_emp_match = re.search(
        r'(?:fewer than|less than|under|below|at most)\s+([\d,]+)',
        q,
    )
    if max_emp_match:
        filters['max_employees'] = _parse_numeric(max_emp_match.group(1))

    # --- Founded after year ---
    year_match = re.search(r'founded\s+(?:after|since|in|post[-\s]?)\s*(\d{4})', q)
    if year_match:
        filters['founded_after'] = int(year_match.group(1))

    # --- Public company ---
    if re.search(r'\bpublic(?:ly\s+(?:listed|traded))?\b', q):
        filters['is_public'] = True

    return filters


if __name__ == "__main__":
    tests = [
        "Logistic companies in Romania",
        "Public software companies with more than 1,000 employees",
        "Food and beverage manufacturers in France",
        "Construction companies in the United States with revenue over $50 million",
        "B2B SaaS companies providing HR solutions in Europe",
        "Clean energy startups founded after 2018 with fewer than 200 employees",
        "Renewable energy equipment manufacturers in Scandinavia",
    ]
    for t in tests:
        print(f"Query : {t}")
        print(f"Filters: {parse_query(t)}\n")
