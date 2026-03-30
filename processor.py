import ast
import pandas as pd
from sentence_transformers import SentenceTransformer


# ---------------------------------------------------------------------------
# Model (lazy-loaded so importing this module doesn't trigger a download)
# ---------------------------------------------------------------------------

_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    """Return the shared SentenceTransformer instance, loading it on first call."""
    global _model
    if _model is None:
        _model = SentenceTransformer('all-MiniLM-L6-v2')
    return _model


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _parse_dict_field(field):
    """Return field as a dict, handling str-serialised dicts and missing values."""
    if field is None:
        return {}
    try:
        if pd.isna(field):
            return {}
    except (TypeError, ValueError):
        pass  # field is not scalar (e.g. already a dict)
    if isinstance(field, str):
        try:
            field = ast.literal_eval(field)
        except Exception:
            return {}
    return field if isinstance(field, dict) else {}


def extract_country(address_field) -> str | None:
    """Extract ISO country code from the address field."""
    d = _parse_dict_field(address_field)
    code = d.get('country_code', '')
    return code.lower() if code else None


def _list_to_text(value) -> str:
    """Convert a list (or any value) to a flat string."""
    if isinstance(value, list):
        return ' '.join(str(v) for v in value if v)
    val = str(value) if value is not None else ''
    return '' if val == 'nan' else val


def build_company_text(row) -> str:
    """
    Build a rich text representation of a company for embedding.
    Combines name, description, offerings, markets, business model, and NAICS label.
    """
    parts = []

    for field in ('operational_name', 'description'):
        val = str(row.get(field, '') or '')
        if val and val != 'nan':
            parts.append(val)

    for field in ('core_offerings', 'target_markets', 'business_model'):
        parts.append(_list_to_text(row.get(field, [])))

    naics = _parse_dict_field(row.get('primary_naics'))
    if naics.get('label'):
        parts.append(naics['label'])

    return ' '.join(p for p in parts if p).strip()


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------

def simple_filter(
    df: pd.DataFrame,
    *,
    country_codes: list[str] | None = None,
    min_employees: int | None = None,
    max_employees: int | None = None,
    min_revenue: int | None = None,
    founded_after: int | None = None,
    is_public: bool | None = None,
) -> pd.DataFrame:
    """
    Apply hard filters to the DataFrame and return the matching subset.
    Assumes df already has an 'extracted_country' column.
    """
    mask = pd.Series(True, index=df.index)

    if country_codes:
        mask &= df['extracted_country'].isin(country_codes)

    if min_employees is not None:
        mask &= df['employee_count'].fillna(0) >= min_employees

    if max_employees is not None:
        # Companies with unknown headcount are excluded when a max is specified
        mask &= df['employee_count'].notna() & (df['employee_count'] <= max_employees)

    if min_revenue is not None:
        mask &= df['revenue'].fillna(0) >= min_revenue

    if founded_after is not None:
        mask &= df['year_founded'].fillna(0) > founded_after

    if is_public is not None:
        mask &= df['is_public'] == is_public

    return df[mask]


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Loading data...")
    df = pd.read_json("data/companies.jsonl", lines=True).head(500)
    df['extracted_country'] = df['address'].apply(extract_country)

    results = simple_filter(df, country_codes=['ro'], min_employees=100)
    print(f"Found {len(results)} companies in Romania with >100 employees.")
    if not results.empty:
        print(results[['operational_name', 'employee_count']].to_string(index=False))
