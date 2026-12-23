"""Next-best-product recommendations: what to put in front of a customer, not just whom to call.

Item-item collaborative filtering on who bought what. Two products are similar when the same
customers buy both (cosine similarity on the binary customer x product matrix). A customer's
score for a product they have not bought is the summed similarity to everything they have
bought. Products they already buy are excluded: a retention offer should widen the basket.

    uv run python -m hub.models.recommend

The evaluation follows the rest of the project: fit on history before a cutoff, then check
which products each customer bought *for the first time* in the 90 days after it, against a
popularity baseline (the most widely bought products the customer does not already have).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

from hub.analytics.data import PROJECT_ROOT, load_table

ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "recommendations.parquet"
REPORT_PATH = PROJECT_ROOT / "reports" / "recommendations.json"
MIN_BUYERS = 15  # products bought by fewer customers have too little signal to recommend
MAX_PRODUCTS = 2_500
HORIZON_DAYS = 90


@dataclass
class ItemModel:
    products: pd.Index  # stock codes, in matrix column order
    similarity: np.ndarray  # products x products, zero diagonal
    popularity: np.ndarray  # distinct buyers per product
    descriptions: pd.Series


def purchases(lines: pd.DataFrame) -> pd.DataFrame:
    """Distinct (customer, product, first purchase date) from ordinary product lines."""
    ok = (
        lines["customer_id"].notna()
        & lines["is_product"]
        & ~lines["is_cancellation"]
        & ~lines["is_adjustment"]
        & (lines["quantity"] > 0)
    )
    frame = lines.loc[ok, ["customer_id", "stock_code", "invoice_date"]]
    first = frame.groupby(["customer_id", "stock_code"], as_index=False)["invoice_date"].min()
    first["customer_id"] = first["customer_id"].astype("int64")
    return first


def _matrix(history: pd.DataFrame, products: pd.Index) -> tuple[sparse.csr_matrix, pd.Index]:
    kept = history.loc[history["stock_code"].isin(products)]
    customers = pd.Index(sorted(kept["customer_id"].unique()))
    rows = customers.get_indexer(kept["customer_id"])
    cols = products.get_indexer(kept["stock_code"])
    data = np.ones(len(kept), dtype=np.float32)
    shape = (len(customers), len(products))
    return sparse.csr_matrix((data, (rows, cols)), shape=shape), customers


def fit(history: pd.DataFrame, descriptions: pd.Series | None = None) -> ItemModel:
    buyers = history.groupby("stock_code")["customer_id"].nunique()
    products = pd.Index(
        buyers.loc[buyers >= MIN_BUYERS].sort_values(ascending=False).index[:MAX_PRODUCTS]
    )
    if products.empty:
        raise ValueError("No product has enough buyers to learn from.")
    matrix, _ = _matrix(history, products)
    co = (matrix.T @ matrix).toarray().astype(np.float32)
    norms = np.sqrt(np.diag(co)).astype(np.float32)
    norms[norms == 0] = 1.0
    similarity = co / norms[:, None] / norms[None, :]
    np.fill_diagonal(similarity, 0.0)
    if descriptions is None:
        descriptions = pd.Series(dtype=str)
    return ItemModel(
        products=products,
        similarity=similarity,
        popularity=buyers.reindex(products).to_numpy(dtype=float),
        descriptions=descriptions,
    )


def recommend(
    model: ItemModel, history: pd.DataFrame, customer_ids: pd.Index | list[int], *, k: int = 5
) -> dict[int, list[str]]:
    """Top-k unseen products per customer by item-item similarity; popularity breaks ties
    and fills in for customers whose history holds no learnable product."""
    customer_ids = pd.Index(customer_ids)
    matrix, customers = _matrix(history.loc[history["customer_id"].isin(customer_ids)],
                                model.products)  # fmt: skip
    scores = matrix @ model.similarity
    tie_break = model.popularity / model.popularity.max() * 1e-3
    scores = scores + tie_break[None, :]
    scores[matrix.nonzero()] = -np.inf  # never recommend what they already buy
    out: dict[int, list[str]] = {}
    top = np.argsort(-scores, axis=1)[:, :k]
    for row, customer in enumerate(customers):
        # fewer than k unseen products: return the shorter list, never an owned product
        out[int(customer)] = [model.products[j] for j in top[row] if np.isfinite(scores[row, j])]
    fallback = popular(model, history, customer_ids, k=k)
    for customer in customer_ids:
        out.setdefault(int(customer), fallback.get(int(customer), []))
    return out


def popular(
    model: ItemModel, history: pd.DataFrame, customer_ids: pd.Index | list[int], *, k: int = 5
) -> dict[int, list[str]]:
    """Baseline: the most widely bought products the customer does not already have."""
    order = model.products[np.argsort(-model.popularity, kind="stable")]
    owned = history.groupby("customer_id")["stock_code"].agg(set)
    out = {}
    for customer in customer_ids:
        have = owned.get(customer, set())
        out[int(customer)] = [p for p in order[: k + len(have) + 1] if p not in have][:k]
    return out


def evaluate(first_purchases: pd.DataFrame, cutoff: pd.Timestamp, *, k: int = 5) -> dict:
    """Hit rate and precision at k on products bought for the first time after ``cutoff``."""
    history = first_purchases.loc[first_purchases["invoice_date"] < cutoff]
    window = first_purchases.loc[
        (first_purchases["invoice_date"] >= cutoff)
        & (first_purchases["invoice_date"] < cutoff + pd.Timedelta(days=HORIZON_DAYS))
    ]
    model = fit(history)
    # customers with history who went on to try at least one new, learnable product
    window = window.loc[window["customer_id"].isin(history["customer_id"])]
    window = window.loc[window["stock_code"].isin(model.products)]
    actual = window.groupby("customer_id")["stock_code"].agg(set)
    customers = list(actual.index)

    results = {}
    for name, recs in (
        ("Item-item co-purchase", recommend(model, history, customers, k=k)),
        ("Most popular", popular(model, history, customers, k=k)),
    ):
        hits = np.array([len(set(recs[c]) & actual[c]) for c in customers], dtype=float)
        results[name] = {
            "hit_rate": float((hits > 0).mean()),
            "precision": float(hits.mean() / k),
            "recall": float(np.mean(hits / actual.reindex(customers).map(len).to_numpy())),
        }
    return {
        "cutoff": str(cutoff.date()),
        "horizon_days": HORIZON_DAYS,
        "k": k,
        "customers_evaluated": len(customers),
        "products_modelled": len(model.products),
        "models": results,
    }


def run(cutoff: str = "2011-09-01", scoring_date: str = "2011-12-01", k: int = 5) -> dict:
    lines = load_table("fact_order_lines")
    first = purchases(lines)
    report = evaluate(first, pd.Timestamp(cutoff), k=k)

    descriptions = (
        lines.loc[lines["is_product"]]
        .groupby("stock_code")["description"]
        .agg(lambda s: s.mode().iat[0] if not s.mode().empty else "")
    )
    history = first.loc[first["invoice_date"] < pd.Timestamp(scoring_date)]
    model = fit(history, descriptions)
    scored = pd.read_parquet(PROJECT_ROOT / "artifacts" / "scored_customers.parquet")
    recs = recommend(model, history, scored["customer_id"].tolist(), k=k)
    rows = [
        {"customer_id": c, "rank": r + 1, "stock_code": code,
         "description": str(descriptions.get(code, "")).strip().title()}
        for c, codes in recs.items()
        for r, code in enumerate(codes)
    ]  # fmt: skip
    pd.DataFrame(rows).to_parquet(ARTIFACT_PATH, index=False)
    report["production"] = {"scoring_date": scoring_date, "customers": len(recs)}
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cutoff", default="2011-09-01")
    args = parser.parse_args()
    report = run(cutoff=args.cutoff)
    for name, metrics in report["models"].items():
        print(
            f"[recommend] {name}: hit rate@{report['k']} {metrics['hit_rate']:.1%}, "
            f"precision {metrics['precision']:.1%}"
        )


if __name__ == "__main__":
    main()
