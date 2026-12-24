"""Bring-your-own-data: score a new store's customers from a plain order export.

A prospective client exports their order lines from Shopify, WooCommerce, or any system that
can write a CSV; ``load_orders`` reads it, ``standardise`` maps it onto the warehouse's
order-line contract and reports what it read, and ``analyse`` returns churn risk, 90-day
value, segment and an expected-profit contact list.

Reading real exports
--------------------
Exports differ from the clean files a demo is built on, and the differences fail silently:

* **Order-level fields are blank on later lines.** Shopify writes the email, status, date and
  totals on an order's first line only. They are filled down within each order.
* **"Total" is an order total, not a line total.** Line revenue is quantity x unit price, less
  any line discount, whenever a unit price exists. A mapped revenue column that repeats one
  value on every line of an order is flagged.
* **Refund status describes an order that was bought and then refunded.** A refunded order is
  kept as a purchase plus an offsetting refund, so it nets to zero, instead of a negative order
  that would subtract it twice. Partial refunds are netted off when a refunded-amount column
  exists.
* **Prices arrive as text** ("Rs. 1,778", "$6.35", "1.234,50"), **dates in either day/month
  order**, **emails in mixed case**, and some orders carry only a phone number. All handled.
* **Invoice prefixes.** The reference retailer marks cancellations with a "C" prefix. That rule
  only applies when a minority of invoice numbers look like it; a store whose every order number
  starts with C is not a store of cancellations.

Every row that cannot be used is counted by reason in ``DataCheck``, which the upload page
shows as "Does this match your shop?" before any result. If more than ``LOSS_LIMIT`` of rows
are lost, the page stops.

What transfers and what does not
--------------------------------
* **Money is the client's own.** BG/NBD and Gamma-Gamma are refitted on the store's own
  purchase histories, and every client money figure (90-day value, spend if active, campaign
  profit) comes from them. The reference retailer's spend model learned pounds from a UK
  wholesaler; on a second real retailer (CDNOW) it overstated next-quarter revenue 1.7-3.8x,
  while the refitted models landed within 0.8-1.1x (``hub.evaluation.transfer``).
* **Churn risk for active customers is the reference retailer's LightGBM model**, applied as a
  transfer model. Order values are rescaled to the reference range first, so the store's
  currency does not move its scores. Customers silent for more than 90 days are scored by the
  store's own BG/NBD, as on the reference retailer.
* **Segments** use the reference centroids on the rescaled values, so labels mean the same
  thing across clients.
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hub.decision import targeting
from hub.features.online import point_in_time_features
from hub.ingestion.silver import NON_PRODUCT_STOCK_CODES
from hub.models.clv_probabilistic import ProbabilisticCLV, fit_probabilistic_clv
from hub.models.scoring import ScoringBundle, kept_share, risk_band

REQUIRED = ("invoice_no", "invoice_date", "customer_id", "quantity")

# Header names seen in the wild, lower-cased with spaces and punctuation collapsed. The first
# match wins, so more specific names come first. "total" and "subtotal" are deliberately absent
# from ``revenue``: in Shopify and WooCommerce exports they are order totals, including tax and
# shipping, repeated or blank on each line.
ALIASES: dict[str, tuple[str, ...]] = {
    "invoice_no": ("invoice", "invoiceno", "invoice_no", "order_id", "orderid", "order_number",
                   "name", "order", "transaction_id"),
    "invoice_date": ("invoicedate", "invoice_date", "created_at", "order_date", "date",
                     "paid_at", "processed_at", "timestamp"),
    "customer_id": ("customer_id", "customerid", "customer", "email", "customer_email",
                    "billing_email", "customer_user", "user_id", "client_id"),
    "stock_code": ("stockcode", "stock_code", "lineitem_sku", "sku", "product_id",
                   "variant_id", "item_code", "product_code"),
    "quantity": ("quantity", "lineitem_quantity", "qty", "units", "item_quantity"),
    "unit_price": ("price", "unit_price", "lineitem_price", "item_price", "item_cost",
                   "unitprice"),
    "revenue": ("revenue", "line_total", "line_revenue", "item_total", "sales"),
    "line_discount": ("lineitem_discount", "line_discount", "item_discount"),
    "discount_code": ("discount_code", "discount_codes", "coupon_code", "coupon", "promo_code",
                      "voucher_code"),
    "discount_amount": ("discount_amount", "order_discount", "discount_total", "cart_discount",
                        "total_discount"),
    "status": ("status", "financial_status", "order_status"),
    "refunded_amount": ("refunded_amount", "refund_amount", "amount_refunded"),
    "phone": ("phone", "billing_phone", "customer_phone", "shipping_phone"),
    "currency": ("currency", "order_currency", "currency_code"),
    "description": ("description", "lineitem_name", "product_name", "item_name", "title"),
    "country": ("country", "billing_country", "shipping_country"),
}  # fmt: skip

# Fields that describe the whole order, so a blank on a later line means "same as above".
ORDER_LEVEL = ("invoice_date", "customer_id", "status", "refunded_amount", "phone", "currency",
               "country", "discount_code", "discount_amount")  # fmt: skip

# Stock code given to an order-level discount line; the reference data uses the same code, and
# it is already excluded from products.
DISCOUNT_STOCK_CODE = "D"

FULL_REFUND_STATUSES = {"refunded", "cancelled", "canceled", "voided", "returned"}
PARTIAL_REFUND_STATUSES = {"partially_refunded"}

# Share of rows that may be unusable before the upload page refuses to show results.
LOSS_LIMIT = 0.05

# Reference retailer's median per-customer average gap between orders, in days, among repeat
# buyers at the 2011-12-01 scoring snapshot (artifacts/scored_customers.parquet). This is the
# same statistic ``analyse`` computes for a client, so the two are comparable.
REFERENCE_MEDIAN_GAP_DAYS = 74.0

# Reference retailer's median average order value (gross, per buyer) at the same snapshot, in
# pounds. A client's money features are rescaled to this median before the transferred churn
# and segment models see them, so a store selling in rupees is not read as a store of tiny
# baskets.
REFERENCE_MEDIAN_ORDER_VALUE = 279.0
MONEY_FEATURES = ("monetary", "net_revenue", "gross_revenue")

CURRENCY_HINTS = (("£", "GBP"), ("€", "EUR"), ("₹", "INR"), ("pkr", "PKR"), ("inr", "INR"),
                  ("rs", "PKR"), ("usd", "USD"), ("$", "USD"))  # fmt: skip
DAY_FIRST_CURRENCIES = {"GBP", "EUR", "PKR", "INR", "AUD", "NZD"}


def _normalise(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in str(name).strip().lower()).strip("_")


def missing_fields(mapping: dict[str, str]) -> list[str]:
    """Required fields a mapping does not cover, in words a user can act on."""
    missing = [name for name in REQUIRED if name not in mapping]
    if "unit_price" not in mapping and "revenue" not in mapping:
        missing.append("unit_price or revenue")
    return missing


def infer_mapping(columns: list[str] | pd.Index, *, strict: bool = True) -> dict[str, str]:
    """Map canonical fields to the export's own column names.

    With ``strict=False`` a partial mapping is returned instead of raising, so an interface
    can pre-fill what was recognised and ask the user for the rest.
    """
    normalised: dict[str, str] = {}
    for column in columns:
        normalised.setdefault(_normalise(column), column)
    mapping: dict[str, str] = {}
    for field_name, candidates in ALIASES.items():
        for candidate in candidates:
            if candidate in normalised and normalised[candidate] not in mapping.values():
                mapping[field_name] = normalised[candidate]
                break
    missing = missing_fields(mapping)
    if missing and strict:
        raise ValueError(
            "Could not find columns for: " + ", ".join(missing) + ". "
            f"Columns present: {', '.join(map(str, columns))}. Pass an explicit mapping."
        )
    return mapping


# --------------------------------------------------------------------------------------
# Reading files
# --------------------------------------------------------------------------------------


def _decode(payload: bytes) -> str:
    """Bytes to text: BOM-marked UTF-16 or UTF-8 first, then UTF-8, then Windows-1252."""
    if payload.startswith((b"\xff\xfe", b"\xfe\xff")):
        return payload.decode("utf-16")
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return payload.decode(encoding)
        except UnicodeDecodeError:
            continue
    return payload.decode("latin-1")


def _read_text(text: str) -> pd.DataFrame:
    """CSV text with its delimiter sniffed: comma, semicolon, tab or pipe."""
    sample = text[:20_000]
    try:
        delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        delimiter = ","
    return pd.read_csv(io.StringIO(text), sep=delimiter, dtype=str, keep_default_na=False)


def load_orders(source: str | Path | bytes | io.IOBase) -> pd.DataFrame:
    """Read a CSV or Excel export from a path or an uploaded file's bytes.

    Every column is read as text, so a price written "Rs. 1,778" or an order id with leading
    zeros reaches ``standardise`` exactly as the store wrote it.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix.lower() in (".xlsx", ".xls"):
            return pd.read_excel(path, dtype=str).fillna("")
        payload = path.read_bytes()
    elif isinstance(source, bytes):
        payload = source
    else:
        payload = source.read()
    # Uploaded bytes carry no file name, so the format is read from the signature: xlsx files
    # are zip archives, legacy xls files are OLE compound documents.
    if payload.startswith((b"PK\x03\x04", b"\xd0\xcf\x11\xe0")):
        return pd.read_excel(io.BytesIO(payload), dtype=str).fillna("")
    return _read_text(_decode(payload))


# --------------------------------------------------------------------------------------
# Parsing values
# --------------------------------------------------------------------------------------

_NUMBER = re.compile(r"\d[\d.,\s']*\d|\d")


def _parse_number(text: str) -> float:
    """One money or quantity string to a float; NaN when there is no number in it."""
    if not text:
        return np.nan
    match = _NUMBER.search(text)
    if match is None:
        return np.nan
    digits = re.sub(r"[\s']", "", match.group())
    negative = text[: match.start()].strip().endswith("-") or (
        text.strip().startswith("(") and text.strip().endswith(")")
    )
    if "," in digits and "." in digits:
        decimal = "," if digits.rfind(",") > digits.rfind(".") else "."
        thousands = "." if decimal == "," else ","
        digits = digits.replace(thousands, "").replace(decimal, ".")
    elif "," in digits:
        # 1,778 and 12,345,678 are thousands; 6,35 is a decimal comma.
        digits = (
            digits.replace(",", "")
            if re.fullmatch(r"\d{1,3}(,\d{3})+", digits)
            else digits.replace(",", ".")
        )
    elif digits.count(".") > 1:
        digits = digits.replace(".", "")
    value = float(digits)
    return -value if negative else value


def parse_amounts(series: pd.Series) -> pd.Series:
    """Numbers from an export column, whether stored as numbers or as formatted text."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    text = series.astype("string").fillna("").str.strip()
    plain = pd.to_numeric(text, errors="coerce")
    if plain.notna().sum() == (text != "").sum():
        return plain.astype(float)
    unique = pd.Series(text.unique())
    parsed = dict(zip(unique, unique.map(_parse_number), strict=True))
    return text.map(parsed).astype(float)


def detect_currency(raw: pd.DataFrame, mapping: dict[str, str]) -> str | None:
    """ISO code from a currency column, else from symbols written into the price column."""
    if "currency" in mapping:
        codes = raw[mapping["currency"]].astype("string").str.strip().str.upper()
        codes = codes.loc[codes.fillna("") != ""]
        if len(codes):
            return str(codes.mode().iloc[0])
    for key in ("unit_price", "revenue"):
        if key not in mapping:
            continue
        sample = " ".join(raw[mapping[key]].astype(str).head(500)).lower()
        for symbol, code in CURRENCY_HINTS:
            if symbol in sample:
                return code
    return None


_OFFSET = re.compile(r"\s*(?:[+-]\d{2}:?\d{2}|Z|UTC|GMT)$", re.IGNORECASE)


def parse_dates(  # noqa: PLR0911 - one return per date convention, each named
    series: pd.Series, *, dayfirst: bool | None = None, currency: str | None = None
) -> tuple[pd.Series, str]:
    """Order dates as naive local timestamps, and the day/month convention that was used.

    The timezone offset is dropped rather than converted: an order placed at 23:30 local time
    belongs to that local day. When every date reads the same either way the convention is
    irrelevant; when both readings parse but differ, the store's currency decides (day/month
    for GBP, EUR, PKR, INR, AUD), and the upload page lets the owner change it.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        values = pd.to_datetime(series)
        if getattr(values.dt, "tz", None) is not None:
            values = values.dt.tz_localize(None)
        return values, "native"
    text = series.astype("string").fillna("").str.strip().str.replace(_OFFSET, "", regex=True)

    def attempt(day_first: bool) -> pd.Series:
        unique = pd.Series([value for value in text.unique() if value], dtype="string")
        if unique.empty:
            return pd.Series(pd.NaT, index=text.index, dtype="datetime64[ns]")
        parsed = pd.to_datetime(unique, errors="coerce", dayfirst=day_first, format="mixed")
        lookup = dict(zip(unique, pd.DatetimeIndex(parsed), strict=True))
        return pd.to_datetime(text.map(lookup))

    filled = text.loc[text != ""]
    # Year-first dates (2010-12-01) are unambiguous, but pandas will swap their month and day
    # when asked to read day-first, so they are recognised before any convention is tried.
    if len(filled) and filled.str.match(r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}").mean() > 0.95:
        return attempt(False), "year-month-day"
    if dayfirst is not None:
        return attempt(dayfirst), "day/month" if dayfirst else "month/day"
    # Otherwise the numbers decide: a first field above 12 can only be a day, a second field
    # above 12 can only be a day too.
    parts = filled.str.extract(r"^(\d{1,2})[-/.](\d{1,2})[-/.]\d{2,4}").dropna().astype(int)
    first_is_day = bool((parts[0] > 12).any()) if len(parts) else False
    second_is_day = bool((parts[1] > 12).any()) if len(parts) else False
    if first_is_day and not second_is_day:
        return attempt(True), "day/month"
    if second_is_day and not first_is_day:
        return attempt(False), "month/day"
    month_first = attempt(False)
    if parts.empty or month_first.equals(attempt(True)):
        return month_first, "unambiguous"
    if currency in DAY_FIRST_CURRENCIES:
        return attempt(True), "day/month (assumed)"
    return month_first, "month/day (assumed)"


def _customer_keys(frame: pd.DataFrame) -> pd.Series:
    """One identifier per customer: lower-cased email, else the id as written, else the phone."""
    key = frame["customer_id"].astype("string").str.strip()
    is_email = key.str.contains("@", na=False)
    key = key.where(~is_email, key.str.lower())
    key = key.where(key.fillna("") != "")
    if "phone" in frame:
        digits = frame["phone"].astype("string").str.replace(r"\D", "", regex=True)
        phone = ("phone:" + digits).where(digits.str.len().fillna(0) >= 7)
        key = key.fillna(phone)
    return key


def _minority_prefix(invoice: pd.Series, letter: str) -> pd.Series:
    """Invoices like C123 -- but only when such invoices are a minority, i.e. a convention."""
    flagged = invoice.str.fullmatch(rf"{letter}\d+", case=False).fillna(False).astype(bool)
    return flagged if 0 < flagged.mean() < 0.5 else pd.Series(False, index=invoice.index)


# --------------------------------------------------------------------------------------
# Standardising
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DataCheck:
    """What was read from the file, for the owner to confirm before any result is shown."""

    rows_read: int
    rows_used: int
    skipped: dict[str, int]
    orders: int
    customers: int
    first_order: pd.Timestamp | None
    last_order: pd.Timestamp | None
    gross_revenue: float
    refunds: float
    currency: str | None
    date_order: str
    revenue_basis: str
    warnings: tuple[str, ...] = ()

    @property
    def net_revenue(self) -> float:
        return self.gross_revenue - self.refunds

    @property
    def rows_skipped(self) -> int:
        return int(sum(self.skipped.values()))

    @property
    def lost_share(self) -> float:
        return self.rows_skipped / self.rows_read if self.rows_read else 0.0

    @property
    def acceptable(self) -> bool:
        return self.rows_read > 0 and self.lost_share <= LOSS_LIMIT


@dataclass(frozen=True)
class StandardisedOrders:
    lines: pd.DataFrame
    mapping: dict[str, str]
    customer_keys: pd.Series
    dropped_rows: int
    notes: tuple[str, ...] = ()
    check: DataCheck | None = None
    orders: pd.DataFrame | None = None

    @property
    def has_discounts(self) -> bool:
        """True when the file says which orders used a discount."""
        return self.orders is not None and bool(
            (self.orders["discount_amount"] > 0).any() or self.orders["discount_code"].notna().any()
        )

    @property
    def currency(self) -> str | None:
        return self.check.currency if self.check else None


def _blank_to_na(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
        return series
    text = series.astype("string").str.strip()
    return text.where(text.fillna("") != "")


def standardise(  # noqa: PLR0912, PLR0915 - one pass over the export, each step commented
    raw: pd.DataFrame,
    mapping: dict[str, str] | None = None,
    *,
    dayfirst: bool | None = None,
    currency: str | None = None,
) -> StandardisedOrders:
    """Map an export onto the order-line contract the features and models expect.

    Customer identifiers may be emails, ids or phone numbers; they are replaced by integer ids
    and the original key is kept alongside so results can be joined back to the client's CRM.
    """
    mapping = mapping or infer_mapping(raw.columns)
    frame = pd.DataFrame({key: _blank_to_na(raw[source]) for key, source in mapping.items()})
    frame = frame.reset_index(drop=True)
    rows_read = len(frame)
    notes: list[str] = []
    warnings: list[str] = []
    currency = currency or detect_currency(raw, mapping)

    # 1. Order-level fields are written once per order; fill them down within each order.
    frame["invoice_no"] = frame["invoice_no"].astype("string").str.strip()
    order_fields = [column for column in ORDER_LEVEL if column in frame]
    if order_fields and frame["invoice_no"].notna().any():
        grouped = frame.groupby("invoice_no", sort=False)[order_fields]
        filled = grouped.ffill()
        frame[order_fields] = filled.fillna(filled.groupby(frame["invoice_no"], sort=False).bfill())

    # 2. Values.
    frame["invoice_date"], date_order = parse_dates(
        frame["invoice_date"], dayfirst=dayfirst, currency=currency
    )
    frame["quantity"] = parse_amounts(frame["quantity"])
    if "unit_price" in frame:
        frame["unit_price"] = parse_amounts(frame["unit_price"])
        frame["revenue"] = frame["quantity"] * frame["unit_price"]
        basis = "quantity x unit price"
        if "line_discount" in frame:
            discount = parse_amounts(frame["line_discount"]).fillna(0.0).abs()
            frame["revenue"] = frame["revenue"] - discount * np.sign(frame["quantity"])
            basis += ", less line discounts"
        if "revenue" in mapping:
            notes.append("Unit price was used for line revenue; the mapped total was ignored.")
    else:
        frame["revenue"] = parse_amounts(frame["revenue"])
        basis = "line total column"
        multi = frame.groupby("invoice_no")["revenue"].agg(["size", "nunique"])
        multi = multi.loc[multi["size"] > 1]
        if len(multi) and (multi["nunique"] == 1).mean() > 0.8:
            warnings.append(
                "The value column repeats one amount on every line of an order, so it looks "
                "like an order total. Map a unit price instead, or revenue will be multiplied."
            )
    frame["customer_id"] = _customer_keys(frame)

    # 3. Rows that cannot be used, counted by the first reason that applies.
    reasons = {
        "no order id": frame["invoice_no"].isna(),
        "date not readable": frame["invoice_date"].isna(),
        "no customer email, id or phone": frame["customer_id"].isna(),
        "quantity not readable": frame["quantity"].isna(),
        "price or value not readable": frame["revenue"].isna(),
    }
    unusable = pd.Series(False, index=frame.index)
    skipped: dict[str, int] = {}
    for reason, mask in reasons.items():
        count = int((mask & ~unusable).sum())
        if count:
            skipped[reason] = count
        unusable |= mask
    frame = frame.loc[~unusable].copy()
    dropped = int(unusable.sum())
    if dropped:
        notes.append(
            f"{dropped:,} of {rows_read:,} rows could not be used: "
            + "; ".join(f"{reason} ({count:,})" for reason, count in skipped.items())
            + "."
        )

    # Order-level discounts, once the unusable rows are gone so none is copied from them.
    if "discount_amount" in frame and "unit_price" in frame:
        frame, added = _order_discount_lines(frame)
        if added:
            basis += ", less order discounts"

    # 4. Refunds and cancellations.
    invoice = frame["invoice_no"].astype(str)
    status = (
        frame["status"].astype("string").str.strip().str.lower().str.replace(r"[\s-]+", "_",
                                                                            regex=True)
        if "status" in frame
        else pd.Series("", index=frame.index, dtype="string")
    ).fillna("")  # fmt: skip
    frame["is_cancellation"] = _minority_prefix(invoice, "C") | (frame["quantity"] < 0)
    frame["is_adjustment"] = _minority_prefix(invoice, "A")
    frame.loc[frame["is_cancellation"], "quantity"] = -frame.loc[
        frame["is_cancellation"], "quantity"
    ].abs()
    frame.loc[frame["is_cancellation"], "revenue"] = -frame.loc[
        frame["is_cancellation"], "revenue"
    ].abs()
    stock = (
        frame["stock_code"].astype("string").fillna("ITEM").astype(str)
        if "stock_code" in frame
        else pd.Series("ITEM", index=frame.index)
    )
    frame["stock_code"] = stock
    frame["is_product"] = ~stock.str.upper().isin(NON_PRODUCT_STOCK_CODES)
    if "is_discount_line" in frame:
        frame["is_product"] &= ~frame["is_discount_line"].fillna(False).astype(bool)
    frame["invoice_no"] = invoice

    has_refund_lines = frame.groupby("invoice_no")["is_cancellation"].transform("any")
    full = status.isin(FULL_REFUND_STATUSES) & ~frame["is_cancellation"] & ~has_refund_lines
    refund_rows = []
    if full.any():
        mirror = frame.loc[full].copy()
        mirror["invoice_no"] = mirror["invoice_no"] + "-refund"
        mirror["quantity"] = -mirror["quantity"]
        mirror["revenue"] = -mirror["revenue"]
        mirror["is_cancellation"] = True
        refund_rows.append(mirror)
        notes.append(
            f"{frame.loc[full, 'invoice_no'].nunique():,} refunded or cancelled orders were "
            "kept as a purchase plus an offsetting refund, so they net to zero."
        )
    partial = status.isin(PARTIAL_REFUND_STATUSES) & ~frame["is_cancellation"] & ~has_refund_lines
    if partial.any():
        partial_orders = frame.loc[partial].drop_duplicates("invoice_no")
        if "refunded_amount" in frame:
            amount = parse_amounts(partial_orders["refunded_amount"]).fillna(0.0).abs()
            refund = partial_orders.assign(
                invoice_no=partial_orders["invoice_no"] + "-refund",
                stock_code="REFUND",
                is_product=False,
                quantity=-1.0,
                revenue=-amount.to_numpy(),
                is_cancellation=True,
            ).loc[amount.to_numpy() > 0]
            refund_rows.append(refund)
            notes.append(
                f"{len(partial_orders):,} partially refunded orders were netted off by their "
                "refunded amount."
            )
        else:
            warnings.append(
                f"{len(partial_orders):,} orders are partially refunded but the file has no "
                "refunded-amount column, so they are counted at full value."
            )
    if refund_rows:
        frame = pd.concat([frame, *refund_rows], ignore_index=True)

    # 5. Integer customer ids, with the original key kept for joining back.
    codes, uniques = pd.factorize(frame["customer_id"].astype(str), sort=True)
    frame["customer_id"] = pd.array(codes + 1, dtype="Int64")
    customer_keys = pd.Series(
        uniques, index=pd.RangeIndex(1, len(uniques) + 1), name="customer_key"
    )

    columns = ["customer_id", "invoice_no", "invoice_date", "stock_code", "quantity", "revenue",
               "is_cancellation", "is_adjustment", "is_product"]  # fmt: skip
    extra = [column for column in ("country", "description") if column in frame]
    lines = frame.loc[:, columns + extra].sort_values("invoice_date", kind="stable")
    lines = lines.reset_index(drop=True)
    lines["is_cancellation"] = lines["is_cancellation"].astype(bool)
    lines["is_adjustment"] = lines["is_adjustment"].astype(bool)
    lines["is_product"] = lines["is_product"].astype(bool)

    if date_order.endswith("(assumed)"):
        warnings.append(
            f"Every date could be read either way; we assumed {date_order.split(' (')[0]}. "
            "Change it if your orders are dated the other way round."
        )
    orders = _order_table(frame)
    purchases = lines.loc[~lines["is_cancellation"] & ~lines["is_adjustment"]]
    check = DataCheck(
        rows_read=rows_read,
        rows_used=rows_read - dropped,
        skipped=skipped,
        orders=int(purchases["invoice_no"].nunique()),
        customers=int(purchases["customer_id"].nunique()),
        first_order=lines["invoice_date"].min() if len(lines) else None,
        last_order=lines["invoice_date"].max() if len(lines) else None,
        gross_revenue=float(purchases["revenue"].sum()),
        refunds=float(-lines.loc[lines["is_cancellation"], "revenue"].sum()),
        currency=currency,
        date_order=date_order,
        revenue_basis=basis,
        warnings=tuple(warnings),
    )
    return StandardisedOrders(lines, mapping, customer_keys, dropped, tuple(notes), check, orders)


def _order_discount_lines(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Add one negative line per order for the part of its discount not already on its lines.

    Shopify puts a discount code's total in the order-level Discount Amount and only
    line-specific discounts in Lineitem discount, so the order's discount is the larger of the
    two and only the remainder is taken off here. Nothing is counted twice.
    """
    amount = parse_amounts(frame["discount_amount"]).fillna(0.0).abs()
    first = ~frame["invoice_no"].duplicated() & frame["invoice_no"].notna()
    order_discount = amount.where(first, 0.0)
    if "line_discount" in frame:
        line = parse_amounts(frame["line_discount"]).fillna(0.0).abs()
        on_lines = line.groupby(frame["invoice_no"]).transform("sum").fillna(0.0)
    else:
        on_lines = pd.Series(0.0, index=frame.index)
    remainder = (order_discount - on_lines).clip(lower=0.0).where(first, 0.0)
    rows = frame.loc[remainder > 0].copy()
    if rows.empty:
        return frame, 0
    rows["quantity"] = 0.0
    rows["revenue"] = -remainder.loc[rows.index]
    rows["stock_code"] = DISCOUNT_STOCK_CODE
    rows["is_discount_line"] = True
    if "unit_price" in rows:
        rows["unit_price"] = 0.0
    if "description" in rows:
        rows["description"] = "Order discount"
    frame = frame.assign(is_discount_line=False)
    return pd.concat([frame, rows], ignore_index=True), len(rows)


def _order_table(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per purchase order: who, when, what was paid, and any discount used."""
    purchases = frame.loc[~frame["is_cancellation"] & ~frame["is_adjustment"]]
    if purchases.empty:
        return pd.DataFrame(
            columns=[
                "invoice_no",
                "customer_id",
                "invoice_date",
                "order_value",
                "discount_amount",
                "discount_code",
            ]  # fmt: skip
        )
    grouped = purchases.groupby("invoice_no", sort=False)
    orders = grouped.agg(
        customer_id=("customer_id", "first"),
        invoice_date=("invoice_date", "first"),
        order_value=("revenue", "sum"),
    )
    if "discount_amount" in purchases:
        first_amount = grouped["discount_amount"].first()
        orders["discount_amount"] = parse_amounts(first_amount).fillna(0.0).abs()
    else:
        orders["discount_amount"] = 0.0
    if "line_discount" in purchases:
        on_lines = parse_amounts(purchases["line_discount"]).fillna(0.0).abs()
        on_lines = on_lines.groupby(purchases["invoice_no"]).sum()
        orders["discount_amount"] = np.maximum(orders["discount_amount"], on_lines)
    if "discount_code" in purchases:
        code = grouped["discount_code"].first().astype("string").str.strip().str.upper()
        orders["discount_code"] = code.where(code.fillna("") != "")
    else:
        orders["discount_code"] = pd.Series(pd.NA, index=orders.index, dtype="string")
    orders = orders.reset_index().sort_values("invoice_date", kind="stable")
    return orders.reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------------------


@dataclass
class ClientAnalysis:
    as_of: pd.Timestamp
    customers: pd.DataFrame
    kpis: dict[str, Any]
    probabilistic: ProbabilisticCLV | None
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    assumptions: targeting.CampaignAssumptions = field(
        default_factory=targeting.CampaignAssumptions
    )
    scenarios: pd.DataFrame = field(default_factory=pd.DataFrame)
    check: DataCheck | None = None


def _kpis(lines: pd.DataFrame) -> dict[str, Any]:
    purchases = lines.loc[~lines["is_cancellation"] & ~lines["is_adjustment"]]
    orders = purchases.groupby("invoice_no").agg(
        customer=("customer_id", "first"), value=("revenue", "sum")
    )
    per_customer = orders.groupby("customer").size()
    gross = float(purchases["revenue"].sum())
    refunds = float(-lines.loc[lines["is_cancellation"], "revenue"].sum())
    return {
        "first_order": lines["invoice_date"].min(),
        "last_order": lines["invoice_date"].max(),
        "customers": int(purchases["customer_id"].nunique()),
        "orders": int(len(orders)),
        "gross_revenue": gross,
        "refunds": refunds,
        "net_revenue": gross - refunds,
        "average_order_value": float(orders["value"].mean()) if len(orders) else float("nan"),
        "repeat_purchase_rate": float((per_customer > 1).mean())
        if len(per_customer)
        else float("nan"),
    }


def analyse(  # noqa: PLR0915 - a linear runner; each step is commented and in order
    lines: pd.DataFrame,
    bundle: ScoringBundle,
    *,
    as_of: pd.Timestamp | str | None = None,
    assumptions: targeting.CampaignAssumptions | None = None,
    customer_keys: pd.Series | None = None,
    currency: str | None = None,
) -> ClientAnalysis:
    """Score every customer in a client's order history as of ``as_of`` (default: day after the
    last order)."""
    assumptions = assumptions or targeting.CampaignAssumptions()
    as_of = (
        pd.Timestamp(as_of)
        if as_of is not None
        else (lines["invoice_date"].max().normalize() + pd.Timedelta(days=1))
    )
    features = point_in_time_features(lines, as_of)
    features = features.loc[features["frequency"] > 0].reset_index(drop=True)
    if features.empty:
        raise ValueError("No customer has a purchase before the as-of date.")

    warnings: list[str] = []
    notes = [
        "Values are this store's own: BG/NBD and Gamma-Gamma were fitted on its purchase "
        "histories, and every value is scaled by the share of past orders each customer kept.",
        "Churn risk for customers who bought in the last 90 days uses the reference "
        "retailer's LightGBM model (a transfer model); customers silent longer are scored "
        "by this store's own BG/NBD.",
    ]

    # Rescale money features to the reference range for the transferred models only.
    median_order = float(features["monetary"].median())
    scale = REFERENCE_MEDIAN_ORDER_VALUE / median_order if median_order > 0 else 1.0
    model_input = features.copy()
    for column in MONEY_FEATURES:
        model_input[column] = model_input[column] * scale
    if not 0.5 <= scale <= 2.0:
        notes.append(
            f"Order values were rescaled by {scale:.3g}x to the reference retailer's range "
            "before the transferred churn and segment models saw them; every money figure "
            "shown is in the store's own currency."
        )
    scored = bundle.score(model_input)

    probabilistic = None
    try:
        probabilistic = fit_probabilistic_clv(features)
    except (ValueError, FloatingPointError) as error:
        warnings.append(f"Probabilistic models could not be fitted on this data ({error}).")

    kept = kept_share(features)
    lapsed = scored["customer_state"].to_numpy() == "lapsed"
    if probabilistic is not None:
        own = probabilistic.score(features)
        p_buy = (1.0 - own["p_churn_bgnbd"]).clip(lower=1e-6)
        scored["p_churn"] = np.where(
            lapsed, own["p_churn_bgnbd"].to_numpy(), scored["p_churn"].to_numpy()
        )
        scored["p_alive"] = own["p_alive"].to_numpy()
        scored["expected_purchases_90d"] = own["expected_purchases"].to_numpy()
        scored["clv_bgnbd_90d"] = own["clv_bgnbd"].to_numpy() * kept
        scored["expected_revenue_90d"] = scored["clv_bgnbd_90d"]
        scored["expected_spend_if_active"] = (
            own["expected_order_value"] * own["expected_purchases"] / p_buy
        ).to_numpy() * kept
        value_source = "this store's BG/NBD x Gamma-Gamma"
    else:
        # Fallback: the reference spend model, converted back into the store's currency.
        for column in ("expected_spend_if_active", "expected_revenue_90d", "clv_bgnbd_90d"):
            scored[column] = scored[column] / scale
        value_source = "reference spend model (fallback)"
        warnings.append(
            "Values fall back to the reference retailer's spend model, which overstated "
            "revenue on another store. Treat money figures as rough."
        )
    scored["churn_source"] = np.where(lapsed, "BG/NBD (this store)", "LightGBM (transfer)")

    median_gap = float(features["avg_days_between_orders"].median())
    if np.isfinite(median_gap) and not 0.5 <= median_gap / REFERENCE_MEDIAN_GAP_DAYS <= 2.0:
        warnings.append(
            f"This store's median gap between orders is {median_gap:.0f} days against "
            f"{REFERENCE_MEDIAN_GAP_DAYS:.0f} for the reference retailer, so transferred churn "
            "probabilities for active customers are likely miscalibrated. Rank order is more "
            "reliable than the probabilities themselves until the model is retrained on this "
            "store's history."
        )
    history_days = (lines["invoice_date"].max() - lines["invoice_date"].min()).days
    if history_days < 365:
        warnings.append(
            f"Only {history_days} days of history: seasonality cannot be learned and "
            "one-time buyers dominate. Treat 90-day values as indicative."
        )

    economics = targeting.expected_profit(
        scored["p_churn"], scored["expected_spend_if_active"], assumptions, lapsed
    )
    customers = pd.concat(
        [
            features,
            scored.drop(columns=["customer_id", *MONEY_FEATURES], errors="ignore"),
            economics,
        ],
        axis=1,
    )
    customers["risk_band"] = risk_band(customers["p_churn"].to_numpy())
    customers["contact"] = customers["expected_profit"] > 0
    if customer_keys is not None:
        customers.insert(1, "customer_key", customers["customer_id"].map(customer_keys))
    scenarios = targeting.save_rate_scenarios(customers, assumptions)

    kpis = _kpis(lines)
    by_state = customers.groupby("customer_state")
    kpis.update(
        {
            "as_of": as_of,
            "currency": currency or "GBP",
            "scored_customers": len(customers),
            "active_customers": int((customers["customer_state"] == "active").sum()),
            "lapsed_customers": int((customers["customer_state"] == "lapsed").sum()),
            "expected_revenue_90d": float(customers["expected_revenue_90d"].sum()),
            "high_risk_customers": int((customers["risk_band"] == "high").sum()),
            "recommended_contacts": int(customers["contact"].sum()),
            "campaign_expected_profit": float(
                customers.loc[customers["contact"], "expected_profit"].sum()
            ),
            "contacts_by_state": by_state["contact"].sum().astype(int).to_dict(),
            "value_source": value_source,
            "value_scale": scale,
            "segment_basis": "reference retailer centroids",
        }
    )
    return ClientAnalysis(
        as_of, customers, kpis, probabilistic, warnings, notes, assumptions, scenarios
    )
