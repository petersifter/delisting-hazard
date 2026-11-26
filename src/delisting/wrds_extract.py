from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path
from typing import Any

import pandas as pd
import wrds

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"

# no status-flag filters: they would drop halted and delisting securities
CIZ_UNIVERSE = """
      b.sharetype = 'NS' and b.securitytype = 'EQTY'
  and b.securitysubtype = 'COM' and b.usincflg = 'Y'
"""


def query(db: wrds.Connection, sql: str) -> pd.DataFrame:
    """db.raw_sql fails under pandas 3 (wrds pins sqlalchemy<2), so use the DBAPI connection."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="pandas only supports SQLAlchemy")
        return pd.read_sql_query(sql, db.connection.connection)


def crsp_monthly(db: wrds.Connection) -> pd.DataFrame:
    return query(
        db,
        f"""
        select a.permno, a.permco, a.mthcaldt, a.mthret, a.mthretx, a.mthprc,
               a.mthvol, a.mthcap, a.shrout, a.mthdelflg, a.mthretflg,
               b.siccd, b.naics, b.ticker, b.issuernm, b.issuertype, b.primaryexch,
               b.delactiontype, b.delstatustype, b.delreasontype, b.securityenddt
        from crsp.msf_v2 as a
        join crsp.stksecurityinfohist as b
          on a.permno = b.permno
         and b.secinfostartdt <= a.mthcaldt and a.mthcaldt <= b.secinfoenddt
        where {CIZ_UNIVERSE}
        """,
    )


def crsp_delist(db: wrds.Connection) -> pd.DataFrame:
    return query(
        db,
        """
        select permno, permco, delistingdt, delactiontype, delstatustype,
               delreasontype, delret, deldtprc, delnextdt
        from crsp.stkdelists
        """,
    )


EXTRACTS: dict[str, tuple[Any, str]] = {
    "crsp_delist": (crsp_delist, "crsp_delisting_information.csv.gz"),
    "crsp_monthly": (crsp_monthly, "crsp_monthly_stock_file.csv.gz"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download WRDS tables to data/raw/")
    parser.add_argument("names", nargs="*", help="extracts to run")
    parser.add_argument("--all", action="store_true", help="run every extract")
    parser.add_argument("--force", action="store_true", help="download again if the file exists")
    parser.add_argument("--username", help="WRDS username (password comes from .pgpass)")
    args = parser.parse_args()

    names = list(EXTRACTS) if args.all else args.names
    if not names:
        parser.error("nothing to download")
    unknown = [n for n in names if n not in EXTRACTS]
    if unknown:
        parser.error(f"unknown extract(s): {', '.join(unknown)}")

    RAW.mkdir(parents=True, exist_ok=True)
    db = wrds.Connection(wrds_username=args.username) if args.username else wrds.Connection()
    try:
        for name in names:
            pull, filename = EXTRACTS[name]
            path = RAW / filename
            if path.exists() and not args.force:
                print(f"{name}: {filename} exists, skipping")
                continue
            t0 = time.time()
            df = pull(db)
            df.to_csv(path, index=False, compression="gzip")
            print(f"{name}: {len(df):,} rows to {filename} in {time.time() - t0:.0f}s")
    finally:
        db.close()


if __name__ == "__main__":
    main()
