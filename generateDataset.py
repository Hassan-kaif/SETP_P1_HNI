#python generateDatasets.py --outdir ./data --seed 42

from __future__ import annotations

import argparse
import csv
import os
import random
from datetime import date

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

STUDY_END_YEAR, STUDY_END_MONTH = 2026, 10          # last reporting month = 2026-10
FIRST_ACTIVATION = (2025, 1)                        # earliest activation month
LAST_ACTIVATION = (2026, 3)                         # latest activation month
N_SITES = 40
N_GAPS = 15
TOTAL_TARGET_ENROLLMENT = 3600                      # deliberately != sum(site targets)

COUNTRY_CITIES = {
    "India":        ["Chennai", "Mumbai", "Hyderabad", "Pune", "Bengaluru"],
    "Germany":      ["Berlin", "Munich", "Hamburg", "Cologne", "Leipzig"],
    "United States": ["Boston", "Chicago", "Houston", "Atlanta", "Seattle"],
    "Brazil":       ["Sao Paulo", "Rio de Janeiro", "Curitiba", "Recife", "Porto Alegre"],
    "Japan":        ["Tokyo", "Osaka", "Nagoya", "Fukuoka", "Sapporo"],
    "Poland":       ["Warsaw", "Krakow", "Gdansk", "Wroclaw", "Poznan"],
    "Spain":        ["Madrid", "Barcelona", "Valencia", "Seville", "Bilbao"],
    "South Africa": ["Cape Town", "Johannesburg", "Durban", "Pretoria", "Gqeberha"],
}

NAME_PREFIX = ["Marina", "Riverside", "Northside", "Cedar Park", "Lakeview",
               "Summit", "Greenfield", "Harbour", "Westgate", "Crestwood"]
NAME_SUFFIX = ["Research Centre", "Clinical Unit", "Medical Institute",
               "Health Campus", "Trial Site"]

SITE_TYPES = ["Hospital", "Clinic", "Academic Center", "Private Practice"]
SITE_STATUS = ["Active", "Active", "Active", "Enrolling", "On Hold", "Closed"]

VALID_ACTIONS = {
    "Patient Outreach":     (900, 2600, 7, 30),     # cost_min, cost_max, dur_min, dur_max
    "CRA Visit":            (1500, 3200, 1, 5),
    "Protocol Training":    (700, 1800, 1, 4),
    "Advertising Campaign": (2000, 6000, 14, 60),
    "Referral Network":     (1200, 4000, 10, 45),
    "Staff Augmentation":   (2500, 8000, 20, 90),
}

PLANTED: list[dict] = []     # manifest rows


def log_error(file: str, row_ref: str, error_type: str, detail: str) -> None:
    PLANTED.append({
        "file": file, "row_reference": row_ref,
        "error_type": error_type, "detail": detail,
    })


# --------------------------------------------------------------------------
# Month helpers (months stored as YYYY-MM strings)
# --------------------------------------------------------------------------

def month_index(year: int, month: int) -> int:
    return year * 12 + (month - 1)


def index_to_month(idx: int) -> str:
    return f"{idx // 12:04d}-{idx % 12 + 1:02d}"


def month_str_to_index(m: str) -> int:
    y, mo = m.split("-")
    return month_index(int(y), int(mo))


def month_range(start_idx: int, end_idx: int) -> list[str]:
    return [index_to_month(i) for i in range(start_idx, end_idx + 1)]


def write_csv(path: str, header: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"  wrote {os.path.basename(path):<24} {len(rows):>5} data rows")


# --------------------------------------------------------------------------
# 1. sites.csv
# --------------------------------------------------------------------------

def build_sites(rng: random.Random) -> tuple[list[list], list[dict]]:
    """Return (csv_rows, clean_site_registry)."""
    header_rows: list[list] = []
    registry: list[dict] = []

    start_idx = month_index(*FIRST_ACTIVATION)
    end_idx = month_index(*LAST_ACTIVATION)
    span = end_idx - start_idx

    countries = list(COUNTRY_CITIES.keys())
    i = 0
    for c_pos, country in enumerate(countries):
        for city_pos, city in enumerate(COUNTRY_CITIES[country]):
            site_id = f"S{i + 1:03d}"
            act_idx = start_idx + round(i * span / (N_SITES - 1))
            act_year, act_month = act_idx // 12, act_idx % 12 + 1
            act_day = rng.randint(1, 28)
            activation = date(act_year, act_month, act_day).isoformat()

            site = {
                "site_id": site_id,
                "site_name": f"{NAME_PREFIX[(i * 3) % len(NAME_PREFIX)]} "
                             f"{NAME_SUFFIX[(i * 7) % len(NAME_SUFFIX)]}",
                "country": country,
                "city": city,
                "site_type": rng.choice(SITE_TYPES),
                "activation_date": activation,
                "target_enrollment": rng.randint(60, 130),
                "status": rng.choice(SITE_STATUS),
                "_activation_idx": month_index(act_year, act_month),
            }
            registry.append(site)
            i += 1

    # ---- deterministic copy used by downstream generators (stays clean) ----
    clean_registry = [dict(s) for s in registry]

    # ---------------- PLANTED ERRORS (4 affected rows) ----------------
    # 1. missing city
    registry[11]["city"] = ""
    log_error("sites.csv", registry[11]["site_id"], "missing_city",
              "city field is empty")

    # 2. negative target_enrollment
    registry[23]["target_enrollment"] = -45
    log_error("sites.csv", registry[23]["site_id"], "negative_target_enrollment",
              "target_enrollment = -45")

    # 3. impossible activation date
    registry[30]["activation_date"] = "2025-13-40"
    log_error("sites.csv", registry[30]["site_id"], "impossible_date",
              "activation_date = 2025-13-40 (month 13, day 40)")

    cols = ["site_id", "site_name", "country", "city", "site_type",
            "activation_date", "target_enrollment", "status"]
    for s in registry:
        header_rows.append([s[c] for c in cols])

    # 4. duplicate site_id (appended as an extra conflicting row)
    dup_src = registry[6]
    header_rows.append([
        dup_src["site_id"], "Harbour Clinical Unit", "Spain", "Valencia",
        "Clinic", "2025-05-12", 85, "Active",
    ])
    log_error("sites.csv", dup_src["site_id"], "duplicate_site_id",
              "site_id repeated with conflicting attributes")

    return header_rows, clean_registry


# --------------------------------------------------------------------------
# 2. monthly_enrollment.csv
# --------------------------------------------------------------------------

def simulate_month(rng: random.Random, tenure: int, capacity: float) -> tuple[int, int, int, int]:
    """Return (screened, screen_failures, enrolled, dropouts) that always satisfy
    screen_failures + enrolled <= screened."""
    ramp = min(1.0, 0.35 + 0.18 * tenure)
    screened = max(0, int(round(rng.gauss(capacity * ramp, 1.8))))
    if screened == 0:
        return 0, 0, 0, 0
    fail_rate = min(0.65, max(0.10, rng.gauss(0.32, 0.10)))
    screen_failures = int(round(screened * fail_rate))
    remaining = screened - screen_failures
    pending = rng.randint(0, 1) if remaining > 1 else 0
    enrolled = max(0, remaining - pending)
    dropouts = rng.choice([0, 0, 0, 0, 1]) if tenure > 2 else 0
    return screened, screen_failures, enrolled, dropouts


def build_monthly_enrollment(rng: random.Random,
                             sites: list[dict]) -> tuple[list[list], dict[str, list[str]]]:
    end_idx = month_index(STUDY_END_YEAR, STUDY_END_MONTH)
    rows: list[list] = []
    site_months: dict[str, list[str]] = {}

    for s in sites:
        capacity = max(2.0, s["target_enrollment"] / 14.0)
        months = month_range(s["_activation_idx"], end_idx)
        site_months[s["site_id"]] = months
        for tenure, m in enumerate(months):
            sc, sf, en, dr = simulate_month(rng, tenure, capacity)
            rows.append([s["site_id"], m, sc, sf, en, dr])

    # ---------------- GAPS: remove 15 interior months ----------------
    eligible = [i for i, r in enumerate(rows)
                if r[1] != site_months[r[0]][0] and r[1] != site_months[r[0]][-1]]
    gap_idx = sorted(rng.sample(eligible, N_GAPS), reverse=True)
    for i in gap_idx:
        sid, mon = rows[i][0], rows[i][1]
        log_error("monthly_enrollment.csv", f"{sid}|{mon}", "missing_month_gap",
                  "row removed - pipeline must impute zeros and flag")
        rows.pop(i)

    # ---------------- PLANTED ERRORS (22 rows) ----------------
    valid_ids = [s["site_id"] for s in sites]

    # a) duplicate (site_id, month) x4
    for i in rng.sample(range(len(rows)), 4):
        src = rows[i]
        rows.append([src[0], src[1], src[2] + 2, src[3], src[4] + 1, src[5]])
        log_error("monthly_enrollment.csv", f"{src[0]}|{src[1]}",
                  "duplicate_site_month", "conflicting duplicate composite key")

    # b) unknown site_id x3
    for ghost, mon in [("S099", "2025-06"), ("S098", "2026-01"), ("S097", "2026-07")]:
        rows.append([ghost, mon, 9, 3, 5, 0])
        log_error("monthly_enrollment.csv", f"{ghost}|{mon}", "unknown_site_id",
                  "site_id not present in sites.csv")

    # c) negative enrolled x4
    for i in rng.sample(range(len(rows) - 7), 4):
        rows[i][4] = -rng.randint(1, 6)
        log_error("monthly_enrollment.csv", f"{rows[i][0]}|{rows[i][1]}",
                  "negative_enrolled", f"enrolled = {rows[i][4]}")

    # d) screen_failures + enrolled > screened x4
    for i in rng.sample(range(len(rows) - 7), 4):
        rows[i][2] = 4
        rows[i][3] = 5
        rows[i][4] = 6
        log_error("monthly_enrollment.csv", f"{rows[i][0]}|{rows[i][1]}",
                  "funnel_inconsistency", "screen_failures + enrolled > screened")

    # e) wrong month format x4
    for i in rng.sample(range(len(rows) - 7), 4):
        rows[i][1] = rows[i][1].replace("-", "/")
        log_error("monthly_enrollment.csv", f"{rows[i][0]}|{rows[i][1]}",
                  "bad_month_format", "month uses YYYY/MM instead of YYYY-MM")

    # f) month before site activation x3
    for sid in rng.sample(valid_ids, 3):
        site = next(s for s in sites if s["site_id"] == sid)
        bad_month = index_to_month(site["_activation_idx"] - 2)
        rows.append([sid, bad_month, 5, 2, 3, 0])
        log_error("monthly_enrollment.csv", f"{sid}|{bad_month}",
                  "month_before_activation", "reporting month precedes activation_date")

    rng.shuffle(rows)
    return rows, site_months


# --------------------------------------------------------------------------
# 3. site_interventions.csv
# --------------------------------------------------------------------------

def build_interventions(rng: random.Random,
                        sites: list[dict],
                        site_months: dict[str, list[str]]) -> list[list]:
    records: list[dict] = []
    used_keys: set[tuple[str, str]] = set()

    for s in sites:
        for tenure, m in enumerate(site_months[s["site_id"]]):
            if tenure == 0:
                continue                                  # no action in activation month
            if rng.random() > 0.42:
                continue
            action = rng.choice(list(VALID_ACTIONS.keys()))
            cmin, cmax, dmin, dmax = VALID_ACTIONS[action]
            records.append({
                "site_id": s["site_id"], "month": m, "action_type": action,
                "cost_usd": rng.randrange(cmin, cmax, 50),
                "duration_days": rng.randint(dmin, dmax),
            })
            used_keys.add((s["site_id"], m))

    records.sort(key=lambda r: (r["month"], r["site_id"]))

    # ---------------- PLANTED ERRORS (10 rows) ----------------
    bad: list[dict] = []

    # a) unknown action_type x3
    for act in ["Phone Call", "Email Blast", "Newsletter Drop"]:
        src = rng.choice(records)
        bad.append({"site_id": src["site_id"], "month": "2026-05",
                    "action_type": act, "cost_usd": 400, "duration_days": 2})
        log_error("site_interventions.csv", f"{src['site_id']}|2026-05",
                  "unknown_action_type", f"action_type = '{act}' not in approved set")

    # b) negative cost_usd x2
    for i in rng.sample(range(len(records)), 2):
        records[i]["cost_usd"] = -abs(records[i]["cost_usd"])
        log_error("site_interventions.csv",
                  f"{records[i]['site_id']}|{records[i]['month']}",
                  "negative_cost", f"cost_usd = {records[i]['cost_usd']}")

    # c) unknown site_id x2
    for ghost, mon in [("S099", "2025-09"), ("S101", "2026-02")]:
        bad.append({"site_id": ghost, "month": mon, "action_type": "CRA Visit",
                    "cost_usd": 2100, "duration_days": 3})
        log_error("site_interventions.csv", f"{ghost}|{mon}", "unknown_site_id",
                  "site_id not present in sites.csv")

    # d) duplicate (site_id, month) x3
    for src in rng.sample(records, 3):
        bad.append({"site_id": src["site_id"], "month": src["month"],
                    "action_type": "Protocol Training",
                    "cost_usd": 1100, "duration_days": 2})
        log_error("site_interventions.csv", f"{src['site_id']}|{src['month']}",
                  "duplicate_site_month", "two actions logged for same site-month")

    all_recs = records + bad
    rng.shuffle(all_recs)

    rows = []
    for n, r in enumerate(all_recs, start=1):
        rows.append([f"I{n:04d}", r["site_id"], r["month"],
                     r["action_type"], r["cost_usd"], r["duration_days"]])
    return rows


# --------------------------------------------------------------------------
# 4. study_info.csv
# --------------------------------------------------------------------------

def build_study_info() -> list[list]:
    return [["ST-001", "CARDIO-PRIME Trial", "Phase III",
             "2025-01-01", "2027-06-30", TOTAL_TARGET_ENROLLMENT]]


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Generate synthetic clinical trial datasets.")
    ap.add_argument("--outdir", default="./data", help="output directory")
    ap.add_argument("--seed", type=int, default=42, help="random seed")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    rng = random.Random(args.seed)
    print(f"Generating datasets in '{args.outdir}' (seed={args.seed})")

    site_rows, sites = build_sites(rng)
    write_csv(os.path.join(args.outdir, "sites.csv"),
              ["site_id", "site_name", "country", "city", "site_type",
               "activation_date", "target_enrollment", "status"], site_rows)

    enr_rows, site_months = build_monthly_enrollment(rng, sites)
    write_csv(os.path.join(args.outdir, "monthly_enrollment.csv"),
              ["site_id", "month", "screened", "screen_failures", "enrolled", "dropouts"],
              enr_rows)

    iv_rows = build_interventions(rng, sites, site_months)
    write_csv(os.path.join(args.outdir, "site_interventions.csv"),
              ["intervention_id", "site_id", "month", "action_type",
               "cost_usd", "duration_days"], iv_rows)

    write_csv(os.path.join(args.outdir, "study_info.csv"),
              ["study_id", "study_name", "phase", "start_date",
               "planned_end_date", "total_target_enrollment"], build_study_info())

    with open(os.path.join(args.outdir, "planted_errors.csv"), "w",
              newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "row_reference", "error_type", "detail"])
        w.writeheader()
        w.writerows(PLANTED)
    print(f"  wrote {'planted_errors.csv':<24} {len(PLANTED):>5} data rows")

    site_target_sum = sum(s["target_enrollment"] for s in sites)
    print("\nReconciliation reference")
    print(f"  sum(site target_enrollment) = {site_target_sum}")
    print(f"  study total_target_enrollment = {TOTAL_TARGET_ENROLLMENT}")
    print(f"  variance = {site_target_sum - TOTAL_TARGET_ENROLLMENT} "
          f"(expected to be flagged by the reconciliation check)")


if __name__ == "__main__":
    main()