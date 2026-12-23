"""
CARDIO-PRIME synthetic source-file generator -- LARGE SCALE EDITION.

Generates sites.csv, monthly_enrollment.csv, site_interventions.csv, study_info.csv
with configurable volume, Normal-distribution signal (regression-trainable),
and planted errors covering ALL 24 Silver validation rules.

Change SCALE in CONFIG to resize the whole dataset.
"""

import csv
import math
import random
from datetime import date

import numpy as np

# ======================================================================
# CONFIG  -- change these to resize the dataset
# ======================================================================
CONFIG = {
    "SEED": 20261223,
    "OUT_DIR": ".",

    # ---- volume ----
    "N_VALID_SITES": 150,                      # 40 -> 150
    "TARGET_VALID_ENROLLMENT_ROWS": 5000,      # 1045 -> 5000
    "TARGET_VALID_INTERVENTIONS": 1200,        # 334 -> 1200
    "N_GAP_MONTHS": 70,                        # E-07 zero-fill flags

    # ---- study window ----
    "START_YEAR": 2022,
    "START_MONTH": 1,
    "END_YEAR": 2026,
    "END_MONTH": 10,

    # ---- behaviour ----
    "FORCE_T03_PASS": True,       # True = total_target == sum(valid targets)
    "TRIP_T03_WARNING": False,    # True = deliberately mismatch to test warning path
    "RUN_REGRESSION_CHECK": True, # prints OLS R^2 sanity check at the end
}

# error counts scale automatically with site count
_SCALE = CONFIG["N_VALID_SITES"] / 40.0

ERRORS = {
    # sites  (~90 bad rows at 150 sites)
    "S01_dup_id":        int(round(4 * _SCALE)),
    "S02_missing_city":  int(round(4 * _SCALE)),
    "S03_bad_country":   int(round(4 * _SCALE)),
    "S04_bad_type":      int(round(4 * _SCALE)),
    "S05_bad_date":      int(round(4 * _SCALE)),
    "S06_bad_target":    int(round(4 * _SCALE)),
    "S07_bad_status":    int(round(4 * _SCALE)),

    # monthly_enrollment (~275 bad rows)
    "E01_orphan":        50,
    "E02_bad_month":     40,
    "E03_dup_key":       60,
    "E04_negative":      35,
    "E05_sum_violation": 40,
    "E06_before_act":    50,

    # site_interventions (~200 bad rows)
    "I01_bad_id":        20,
    "I02_orphan":        30,
    "I03_bad_action":    40,
    "I04_bad_cost":      30,
    "I05_bad_duration":  20,
    "I06_before_act":    20,
    "I07_dup_key":       40,
}

SEED = CONFIG["SEED"]
OUT = CONFIG["OUT_DIR"]
random.seed(SEED)
rng = np.random.default_rng(SEED)

N_SITES = CONFIG["N_VALID_SITES"]
BASE_YEAR = CONFIG["START_YEAR"]
LAST_MONTH_IDX = ((CONFIG["END_YEAR"] - BASE_YEAR) * 12 + CONFIG["END_MONTH"]) - 1
N_MONTHS = LAST_MONTH_IDX + 1


# ======================================================================
# Reference domains
# ======================================================================
COUNTRIES = ["India", "Germany", "USA", "UK", "Brazil", "Spain", "Poland", "Japan"]
CITIES = {
    "India":   ["Mumbai", "Chennai", "Hyderabad", "Pune", "Bengaluru", "Kolkata"],
    "Germany": ["Berlin", "Munich", "Hamburg", "Cologne", "Frankfurt"],
    "USA":     ["Boston", "Houston", "Chicago", "Seattle", "Atlanta", "Denver"],
    "UK":      ["London", "Manchester", "Leeds", "Bristol", "Glasgow"],
    "Brazil":  ["Sao Paulo", "Rio de Janeiro", "Curitiba", "Recife"],
    "Spain":   ["Madrid", "Barcelona", "Valencia", "Seville"],
    "Poland":  ["Warsaw", "Krakow", "Gdansk", "Wroclaw"],
    "Japan":   ["Tokyo", "Osaka", "Nagoya", "Fukuoka"],
}
SITE_TYPES = ["Hospital", "Clinic", "Research Centre"]
ACTION_TYPES = ["Patient Outreach", "CRA Visit", "Site Training"]


def month_str(idx: int) -> str:
    y, m = divmod(idx, 12)
    return f"{BASE_YEAR + y}-{m + 1:02d}"


def month_idx(ms: str) -> int:
    y, m = ms.split("-")
    return (int(y) - BASE_YEAR) * 12 + int(m) - 1


# ======================================================================
# 1. sites.csv
# ======================================================================
quality = rng.normal(0.0, 1.0, N_SITES)
targets = np.clip(np.round(rng.normal(95, 30, N_SITES) + 8 * quality), 36, 155).astype(int)

# activation spread across the window: N(mean=35% of window, sd=25% of window)
act_off = np.clip(
    np.round(rng.normal(N_MONTHS * 0.35, N_MONTHS * 0.25, N_SITES)),
    0, N_MONTHS - 8
).astype(int)
act_off[0] = 0                       # earliest site activates in month 1
act_off[1] = N_MONTHS - 8            # latest site

valid_sites = []
for i in range(N_SITES):
    country = COUNTRIES[i % len(COUNTRIES)]
    city = random.choice(CITIES[country])
    stype = SITE_TYPES[int(abs(rng.normal(0, 1)) * 1.3) % 3]

    y, m = divmod(int(act_off[i]), 12)
    act = date(BASE_YEAR + y, m + 1, random.randint(1, 28))

    status = "Closed" if (quality[i] < -0.85 and random.random() < 0.55) else "Active"

    valid_sites.append({
        "site_id": f"S{i + 1:03d}",
        "site_name": f"{city} {stype} {i + 1:03d}",
        "country": country,
        "city": city,
        "site_type": stype,
        "activation_date": act.isoformat(),
        "target_enrollment": int(targets[i]),
        "status": status,
        "_q": float(quality[i]),
        "_act_idx": int(act_off[i]),
    })

SITE_COLS = ["site_id", "site_name", "country", "city", "site_type",
             "activation_date", "target_enrollment", "status"]

TOTAL_TARGET = int(sum(s["target_enrollment"] for s in valid_sites))
if CONFIG["TRIP_T03_WARNING"]:
    TOTAL_TARGET -= 250          # deliberate mismatch -> T-03 warning fires

# ---------------------- planted site errors ----------------------
bad_sites = []
next_bad_site = N_SITES + 1


def site_shell(**over):
    global next_bad_site
    country = COUNTRIES[next_bad_site % len(COUNTRIES)]
    row = {
        "site_id": f"S{next_bad_site:03d}",
        "site_name": f"Site {next_bad_site}",
        "country": country,
        "city": random.choice(CITIES[country]),
        "site_type": random.choice(SITE_TYPES),
        "activation_date": date(BASE_YEAR + random.randint(0, 3),
                                random.randint(1, 12),
                                random.randint(1, 28)).isoformat(),
        "target_enrollment": random.randint(40, 150),
        "status": "Active",
    }
    next_bad_site += 1
    row.update(over)
    return row


# S-01 duplicates (originals written first -> "keep first" survives)
for src in random.sample(valid_sites, ERRORS["S01_dup_id"]):
    d = {k: src[k] for k in SITE_COLS}
    d["site_name"] = src["site_name"] + " (Annex)"
    bad_sites.append(d)

# S-02 missing site_name / city
for k in range(ERRORS["S02_missing_city"]):
    bad_sites.append(site_shell(city="") if k % 2 == 0 else site_shell(site_name=""))

# S-03 invalid country
for k in range(ERRORS["S03_bad_country"]):
    bad_sites.append(site_shell(
        country=["South Africa", "Korea", "Mexico", "Russia"][k % 4], city="Unknown"))

# S-04 invalid site_type
for k in range(ERRORS["S04_bad_type"]):
    bad_sites.append(site_shell(
        site_type=["Private Practice", "Pharmacy", "Mobile Unit"][k % 3]))

# S-05 impossible / out-of-range activation_date
_bad_dates = ["2026-02-30", "2021-13-01", "2027-09-31", "not-a-date",
              "2027-01-15", "2020-06-10", "", "31-12-2025"]
for k in range(ERRORS["S05_bad_date"]):
    bad_sites.append(site_shell(activation_date=_bad_dates[k % len(_bad_dates)]))

# S-06 target out of 20..300
_bad_targets = [-25, -1, -300, 0, 5, 450, 1000, 19]
for k in range(ERRORS["S06_bad_target"]):
    bad_sites.append(site_shell(target_enrollment=_bad_targets[k % len(_bad_targets)]))

# S-07 invalid status
_bad_status = ["On Hold", "Not Enrolled", "Pending", "Suspended", "ACTIVE?", ""]
for k in range(ERRORS["S07_bad_status"]):
    bad_sites.append(site_shell(status=_bad_status[k % len(_bad_status)]))

with open(f"{OUT}/sites.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=SITE_COLS)
    w.writeheader()
    for s in valid_sites:
        w.writerow({k: s[k] for k in SITE_COLS})
    random.shuffle(bad_sites)
    w.writerows(bad_sites)


# ======================================================================
# 2. site_interventions.csv   (built first -- feeds the enrollment model)
# ======================================================================
TARGET_IV = CONFIG["TARGET_VALID_INTERVENTIONS"]
per_site = TARGET_IV / float(N_SITES)

valid_iv = []
iv_lookup = set()

for s in valid_sites:
    lo, hi = max(s["_act_idx"] + 1, 1), LAST_MONTH_IDX - 1
    if lo > hi:
        continue
    n = int(np.clip(round(rng.normal(per_site, per_site * 0.35)), 1, hi - lo + 1))
    for mi in sorted(random.sample(range(lo, hi + 1), n)):
        atype = ACTION_TYPES[int(abs(rng.normal(0, 1)) * 1.4) % 3]
        base = {"Patient Outreach": 2050, "CRA Visit": 1750, "Site Training": 2300}[atype]
        valid_iv.append({
            "intervention_id": None,
            "site_id": s["site_id"],
            "month": month_str(mi),
            "action_type": atype,
            "cost_usd": int(np.clip(round(rng.normal(base, 380)), 520, 4950)),
            "duration_days": int(np.clip(round(rng.normal(9, 4.5)), 1, 30)),
        })
        iv_lookup.add((s["site_id"], mi))

# trim down to the exact target
random.shuffle(valid_iv)
while len(valid_iv) > TARGET_IV:
    r = valid_iv.pop()
    iv_lookup.discard((r["site_id"], month_idx(r["month"])))

valid_iv.sort(key=lambda r: (r["site_id"], r["month"]))
for n, r in enumerate(valid_iv, start=1):
    r["intervention_id"] = f"I{n:04d}"
next_iid = len(valid_iv) + 1

# ------------------ planted intervention errors ------------------
bad_iv = []


def iv_row(site_id, month, atype="CRA Visit", cost=1800, dur=7, iid=None):
    global next_iid
    row = {
        "intervention_id": iid if iid is not None else f"I{next_iid:04d}",
        "site_id": site_id, "month": month, "action_type": atype,
        "cost_usd": cost, "duration_days": dur,
    }
    if iid is None:
        next_iid += 1
    return row


# I-01 malformed / duplicate / null intervention_id
_bad_ids = ["INT-55", "I123", "I12345", "", "i0007", "X0042"]
for k in range(ERRORS["I01_bad_id"]):
    src = random.choice(valid_iv)
    iid = src["intervention_id"] if k % 3 == 0 else _bad_ids[k % len(_bad_ids)]
    bad_iv.append(iv_row(src["site_id"], month_str(random.randint(1, LAST_MONTH_IDX)), iid=iid))

# I-02 orphan site_id
for k in range(ERRORS["I02_orphan"]):
    bad_iv.append(iv_row(f"S{random.randint(900, 999)}",
                         month_str(random.randint(5, LAST_MONTH_IDX))))

# I-03 invalid action_type
_bad_actions = ["Phone Call", "Staff Augmentation", "Referral Network", "Email Blast"]
for k in range(ERRORS["I03_bad_action"]):
    src = random.choice(valid_iv)
    bad_iv.append(iv_row(src["site_id"], src["month"],
                         atype=_bad_actions[k % len(_bad_actions)]))

# I-04 cost outside 500..5000
_bad_costs = [-500, -1500, 0, 120, 7500, 99999, 499, 5001]
for k in range(ERRORS["I04_bad_cost"]):
    src = random.choice(valid_iv)
    bad_iv.append(iv_row(src["site_id"], src["month"],
                         cost=_bad_costs[k % len(_bad_costs)]))

# I-05 duration outside 1..30
_bad_dur = [0, -3, 45, 90, 31, -1]
for k in range(ERRORS["I05_bad_duration"]):
    src = random.choice(valid_iv)
    bad_iv.append(iv_row(src["site_id"], src["month"], dur=_bad_dur[k % len(_bad_dur)]))

# I-06 month before site activation (or malformed month)
_late = [s for s in valid_sites if s["_act_idx"] >= 10]
for k in range(ERRORS["I06_before_act"]):
    s = random.choice(_late)
    m = month_str(max(0, s["_act_idx"] - random.randint(2, 9))) if k % 4 else "2024/07"
    bad_iv.append(iv_row(s["site_id"], m))

# I-07 duplicate (site_id, month)
for src in random.sample(valid_iv, ERRORS["I07_dup_key"]):
    bad_iv.append(iv_row(src["site_id"], src["month"],
                         atype=src["action_type"], cost=src["cost_usd"],
                         dur=src["duration_days"]))

IV_COLS = ["intervention_id", "site_id", "month", "action_type", "cost_usd", "duration_days"]
with open(f"{OUT}/site_interventions.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=IV_COLS)
    w.writeheader()
    w.writerows(valid_iv)
    random.shuffle(bad_iv)
    w.writerows(bad_iv)


# ======================================================================
# 3. monthly_enrollment.csv
# ======================================================================
TYPE_F = {"Hospital": 1.0, "Research Centre": 0.5, "Clinic": 0.0}
TARGET_EN = CONFIG["TARGET_VALID_ENROLLMENT_ROWS"]
N_GAPS = CONFIG["N_GAP_MONTHS"]

# build the full panel
panel_by_site = {}
for s in valid_sites:
    start = s["_act_idx"]
    end = LAST_MONTH_IDX
    if s["status"] == "Closed":
        end = max(start, LAST_MONTH_IDX - int(np.clip(round(rng.normal(9, 4)), 1, 20)))
    panel_by_site[s["site_id"]] = list(range(start, end + 1))

total_rows = sum(len(v) for v in panel_by_site.values())
need = TARGET_EN + N_GAPS

# trim the longest series until the panel matches the requested size
while total_rows > need:
    biggest = max(panel_by_site, key=lambda k: len(panel_by_site[k]))
    if len(panel_by_site[biggest]) <= 6:
        break
    panel_by_site[biggest].pop()
    total_rows -= 1

# or extend backwards is not allowed (E-06), so extend by adding sites' tails
if total_rows < need:
    print(f"[warn] panel only {total_rows} rows; "
          f"increase N_VALID_SITES or widen the study window to reach {need}.")

panel = [(s, mi) for s in valid_sites for mi in panel_by_site[s["site_id"]]]
panel.sort(key=lambda t: (t[0]["site_id"], t[1]))

valid_rows = []
for s, mi in panel:
    tenure = mi - s["_act_idx"]
    has_iv = 1 if (s["site_id"], mi) in iv_lookup else 0

    mu = (1.20
          + 0.0180 * s["target_enrollment"]
          + 0.9500 * has_iv
          + 0.6000 * TYPE_F[s["site_type"]]
          - 0.0350 * min(tenure, 48)
          + 0.4000 * s["_q"])

    screened = int(np.clip(round(mu + rng.normal(0, 1.10)), 0, 13))
    sf = int(np.clip(round(0.33 * screened + rng.normal(0, 0.80)), 0, min(5, screened)))
    enrolled = int(np.clip(round(0.62 * (screened - sf) + rng.normal(0, 0.70)),
                           0, min(7, screened - sf)))
    dropouts = int(np.clip(round(0.10 * enrolled + rng.normal(0, 0.45)), 0, 2))

    valid_rows.append({
        "site_id": s["site_id"], "month": month_str(mi),
        "screened": screened, "screen_failures": sf,
        "enrolled": enrolled, "dropouts": dropouts,
    })

# ---- E-07: punch interior gaps (flag + zero-fill, never reject) ----
by_site = {}
for idx, r in enumerate(valid_rows):
    by_site.setdefault(r["site_id"], []).append(idx)

eligible = [k for k, v in by_site.items() if len(v) >= 10]
gap_idx, gap_sites = set(), set()
for sid in random.sample(eligible, min(N_GAPS, len(eligible))):
    gap_idx.add(random.choice(by_site[sid][3:-3]))
    gap_sites.add(sid)

valid_rows = [r for i, r in enumerate(valid_rows) if i not in gap_idx]

# ------------------- planted enrollment errors -------------------
bad_en = []


def en_row(site_id, month, sc=6, sf=2, en=3, dr=0):
    return {"site_id": site_id, "month": month, "screened": sc,
            "screen_failures": sf, "enrolled": en, "dropouts": dr}


# E-01 orphan site_id
for k in range(ERRORS["E01_orphan"]):
    bad_en.append(en_row(f"S{random.randint(900, 999)}",
                         month_str(random.randint(3, LAST_MONTH_IDX))))

# E-02 malformed month
_bad_months = ["2024/05", "Feb-2024", "2024-13", "202405", "2024-00", "15-2024",
               "2024-5", "MAY2024", "2024-22", "unknown", "", "2024-02-15"]
for k in range(ERRORS["E02_bad_month"]):
    bad_en.append(en_row(random.choice(valid_sites)["site_id"],
                         _bad_months[k % len(_bad_months)]))

# E-03 duplicate (site_id, month)
for src in random.sample(valid_rows, ERRORS["E03_dup_key"]):
    bad_en.append(dict(src))

# E-04 negative / non-integer counts
for k in range(ERRORS["E04_negative"]):
    s = random.choice(valid_sites)
    m = month_str(random.randint(s["_act_idx"], LAST_MONTH_IDX))
    if k % 3 == 0:
        bad_en.append(en_row(s["site_id"], m, 7, 2, -random.randint(1, 4), 0))
    elif k % 3 == 1:
        bad_en.append(en_row(s["site_id"], m, -5, 1, 2, 0))
    else:
        bad_en.append(en_row(s["site_id"], m, 8, 3, 4, -2))

# E-05 screen_failures + enrolled > screened
for k in range(ERRORS["E05_sum_violation"]):
    s = random.choice(valid_sites)
    bad_en.append(en_row(s["site_id"],
                         month_str(random.randint(s["_act_idx"], LAST_MONTH_IDX)),
                         4, 3, 4, 0))

# E-06 month before activation / after 2026-10
for k in range(ERRORS["E06_before_act"]):
    s = random.choice(_late)
    if k % 5 == 0:
        bad_en.append(en_row(s["site_id"], "2026-12"))
    else:
        bad_en.append(en_row(s["site_id"],
                             month_str(max(0, s["_act_idx"] - random.randint(2, 9)))))

EN_COLS = ["site_id", "month", "screened", "screen_failures", "enrolled", "dropouts"]
with open(f"{OUT}/monthly_enrollment.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=EN_COLS)
    w.writeheader()
    w.writerows(valid_rows)
    random.shuffle(bad_en)
    w.writerows(bad_en)


# ======================================================================
# 4. study_info.csv
# ======================================================================
with open(f"{OUT}/study_info.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["study_id", "study_name", "phase", "start_date",
                "planned_end_date", "total_target_enrollment"])
    w.writerow(["ST-001", "CARDIO-PRIME Trial", "Phase III",
                f"{BASE_YEAR}-01-01", "2027-12-31", TOTAL_TARGET])


# ======================================================================
# 5. Summary + optional regression sanity check
# ======================================================================
print("=" * 62)
print(f"Study window            : {month_str(0)} .. {month_str(LAST_MONTH_IDX)} "
      f"({N_MONTHS} months)")
print(f"sites.csv               : {len(valid_sites) + len(bad_sites):>6} rows "
      f"({len(valid_sites)} valid / {len(bad_sites)} rejected)")
print(f"monthly_enrollment.csv  : {len(valid_rows) + len(bad_en):>6} rows "
      f"({len(valid_rows)} valid / {len(bad_en)} rejected)")
print(f"site_interventions.csv  : {len(valid_iv) + len(bad_iv):>6} rows "
      f"({len(valid_iv)} valid / {len(bad_iv)} rejected)")
print(f"study_info.csv          : {1:>6} row")
print(f"E-07 gap months planted : {len(gap_idx)} (flag, do NOT reject)")
print(f"total_target_enrollment : {TOTAL_TARGET}  "
      f"(T-03 {'WARNING expected' if CONFIG['TRIP_T03_WARNING'] else 'passes'})")
print("=" * 62)

if CONFIG["RUN_REGRESSION_CHECK"]:
    site_map = {s["site_id"]: s for s in valid_sites}
    X, y = [], []
    for r in valid_rows:
        s = site_map[r["site_id"]]
        mi = month_idx(r["month"])
        X.append([1.0,
                  s["target_enrollment"],
                  1.0 if (s["site_id"], mi) in iv_lookup else 0.0,
                  TYPE_F[s["site_type"]],
                  min(mi - s["_act_idx"], 48)])
        y.append(r["enrolled"])
    X, y = np.array(X), np.array(y, dtype=float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ beta
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    names = ["intercept", "target_enrollment", "has_intervention",
             "site_type_factor", "tenure_months"]
    print("OLS sanity check  (label = enrolled)")
    for n, b in zip(names, beta):
        print(f"   {n:<20} {b:+.4f}")
    print(f"   R^2                  {r2:.4f}")