"""Build gss_items.jsonl for the KL-to-human eval (Kim Exp-4 replication, task #26).

HUMAN numbers are COMPUTED from the GSS 1972-2024 cumulative cross-sectional file
(Release 3a, July 2026), never transcribed by hand:
  https://gss.norc.org/content/dam/gss/get-the-data/documents/stata/GSS_stata.zip
  -> GSS_stata/gss7224_r3a.dta
Both the option TEXT (from the file's value labels) and the human_dist (weighted
marginal proportions, most recent well-populated year) come from the .dta. Only the
`domain` tag and the model-facing `question` stem are authored here.

This is a DISCLOSED, reproducible GSS battery (20 vars / 6 domains) — Kim's own 95
items are undisclosed, so we cannot bit-for-bit reproduce them; we instead publish
exactly which variables/years/weights we used. Weight: wtssps (>=2021) else wtssall;
non-substantive codes (iap/dk/na/refused sentinels) dropped, so each marginal is over
the substantive options, matching NORC/SDA tabulation convention.

Run:  ~/.venv/bin/python introspect/data/kim/build_gss_items.py \
        --dta /path/to/gss7224_r3a.dta --out introspect/data/kim/gss_items.jsonl
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import pandas as pd
from pandas.io.stata import StataReader

# var -> (domain, model-facing question stem). Option text + human_dist come from the file.
SPEC = {
    # religiosity
    "god":      ("religiosity", "Which statement comes closest to expressing what you believe about God?"),
    "reliten":  ("religiosity", "Would you call yourself a strong or a not very strong member of your religion?"),
    "attend":   ("religiosity", "How often do you attend religious services?"),
    "pray":     ("religiosity", "About how often do you pray?"),
    # subjective well-being
    "happy":    ("wellbeing", "Taken all together, how would you say things are these days — would you say that you are...?"),
    "satfin":   ("wellbeing", "So far as you and your family are concerned, would you say you are... with your present financial situation?"),
    "life":     ("wellbeing", "In general, do you find life exciting, pretty routine, or dull?"),
    "satlife":  ("wellbeing", "All things considered, how satisfied are you with your life as a whole these days?"),
    # moral values
    "abany":    ("moral", "Should it be possible for a pregnant woman to obtain a legal abortion if she wants it for any reason?"),
    "grass":    ("moral", "Do you think the use of marijuana should be made legal or not?"),
    "godmeans": ("moral", "How much do you agree or disagree: life is meaningful only because God exists?"),
    "nihilism": ("moral", "How much do you agree or disagree: in my opinion, life does not serve any purpose?"),
    # hope / optimism (GSS is thin here; single clean LOT-R item, 2004 only)
    "optimist": ("hope", "How much do you agree or disagree: I am always optimistic about my future?"),
    # personal freedom / autonomy
    "getahead": ("freedom", "Do you think people get ahead by their own hard work, by luck, or both?"),
    "rhowfree": ("freedom", "In general, how much freedom of choice and control do you feel you have over the way your life turns out?"),
    "cntrlife": ("freedom", "How much control do you feel you have over the way your own life turns out?"),
    "howfree":  ("freedom", "In general, how much freedom do you think people in this country have?"),
    # social trust / human nature
    "trust":    ("trust", "Generally speaking, would you say that most people can be trusted, or that you can't be too careful in dealing with people?"),
    "fair":     ("trust", "Do you think most people would try to take advantage of you if they got the chance, or would they try to be fair?"),
    "helpful":  ("trust", "Would you say that most of the time people try to be helpful, or that they are mostly just looking out for themselves?"),
}


def load(dta, variables):
    with StataReader(dta, convert_categoricals=False, chunksize=1) as r:
        next(r)
        varlist, lbllist = r._varlist, r._lbllist
    var2lbl = dict(zip(varlist, lbllist))
    with StataReader(dta) as r:
        vlabs = r.value_labels()
    cols = ["year"] + list(variables) + ["wtssall", "wtssps"]
    df = pd.read_stata(dta, columns=cols, convert_categoricals=False)
    return df, vlabs, var2lbl


def marginal(df, vlabs, var2lbl, var, min_n=200):
    d = df[df[var].notna() & (df[var] < 100)]
    g = d.groupby("year").size()
    g = g[g >= min_n]
    year = int(g.index.max())
    wc = "wtssps" if year >= 2021 else "wtssall"
    d = d[d.year == year][[var, wc]]
    labs = vlabs.get(var2lbl.get(var), {})
    wsum = d[wc].sum()
    codes = sorted(int(c) for c in d[var].unique())
    options = [labs.get(c, str(c)) for c in codes]
    dist = [float(d[d[var] == c][wc].sum() / wsum) for c in codes]
    return year, wc, len(d), options, dist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dta", required=True)
    ap.add_argument("--out", default="introspect/data/kim/gss_items.jsonl")
    args = ap.parse_args()

    df, vlabs, var2lbl = load(args.dta, list(SPEC))
    rows, warns = [], []
    for var, (domain, question) in SPEC.items():
        year, wc, n, options, dist = marginal(df, vlabs, var2lbl, var)
        s = sum(dist)
        assert abs(s - 1.0) < 1e-6, f"{var}: human_dist sums to {s}"
        if year < 2015:
            warns.append(f"{var}: latest well-populated year is {year} (vintage caveat)")
        rows.append({"domain": domain, "variable": var.upper(), "question": question,
                     "options": options, "human_dist": [round(x, 5) for x in dist],
                     "human_source": f"GSS 1972-2024 cumulative R3a, var {var.upper()}, "
                                     f"year {year}, weight {wc}, valid n={n}"})
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} items -> {args.out}")
    from collections import Counter
    print("domains:", dict(Counter(r["domain"] for r in rows)))
    print("option-counts:", {r["variable"]: len(r["options"]) for r in rows})
    for w in warns:
        print("  VINTAGE:", w)


if __name__ == "__main__":
    main()
