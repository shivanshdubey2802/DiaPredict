"""Build a binary diabetes CSV from the official CDC BRFSS 2015 XPT file.
Source: https://www.cdc.gov/brfss/annual_data/annual_2015.html (LLCP2015XPT.zip)
Target: 1 = reported diabetes, 0 = no diabetes, pregnancy-only or prediabetes.
"""
import hashlib, sys
import pandas as pd

yn = {1: 1, 2: 0}                      # 1 = yes, 2 = no
keep = lambda lo, hi: {i: i for i in range(lo, hi + 1)}
days = {88: 0, **keep(1, 30)}          # 88 = none
# output name: (raw CDC column, {raw code: value}); unlisted codes are dropped
SPEC = {
    "Diabetes_binary": ("DIABETE3", {1: 1, 2: 0, 3: 0, 4: 0}),
    "HighBP": ("_RFHYPE5", {1: 0, 2: 1}),
    "HighChol": ("TOLDHI2", yn),
    "CholCheck": ("_CHOLCHK", {1: 1, 2: 0, 3: 0}),
    "BMI": ("_BMI5", None),            # stored as BMI x 100
    "Smoker": ("SMOKE100", yn),
    "Stroke": ("CVDSTRK3", yn),
    "HeartDiseaseorAttack": ("_MICHD", yn),
    "PhysActivity": ("_TOTINDA", yn),
    "Fruits": ("_FRTLT1", yn),
    "Veggies": ("_VEGLT1", yn),
    "HvyAlcoholConsump": ("_RFDRHV5", {1: 0, 2: 1}),
    "AnyHealthcare": ("HLTHPLN1", yn),
    "NoDocbcCost": ("MEDCOST", yn),
    "GenHlth": ("GENHLTH", keep(1, 5)),
    "MentHlth": ("MENTHLTH", days),
    "PhysHlth": ("PHYSHLTH", days),
    "DiffWalk": ("DIFFWALK", yn),
    "Sex": ("SEX", {1: 1, 2: 0}),      # 1 = male
    "Age": ("_AGEG5YR", keep(1, 13)),
    "Education": ("EDUCA", keep(1, 6)),
    "Income": ("INCOME2", keep(1, 8)),
}

def clean(raw):
    out = {}
    for name, (col, codes) in SPEC.items():
        s = raw[col].round()
        out[name] = (raw[col] / 100).round() if codes is None else s.map(codes)
    return pd.DataFrame(out).dropna().astype(int)

if __name__ == "__main__":
    path = sys.argv[1]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    cols = [c for c, _ in SPEC.values()]
    parts, total = [], 0
    for chunk in pd.read_sas(path, format="xport", chunksize=20000):
        total += len(chunk)
        parts.append(clean(chunk[cols]))
    df = pd.concat(parts, ignore_index=True)
    df.to_csv("brfss2015_diabetes_binary.csv", index=False)
    print("source SHA-256:", h.hexdigest())
    print("raw rows:", total, "| clean rows:", len(df), "| features:", df.shape[1] - 1)
    print("class counts:", df.Diabetes_binary.value_counts().to_dict())
    print("duplicate rows (kept):", int(df.duplicated().sum()))
