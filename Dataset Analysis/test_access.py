"""
Quick test to verify data access before running the full audit.
Run this first and share the output.
"""

from pathlib import Path

DATA_ROOT = Path(r"C:\Users\iMohamed\Desktop\Projects\Grad Project\PlegmaDataset_Clean\Clean_Dataset")

print("=" * 60)
print("  PLEGMA ACCESS TEST")
print("=" * 60)

# Step 1 — does DATA_ROOT exist?
print(f"\n[1] DATA_ROOT exists : {DATA_ROOT.exists()}")
print(f"    Path             : {DATA_ROOT}")

if not DATA_ROOT.exists():
    print("\n    STOP — root path not found. Check the path above.")
    exit()

# Step 2 — what is directly inside DATA_ROOT?
print(f"\n[2] Contents of DATA_ROOT:")
for item in sorted(DATA_ROOT.iterdir()):
    kind = "DIR " if item.is_dir() else "FILE"
    print(f"    [{kind}]  {item.name}")

# Step 3 — check House_01 specifically
house = DATA_ROOT / "House_01"
print(f"\n[3] House_01 exists  : {house.exists()}")
print(f"    Path             : {house}")

if not house.exists():
    print("\n    STOP — House_01 not found.")
    exit()

# Step 4 — what is inside House_01?
print(f"\n[4] Contents of House_01:")
for item in sorted(house.iterdir()):
    kind = "DIR " if item.is_dir() else "FILE"
    print(f"    [{kind}]  {item.name}")

# Step 5 — check Electric_data folder
elec = house / "Electric_data"
print(f"\n[5] Electric_data exists : {elec.exists()}")
print(f"    Path                 : {elec}")

if not elec.exists():
    print("\n    STOP — Electric_data folder not found inside House_01.")
    exit()

# Step 6 — list files inside Electric_data
print(f"\n[6] Contents of Electric_data:")
files = sorted(elec.iterdir())
if not files:
    print("    EMPTY — no files found!")
else:
    for f in files:
        print(f"    {f.name}")

# Step 7 — try reading the first CSV
csvs = sorted(elec.glob("*.csv"))
print(f"\n[7] CSV files found : {len(csvs)}")
if csvs:
    first = csvs[0]
    print(f"    Reading first   : {first.name}")
    try:
        import pandas as pd
        df = pd.read_csv(first, low_memory=False)
        print(f"    Shape           : {df.shape}")
        print(f"    Columns         : {list(df.columns)}")
        print(f"\n    First 3 rows:")
        print(df.head(3).to_string())
    except Exception as e:
        print(f"    ERROR reading CSV: {e}")

print("\n" + "=" * 60)
print("  TEST COMPLETE — share output above")
print("=" * 60)
