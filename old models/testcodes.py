import os
import re
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import ast

BASE_PATH = r"C:\Users\iMohamed\Desktop\Projects\Grad Project\PlegmaDataset_Clean\Clean_Dataset"
SOCIO_FILE = os.path.join(BASE_PATH, "Sociodemographic_Houses.txt")

TARGET_APPLIANCES = ["fridge", "ac_1", "ac_2", "washing_machine", "boiler"]


class PlegmaDataLoader:
    def __init__(self):
        self.socio_data = self._parse_sociodemographic_file()
        print(f"✅ Loaded sociodemographic data for {len(self.socio_data)} houses")

    def _parse_sociodemographic_file(self) -> Dict[int, Dict]:
        if not os.path.exists(SOCIO_FILE):
            raise FileNotFoundError(f"❌ Sociodemographic file not found: {SOCIO_FILE}")
        
        with open(SOCIO_FILE, 'r', encoding='utf-8') as f:
            content = f.read()
        
        houses = {}
        pattern = r'House_(\d+)_Sociodemographic\s*:\s*\{(.*?)\}'
        matches = re.findall(pattern, content, re.DOTALL)
        
        for house_num_str, block in matches:
            house_id = int(house_num_str)
            data = {}
            for line in block.split('\n'):
                line = line.strip().rstrip(',')
                if not line or ':' not in line:
                    continue
                key_part, value_part = line.split(':', 1)
                key = key_part.strip().replace('"', '').replace("'", "")
                value_str = value_part.strip()
                
                if value_str.startswith('[') and value_str.endswith(']'):
                    try:
                        value = ast.literal_eval(value_str)
                    except:
                        value = [v.strip().strip('"\'') for v in value_str.strip('[]').split(',')]
                else:
                    value = value_str.strip('"\'')
                data[key] = value
            houses[house_id] = data
        return houses

    def get_house_paths(self, house_id: int):
        house_name = f"House_{house_id:02d}"
        house_path = Path(BASE_PATH) / house_name
        return {
            "house_path": house_path,
            "electric_dir": house_path / "Electric_data",
            "env_dir": house_path / "Environmental_data",
            "metadata_path": house_path / "Electric_data" / "appliances_metadata.csv"
        }

    def get_appliance_full_info(self, metadata_path: Path, sample_cons_path: Optional[Path] = None) -> Tuple[Dict, Dict]:
        """
        Returns:
            appliance_columns: dict like {"fridge": "Fridge_Power"}
            appliance_features: dict like {"fridge_wattage": 220, "fridge_threshold": 20, ...}
        """
        if not metadata_path.exists():
            print(f"   ⚠️ Metadata not found: {metadata_path}")
            return {}, {}

        meta_df = pd.read_csv(metadata_path)
        appliance_columns = {}
        appliance_features = {}

        # Match column names from your image
        name_col = 'appliance' if 'appliance' in meta_df.columns else meta_df.columns[0]

        for _, row in meta_df.iterrows():
            app_name = str(row[name_col]).strip().lower().replace(' ', '_')
            
            for target in TARGET_APPLIANCES:
                if target in app_name or app_name in target:
                    # Get power column name from consumption file
                    col_name = str(row.get('column_name', row.get(name_col, app_name))).strip()
                    
                    # Store column mapping
                    appliance_columns[target] = col_name
                    
                    # Store metadata features
                    prefix = target
                    appliance_features[f"{prefix}_wattage"] = float(row.get('wattage [W]', 0))
                    appliance_features[f"{prefix}_threshold"] = float(row.get('threshold [V]', row.get('threshold', 0)))
                    appliance_features[f"{prefix}_min_on"] = float(row.get('min_on (sec)', 0))
                    appliance_features[f"{prefix}_min_off"] = float(row.get('min_off (sec)', 0))
                    break

        # Verify columns exist in actual consumption file (first 20 rows)
        if sample_cons_path and sample_cons_path.exists():
            try:
                sample_df = pd.read_csv(sample_cons_path, nrows=20)
                existing = set(col.lower() for col in sample_df.columns)
                appliance_columns = {k: v for k, v in appliance_columns.items() 
                                   if str(v).lower() in existing}
            except Exception as e:
                print(f"   ⚠️ Column verification failed: {e}")

        return appliance_columns, appliance_features

    def load_house(self, house_id: int, year_month: Optional[str] = None) -> Optional[Dict]:
        """
        year_month: e.g. "2022-09", "2023-01". If None → uses first available file.
        """
        if house_id not in self.socio_data:
            print(f"⚠️ No sociodemographic data for House_{house_id:02d}")
            return None

        paths = self.get_house_paths(house_id)
        if not paths["house_path"].exists():
            print(f"⚠️ House_{house_id:02d} folder not found")
            return None

        # === Get sample consumption file ===
        cons_files = list(paths["electric_dir"].glob("20*.csv")) if paths["electric_dir"].exists() else []
        sample_cons = None
        
        if year_month:
            target_file = paths["electric_dir"] / f"{year_month}.csv"
            if target_file.exists():
                sample_cons = target_file
            else:
                print(f"   ⚠️ File {year_month}.csv not found, using first available")
        
        if not sample_cons and cons_files:
            sample_cons = cons_files[0]

        # === Load appliance info + metadata features ===
        appliance_cols, appliance_meta_features = self.get_appliance_full_info(
            paths["metadata_path"], sample_cons
        )

        # === Build house info ===
        house_info = {
            "house_id": house_id,
            **self.socio_data[house_id],                    # Sociodemographic features
            "appliance_columns": appliance_cols,            # Column names in CSV
            "appliance_meta_features": appliance_meta_features,  # wattage, threshold, etc.
            "electric_files": [f.name for f in cons_files],
            "env_files": [f.name for f in list(paths["env_dir"].glob("20*.csv"))] if paths["env_dir"].exists() else [],
            "available_target_appliances": list(appliance_cols.keys())
        }

        # Environmental columns (fixed)
        house_info["env_columns"] = {
            "internal_temperature": "internal_temperature",
            "internal_humidity": "internal_humidity",
            "external_temperature": "external_temperature",
            "external_humidity": "external_humidity"
        }

        print(f"✅ House_{house_id:02d} loaded | "
              f"Occupants: {house_info.get('num_occupants')} | "
              f"Devices: {list(appliance_cols.keys())}")
        
        return house_info


# ========================== USAGE EXAMPLE ==========================

if __name__ == "__main__":
    loader = PlegmaDataLoader()
    
    # Example: Load House 1 with specific month
    house1 = loader.load_house(house_id=1, year_month="2022-09")
    
    if house1:
        print("\n--- Appliance Metadata Features ---")
        for k, v in house1["appliance_meta_features"].items():
            print(f"  {k}: {v}")
        
        print("\n--- Appliance Columns in CSV ---")
        for k, v in house1["appliance_columns"].items():
            print(f"  {k} → column: {v}")


    data = loader.load_house(7)   # Test House 07
    if data:
        print("=== House 7 Features Loaded ===")
        print(f"Occupants: {data['num_occupants']}")
        print(f"House Type: {data['house_type']}")
        print(f"AC Usage Freq: {data['ac_usage_freq']}")
        print(f"AC Weekdays Time: {data['ac_time_weekdays']}")
        print(f"Appliance Columns: {data['appliance_columns']}")

        print(f"ac_days_used: {data['ac_days_used']}")
        print(f"fridge_days_used: {data['fridge_days_used']}")
        print(f"washing_machine_days_used: {data['washing_machine_days_used']}")