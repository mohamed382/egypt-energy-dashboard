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
        if not metadata_path.exists():
            print(f"   ⚠️ Metadata not found: {metadata_path}")
            return {}, {}

        meta_df = pd.read_csv(metadata_path)
        appliance_columns = {}
        appliance_features = {}

        name_col = 'appliance' if 'appliance' in meta_df.columns else meta_df.columns[0]

        for _, row in meta_df.iterrows():
            app_name = str(row[name_col]).strip().lower().replace(' ', '_').replace('boiler', 'boiler')
            
            for target in TARGET_APPLIANCES:
                if target in app_name or app_name in target:
                    col_name = str(row.get('column_name', row.get(name_col, app_name))).strip()
                    appliance_columns[target] = col_name
                    
                    prefix = target
                    appliance_features[f"{prefix}_wattage"] = float(row.get('wattage [W]', 0))
                    appliance_features[f"{prefix}_threshold"] = float(row.get('threshold [V]', row.get('threshold', 0)))
                    appliance_features[f"{prefix}_min_on"] = float(row.get('min_on (sec)', 0))
                    appliance_features[f"{prefix}_min_off"] = float(row.get('min_off (sec)', 0))
                    break

        # Verify columns in actual data
        if sample_cons_path and sample_cons_path.exists():
            try:
                sample_df = pd.read_csv(sample_cons_path, nrows=20)
                existing = {col.lower() for col in sample_df.columns}
                appliance_columns = {k: v for k, v in appliance_columns.items() 
                                   if str(v).lower() in existing}
            except:
                pass

        return appliance_columns, appliance_features

    def load_house(self, house_id: int, year_month: Optional[str] = None) -> Optional[Dict]:
        """Load house metadata and structure"""
        if house_id not in self.socio_data:
            print(f"⚠️ No sociodemographic data for House_{house_id:02d}")
            return None

        paths = self.get_house_paths(house_id)
        if not paths["house_path"].exists():
            print(f"⚠️ House_{house_id:02d} folder not found")
            return None

        # Find consumption file
        cons_files = list(paths["electric_dir"].glob("20*.csv")) if paths["electric_dir"].exists() else []
        cons_file_path = None
        
        if year_month:
            target = paths["electric_dir"] / f"{year_month}.csv"
            if target.exists():
                cons_file_path = target
            else:
                print(f"   ⚠️ {year_month}.csv not found")
        
        if not cons_file_path and cons_files:
            cons_file_path = cons_files[0]

        appliance_cols, appliance_meta = self.get_appliance_full_info(
            paths["metadata_path"], cons_file_path
        )

        house_info = {
            "house_id": house_id,
            **self.socio_data[house_id],
            "appliance_columns": appliance_cols,
            "appliance_meta_features": appliance_meta,
            "electric_files": [f.name for f in cons_files],
            "env_files": [f.name for f in list(paths["env_dir"].glob("20*.csv"))] if paths["env_dir"].exists() else [],
            "available_target_appliances": list(appliance_cols.keys())
        }

        print(f"✅ House_{house_id:02d} structure loaded | Devices: {list(appliance_cols.keys())}")
        return house_info

    def load_electric_data(self, house_id: int, year_month: str) -> Optional[pd.DataFrame]:
        """Load electric consumption data for specific month"""
        house = self.load_house(house_id, year_month)
        if not house:
            return None

        paths = self.get_house_paths(house_id)
        file_path = paths["electric_dir"] / f"{year_month}.csv"

        if not file_path.exists():
            print(f"❌ Electric file not found: {file_path}")
            return None

        df = pd.read_csv(file_path)
        
        # Rename device columns to standard names
        rename_dict = {}
        for target, col in house["appliance_columns"].items():
            if col in df.columns:
                rename_dict[col] = f"{target}_power"
        
        df = df.rename(columns=rename_dict)
        
        # Add metadata as columns (constant per house)
        for feat_name, value in house["appliance_meta_features"].items():
            df[feat_name] = value

        print(f"✅ Loaded electric data: {year_month} → {len(df)} rows")
        return df

    def load_environmental_data(self, house_id: int, year_month: str) -> Optional[pd.DataFrame]:
        """Load environmental data for specific month"""
        paths = self.get_house_paths(house_id)
        file_path = paths["env_dir"] / f"{year_month}.csv"

        if not file_path.exists():
            print(f"❌ Environmental file not found: {file_path}")
            return None

        df = pd.read_csv(file_path)
        
        # Ensure standard column names
        expected_cols = {
            "internal_temperature": "internal_temperature",
            "internal_humidity": "internal_humidity",
            "external_temperature": "external_temperature",
            "external_humidity": "external_humidity"
        }
        
        # Rename if needed (in case of slight differences)
        for old, new in expected_cols.items():
            if old in df.columns and old != new:
                df = df.rename(columns={old: new})
        
        print(f"✅ Loaded environmental data: {year_month} → {len(df)} rows")
        return df


# ========================== USAGE EXAMPLE ==========================

if __name__ == "__main__":
    loader = PlegmaDataLoader()
    
    # Load structure + specific month data
    house_data = loader.load_house(house_id=1, year_month="2022-09")
    
    electric_df = loader.load_electric_data(house_id=1, year_month="2022-09")
    env_df = loader.load_environmental_data(house_id=1, year_month="2022-09")
    
    if electric_df is not None:
        print("\nElectric Data Columns:", electric_df.columns.tolist()[:])  # first 15 columns

    if env_df is not None:
        print("\nEnvironmental Data Columns:", env_df.columns.tolist()[:])

        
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