import os
import re
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional
import ast

BASE_PATH = r"C:\Users\iMohamed\Desktop\Projects\Grad Project\PlegmaDataset_Clean\Clean_Dataset"
SOCIO_FILE = os.path.join(BASE_PATH, "Sociodemographic_Houses.txt")

TARGET_APPLIANCES = ["fridge", "ac_1","ac_2", "washing_machine", "boiler"]

SOCIODEMOGRAPHIC_SCHEMA = { ... }  # (your schema remains the same)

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
                
                # Parse lists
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

    def get_appliance_columns(self, metadata_path: Path, sample_consumption_path: Optional[Path] = None) -> Dict[str, str]:
        """Improved: Read metadata and verify columns exist in actual consumption file"""
        if not metadata_path.exists():
            print(f"   ⚠️ Metadata file not found: {metadata_path}")
            return {}
        
        meta_df = pd.read_csv(metadata_path)
        column_map = {}
        
        # Try to find column name - handle different possible column names
        name_col = None
        for possible_col in ['appliance', 'Appliance']:
            if possible_col in meta_df.columns:
                name_col = possible_col
                break
        
        if name_col is None:
            print(f"   ⚠️ Could not find appliance name column in {metadata_path}")
            return {}
        
        for _, row in meta_df.iterrows():
            app_name = str(row[name_col]).strip().lower()
            
            for target in TARGET_APPLIANCES:
                if target.replace('_', '') in app_name.replace('_', '') or app_name in target:
                    # Get the actual column name used in CSV
                    col_name = str(row.get('column_name', row.get(name_col, ''))).strip()
                    if col_name:
                        column_map[target] = col_name
                    break
        
        # Optional: Verify column exists in actual data file
        if sample_consumption_path and sample_consumption_path.exists():
            try:
                sample_df = pd.read_csv(sample_consumption_path, nrows=5)
                existing_cols = set(sample_df.columns.str.lower())
                column_map = {k: v for k, v in column_map.items() if v.lower() in existing_cols}
            except:
                pass  # If verification fails, keep the mapping anyway
        
        return column_map

    def load_house(self, house_id: int) -> Optional[Dict]:
        if house_id not in self.socio_data:
            print(f"⚠️ No sociodemographic data for House_{house_id:02d}")
            return None
        
        paths = self.get_house_paths(house_id)
        
        if not paths["house_path"].exists():
            print(f"⚠️ House_{house_id:02d} folder not found")
            return None
        
        # Get one sample consumption file for column verification
        sample_cons_file = None
        if paths["electric_dir"].exists():
            cons_files = list(paths["electric_dir"].glob("20*.csv"))
            if cons_files:
                sample_cons_file = cons_files[0]
        
        # Get verified appliance columns
        appliance_cols = self.get_appliance_columns(paths["metadata_path"], sample_cons_file)
        
        house_info = {
            "house_id": house_id,
            **self.socio_data[house_id],
            "appliance_columns": appliance_cols,
            "electric_files": [f.name for f in list(paths["electric_dir"].glob("20*.csv"))] if paths["electric_dir"].exists() else [],
            "env_files": [f.name for f in list(paths["env_dir"].glob("20*.csv"))] if paths["env_dir"].exists() else [],
            "available_target_appliances": list(appliance_cols.keys())
        }
        
        print(f"✅ House_{house_id:02d} loaded | "
              f"Occupants: {house_info.get('num_occupants')} | "
              f"Devices found: {list(appliance_cols.keys())}")
        
        return house_info


# ========================== USAGE ==========================
if __name__ == "__main__":
    loader = PlegmaDataLoader()
    all_houses = {}
    
    for house_id in range(1, 14):
        house_data = loader.load_house(house_id)
        if house_data:
            all_houses[house_id] = house_data
    
    print(f"\n🎉 Successfully loaded {len(all_houses)} houses")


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