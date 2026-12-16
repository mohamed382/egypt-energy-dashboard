import os
import re
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import ast
from datetime import datetime

BASE_PATH = r"C:\Users\iMohamed\Desktop\Projects\Grad Project\PlegmaDataset_Clean\Clean_Dataset"
SOCIO_FILE = os.path.join(BASE_PATH, "Sociodemographic_Houses.txt")

TARGET_APPLIANCES = ["fridge", "ac_1", "ac_2", "washing_machine", "boiler"]

OUTPUT_BASE = r"C:\Users\iMohamed\Desktop\Projects\Grad Project\Device_Datasets"


class PlegmaDataLoader:
    def __init__(self):
        self.socio_data = self._parse_sociodemographic_file()
        os.makedirs(OUTPUT_BASE, exist_ok=True)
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
            app_name = str(row[name_col]).strip().lower().replace(' ', '_')
            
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
        if house_id not in self.socio_data:
            print(f"⚠️ No sociodemographic data for House_{house_id:02d}")
            return None

        paths = self.get_house_paths(house_id)
        if not paths["house_path"].exists():
            print(f"⚠️ House_{house_id:02d} folder not found")
            return None

        cons_files = list(paths["electric_dir"].glob("20*.csv")) if paths["electric_dir"].exists() else []
        cons_file_path = None
        
        if year_month:
            target = paths["electric_dir"] / f"{year_month}.csv"
            if target.exists():
                cons_file_path = target
        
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

        return house_info

    def create_device_level_datasets(self, house_id: int, save_csv: bool = True):
        """Create one CSV per device with all combined data"""
        print(f"\n🔄 Processing House_{house_id:02d} ...")

        house = self.load_house(house_id)
        if not house:
            return

        paths = self.get_house_paths(house_id)

        # 1. Load ALL Electric Data
        electric_dfs = []
        for file in sorted(paths["electric_dir"].glob("20*.csv")):
            df = pd.read_csv(file)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            electric_dfs.append(df)
        
        if not electric_dfs:
            print("   ❌ No electric data")
            return
        
        electric_df = pd.concat(electric_dfs, ignore_index=True)
        electric_df = electric_df.sort_values('timestamp').reset_index(drop=True)

        # Rename power columns
        for target, col in house["appliance_columns"].items():
            if col in electric_df.columns:
                electric_df = electric_df.rename(columns={col: f"{target}_power"})

        # 2. Load ALL Environmental Data
        env_dfs = []
        for file in sorted(paths["env_dir"].glob("20*.csv")):
            df = pd.read_csv(file)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            env_dfs.append(df)
        
        if env_dfs:
            env_df = pd.concat(env_dfs, ignore_index=True)
            env_df = env_df.sort_values('timestamp').reset_index(drop=True)
            # Fix column names from your images
            env_df = env_df.rename(columns={
                'internal_ter': 'internal_temperature',
                'internal_hui': 'internal_humidity',
                'external_te': 'external_temperature',
                'external_humidity': 'external_humidity'
            })
        else:
            env_df = None

        # 3. Merge (handle 10sec vs 15min)
        if env_df is not None:
            merged_df = pd.merge_asof(
                electric_df.sort_values('timestamp'),
                env_df.sort_values('timestamp'),
                on='timestamp',
                direction='nearest'
            )
        else:
            merged_df = electric_df.copy()

        # 4. Add Static Features
        static = {}
        for k, v in house.items():
            if k not in ['appliance_columns', 'appliance_meta_features', 'electric_files', 
                        'env_files', 'available_target_appliances']:
                static[k] = str(v) if isinstance(v, (list, dict)) else v

        for k, v in house.get("appliance_meta_features", {}).items():
            static[k] = v

        for col, val in static.items():
            merged_df[col] = val

        # 5. Save per device
        for target in house["available_target_appliances"]:
            power_col = f"{target}_power"
            if power_col not in merged_df.columns:
                continue
                
            device_df = merged_df[['timestamp', power_col,
                                   'internal_temperature', 'internal_humidity',
                                   'external_temperature', 'external_humidity'] + 
                                  list(static.keys())].copy()
            
            if save_csv:
                filename = f"{target}_house_{house_id:02d}.csv"
                output_path = Path(OUTPUT_BASE) / filename
                device_df.to_csv(output_path, index=False)
                print(f"   💾 Saved → {filename}  |  Rows: {len(device_df):,}")

        print(f"✅ House_{house_id:02d} completed!\n")


# ========================== RUN ==========================
if __name__ == "__main__":
    loader = PlegmaDataLoader()
    
    # Test one house
    loader.create_device_level_datasets(house_id=1, save_csv=True)
    
    # Uncomment to process all houses:
    # for hid in range(1, 14):
    #     loader.create_device_level_datasets(house_id=hid, save_csv=True)