import pandas as pd
import glob

def escape_newlines(df):
    return df.map(lambda x: str(x).replace('\n', '\\n') if isinstance(x, str) else x)


data_path = "full_data"

all_dfs = []

for df_path in glob.glob(f"{data_path}/cards*.csv"):
    df = pd.read_csv(df_path, index_col=False)
    df = escape_newlines(df)
    all_dfs.append(df)


all_df = pd.concat(all_dfs, axis=0)

all_df = all_df.drop_duplicates()
all_df.to_csv(f"{data_path}/data.csv", index=False)

print(f"Saved {len(all_df)} names")

all_df["printed_name"].to_csv(f"{data_path}/names.csv", index=False, header=None)
