import pandas as pd
import glob

data_path = "full_data"
all_dfs = []

def escape_newlines(df):
    return df.applymap(lambda x: str(x).replace('\n', '\\n') if isinstance(x, str) else x)



for df_path in glob.glob(f"{data_path}/cards*.csv"):
    df = pd.read_csv(df_path,index_col=False)
    
    df_cleaned = escape_newlines(df)
    df_cleaned.to_csv("output.csv", index=False)
    
    print(df.printed_text)
    break