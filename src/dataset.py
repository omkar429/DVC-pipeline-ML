import pandas as pd
import pathlib
from sklearn.model_selection import train_test_split
import sys
import yaml



def load_data(file_path):
    df = pd.read_csv(file_path)
    return df

def split_data(df,test_size, seed):
    train, test = train_test_split(df, test_size=test_size, random_state=seed)
    return train, test

def save_data(train, test, output_path):
    pathlib.Path(output_path).mkdir(parents=True, exist_ok=True)
    train.to_csv(output_path + '/train.csv', index=False)
    test.to_csv(output_path + '/test.csv', index=False)



def main():
    cur_dir = pathlib.Path(__file__)
    main_dir = cur_dir.parent.parent
    input_file = sys.argv[1]
    data_path = main_dir.as_posix() + input_file
    output_file = sys.argv[2]
    output_path = main_dir.as_posix() + output_file
    params_path = main_dir.as_posix() + '/params.yaml'
    params_file = yaml.safe_load(open(params_path))['make_data']

    df = load_data(data_path)
    train, test = split_data(df, test_size=params_file['test_size'], seed=params_file['seed'])
    save_data(train=train, test=test, output_path=output_path)

if __name__ == "__main__":
    main()
