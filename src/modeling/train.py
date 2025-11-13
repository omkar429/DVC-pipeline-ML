import pathlib
import sys
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import yaml
import joblib

import dvclive


def train_test_data(train_path, test_path):
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    TRAGET = 'Class'
    X_train, y_train = train.drop(columns=[TRAGET]), train[TRAGET]
    X_test, y_test = test.drop(columns=[TRAGET]), test[TRAGET]

    return X_train, X_test, y_train, y_test

def train_model(X_train, y_train, n_estimators, random_state, n_jobs=-1):
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state, n_jobs=n_jobs)
    model.fit(X_train, y_train)
    return model


def save_model(model, output_path):
    pathlib.Path(output_path).mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path + '/random_foreset_model.joblib')



def main():
    cur_dir = pathlib.Path(__file__)
    main_dir = cur_dir.parent.parent.parent
    train_file = sys.argv[1]
    
    test_file = sys.argv[2]
    train_path = main_dir.as_posix() + train_file
    test_path = main_dir.as_posix() + test_file
    params_file = sys.argv[3]
    paramsfile = main_dir.as_posix() + params_file

    output_flie = sys.argv[4]
    output_path = main_dir.as_posix() + output_flie
   
    params = yaml.safe_load(open(paramsfile))['train_model']

    X_train, X_test, y_train, y_test = train_test_data(train_path=train_path, test_path=test_path)

    model1 = train_model(X_train=X_train, y_train=y_train, n_estimators=params['n_estimators'], random_state=params['random_state'])

    save_model(model=model1, output_path=output_path)


if __name__ == "__main__":
    main()
