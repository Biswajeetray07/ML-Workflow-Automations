import pandas as pd
import os
from sklearn.model_selection import train_test_split
import logging
import yaml

log_dir = 'logs'
os.makedirs(log_dir, exist_ok=True)

logger = logging.getLogger('data_ingestion')
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

log_file_path = os.path.join(log_dir, 'data_ingestion.log')
file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel('DEBUG')

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

def load_params(param_path: str) -> dict:
    """Load parameter from YAML file"""
    try:
        with open(param_path,'r') as file:
            params = yaml.safe_load(file)
        logger.debug('parameters retrieved from %s', param_path)
        return params
    except FileNotFoundError:
        logger.error("File not found: %s", param_path)
        raise
    except Exception as e:
        logger.error('Unexpected error: %s',e)
        raise

def load_data(data_url: str) -> pd.DataFrame:
    """Load data from a CSV file"""
    try:
        df = pd.read_csv(data_url)
        logger.debug('Data loaded from %s', data_url)
        return df
    except pd.errors.ParserError as e:
        logger.error('Failed to parse the CSV file: %s', e)
        raise
    except Exception as e:
        logger.error('Unexcepted error occured while loading the data: %s', e)
        raise

def save_data(train_data: pd.DataFrame, test_data: pd.DataFrame, data_path: str)->None:
    """Save the train and test datasets."""
    try:
        raw_data_path = os.path.join(data_path, 'raw')
        os.makedirs(raw_data_path, exist_ok = True)
        train_data.to_csv(os.path.join(raw_data_path, "train.csv"), index = False)
        test_data.to_csv(os.path.join(raw_data_path, "test.csv"), index = False)
        logger.debug("Train and test data saved to %s", raw_data_path)
    except Exception as e:
        logger.error("Unexpected error occured while saving the data: %s", e)
        raise

def main():
    try:
        params = load_params(param_path = 'params.yaml')
        test_size = params['data_ingestion']['test_size']
        data_path = 'https://raw.githubusercontent.com/Biswajeetray07/Datasets/refs/heads/main/Bank%20Customer%20Churn%20Prediction.csv'
        df = load_data(data_url = data_path)
        train_data, test_data = train_test_split(df, test_size = test_size, random_state = 2, stratify=df['churn'])
        save_data(train_data, test_data, data_path='./data')
    except Exception as e:
        logger.error('Failed to complete the data ingestion process: %s',e)
        print(f"Error: {e}")

if __name__ == '__main__':
    main()
