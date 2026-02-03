import pandas as pd
import psycopg
from sklearn.model_selection import train_test_split
from autogluon.tabular import TabularDataset, TabularPredictor
from autogluon.tabular import FeatureMetadata
from autogluon.tabular.configs.hyperparameter_configs import get_hyperparameter_config

conn = psycopg.connect (
    host = "localhost",
    port = '5432',
    dbname = "Capstone",
    user = "postgres",
    password= "quantic"
)

# Set the search_path to the efficiency schema so we don't need to prefix
query_set = "set search_path to efficiency"

cursor = conn.cursor()
cursor.execute(query_set)

print ("Search Path Set!")

query = """
   select project, story_points, hash_user, hash_team, round(num_days) as num_days
   from jira_stories where num_days is not null
"""

df_query = pd.read_sql_query(query, conn)

print (df_query.head())

train, test = train_test_split(df_query, test_size=0.2)

print (train.head())

label = 'num_days'

print (train[label].describe())

feature_metadata = FeatureMetadata.from_df(train)

print(feature_metadata)

hyperparameters = get_hyperparameter_config('default')

print (hyperparameters)

predictor = TabularPredictor(label=label).fit(
    train_data=train,
    hyperparameters=hyperparameters,
    feature_metadata=feature_metadata,
    excluded_model_types=['AG_AUTOMM']
)

#predictor = TabularPredictor(label=label).fit(train)

file_name = '~/Quantic-MSBA/capstone/python/test_data7.csv'

test.to_csv (file_name, index=False)

print (f'{file_name} written')
