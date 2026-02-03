import pandas as pd
from autogluon.tabular import TabularDataset, TabularPredictor

## with team
#model = "~/Quantic-MSBA/capstone/python/AutogluonModels/ag-20251228_214142"
#test_data_set = "~/Quantic-MSBA/capstone/python/test_data.csv"


#without team
#model = "~/Quantic-MSBA/capstone/python/AutogluonModels/ag-20251229_131506"
#test_data_set = "~/Quantic-MSBA/capstone/python/test_data1.csv"

#model = "~/Quantic-MSBA/capstone/python/AutogluonModels/ag-20251230_013752"
#test_data_set = "~/Quantic-MSBA/capstone/python/test_data2.csv"

#model = "~/Quantic-MSBA/capstone/python/AutogluonModels/ag-20251230_020440"
#test_data_set = "~/Quantic-MSBA/capstone/python/test_data3.csv"

#model = "~/Quantic-MSBA/capstone/python/AutogluonModels/ag-20251230_022503"
#test_data_set = "~/Quantic-MSBA/capstone/python/test_data4.csv"

#model = "~/Quantic-MSBA/capstone/python/AutogluonModels/ag-20251230_022503"
#test_data_set = "~/Quantic-MSBA/capstone/python/test_data5.csv"

#model = "~/Quantic-MSBA/capstone/python/AutogluonModels/ag-20251230_142019"
#test_data_set = "~/Quantic-MSBA/capstone/python/test_data6.csv"

model = "~/Quantic-MSBA/capstone/python/AutogluonModels/ag-20251230_143440"
test_data_set = "~/Quantic-MSBA/capstone/python/test_data7.csv"

label = 'num_days'

predictor = TabularPredictor.load(model)

test_data = TabularDataset(test_data_set)

y_pred = predictor.predict(test_data.drop(columns=[label]))

print(y_pred.head())

print (predictor.evaluate(test_data, auxiliary_metrics=True))

print (predictor.leaderboard(test_data))
