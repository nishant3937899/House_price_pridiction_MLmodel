import os
import joblib
import pandas as pd 
import numpy as np 
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.ensemble import RandomForestRegressor


MODEL_FILE="model.pkl"
PIPELIN_FILE='pipeline.pkl'

def the_pipeline(num_attribut,cat_attribut):
    # for numeral
    num_pipeline=Pipeline([
        ('imputer',SimpleImputer(strategy='median')),
        ('scaler',StandardScaler()),  
        ])

    #for cateogories
    cat_pipeline=Pipeline([
        ('onehot',OneHotEncoder(handle_unknown='ignore'))
        ])

    #full pipeline
    full_pipeline=ColumnTransformer([
        ('num',num_pipeline,num_attribut),
        ('cat',cat_pipeline,cat_attribut),
    ])
    return full_pipeline

if not os.path.exists(MODEL_FILE):
    housing = pd.read_csv('housing.csv')
    
    # Create a stratified test set based on income category
    housing['income_cat']=pd.cut(
        housing['median_income'],
        bins=[0.,1.5,3.0,4.5,6.0,np.inf],
        labels=[1,2,3,4,5])

    # Creating test and train split
    stratsplit = StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=42)

    for train_ind,test_ind in stratsplit.split(housing,housing['income_cat']):
        housing.loc[test_ind].drop('income_cat',axis=1).to_csv('input.csv',index=False)
        housing=housing.loc[train_ind].drop('income_cat',axis=1)
        

    

    #seperating label and predictor
    housing_lable=housing['median_house_value'].copy()
    housing=housing.drop('median_house_value', axis=1)

    # seperating numeral and cateogory
    num_attribute=housing.drop('ocean_proximity',axis=1).columns.tolist()
    cat_attribute=['ocean_proximity']

    pipe=the_pipeline(num_attribute,cat_attribute)
    housing_prepared=pipe.fit_transform(housing)

    model=RandomForestRegressor(random_state=42)
    model.fit(housing_prepared,housing_lable)

    joblib.dump(model,MODEL_FILE)
    joblib.dump(pipe,PIPELIN_FILE)

    print('Model is trained and is saved now')

else:
    model=joblib.load(MODEL_FILE)
    pipeline=joblib.load(PIPELIN_FILE)
    input_data=pd.read_csv('input.csv')
    transformed_data=pipeline.transform(input_data)
    prediction=model.predict(transformed_data)
    input_data["median_house_value"]=prediction
    input_data.to_csv('output.csv',index=False)
    print('inference is now complete the output is save in output.csv')




