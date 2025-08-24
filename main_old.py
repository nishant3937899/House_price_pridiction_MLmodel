import pandas as pd 
import numpy as np 
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import cross_val_score

#1. loading the data
housing = pd.read_csv('housing.csv')

# 2. Create a stratified test set based on income category
housing['income_cat']=pd.cut(
    housing['median_income'],
    bins=[0.,1.5,3.0,4.5,6.0,np.inf],
    labels=[1,2,3,4,5])

#3. Creating test and train split
stratsplit = StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=42)

for train_ind,test_ind in stratsplit.split(housing,housing['income_cat']):
    train_set=housing.loc[train_ind].drop('income_cat',axis=1)
    test_set =housing.loc[test_ind].drop('income_cat',axis=1)

#4. work on copying the data
housing=train_set.copy()

#5.seperating label and predictor
housing_lable=housing['median_house_value'].copy()
housing=housing.drop('median_house_value', axis=1)

#6. seperating numeral and cateogory
num_attribute=housing.drop('ocean_proximity',axis=1).columns.tolist()
cat_attribute=['ocean_proximity']

#7. creating the pipe line 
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
    ('num',num_pipeline,num_attribute),
    ('cat',cat_pipeline,cat_attribute),
])

#transforming data
housing_prepared=full_pipeline.fit_transform(housing)

#8. training the model
#regressiton model
lin_reg=LinearRegression()
lin_reg.fit(housing_prepared,housing_lable)
lin_rsmes= -cross_val_score(lin_reg,housing_prepared,housing_lable,scoring="neg_root_mean_squared_error",cv=10)
#printing the error
print('for linear regression',pd.Series(lin_rsmes).describe())


# makeing DecisionTreeRegressor model
dec_reg=DecisionTreeRegressor()
dec_reg.fit(housing_prepared,housing_lable)
dec_rsmes= -cross_val_score(dec_reg,housing_prepared,housing_lable,scoring="neg_root_mean_squared_error",cv=10)
#printing the error
print('fro decision tree: ',pd.Series(dec_rsmes).describe())

#makeing random forest model
rand_reg=RandomForestRegressor()
rand_reg.fit(housing_prepared,housing_lable)
rand_rsmes= -cross_val_score(rand_reg,housing_prepared,housing_lable,scoring="neg_root_mean_squared_error",cv=10)
#printing the error
print('for random forest :',pd.Series(rand_rsmes).describe())