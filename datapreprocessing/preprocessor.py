from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute  import SimpleImputer
class Data:
    # read the data from the csv file
    def preprocess_data(self,path):
        # df=pd.read_csv(path)

        # # sepreating the dependent and independent column
        # X=df.drop(['modal_price','price_unit','price_date'],axis=1)
        # y=df['modal_price']

        # seprate the categorical and numerical columns
        cat_cols=path.select_dtypes(include='object').columns
        num_cols=path.select_dtypes(exclude='object').columns

        # creating the pipeline for the categorical and numerical col
        cat_pipeline=Pipeline(steps=[
            ('imputer',SimpleImputer(strategy='most_frequent')),
            ('encoder',OneHotEncoder(handle_unknown='ignore'))
        ])
        num_pipeline=Pipeline(steps=[
            ('imputer',SimpleImputer(strategy='median')),
            ('scaler',StandardScaler())
        ])
        # columns trasnformer for both the pipeline
        preprocessor=ColumnTransformer(transformers=[
            ('cat_pipeline',cat_pipeline,cat_cols),
            ('num_pipeline',num_pipeline,num_cols)
        ])
        # preprocessed_data=preprocessor.fit_transform(X)
        return preprocessor
    # missing value treatment
    # scaling
    # encoding
   