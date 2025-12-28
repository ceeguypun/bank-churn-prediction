from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

num_cols_linear = ['CreditScore', 'Balance', 'EstimatedSalary', 'TenurePerAge', 'BalancePerSalary' , 'Age_log', 'HasCrCard', 'IsActiveMember']

cat_cols_linear = ['Geography', 'Gender', 'NumOfProducts']

def get_preprocess_linear():
    return ColumnTransformer([
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), num_cols_linear),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('ohe', OneHotEncoder(
                handle_unknown='ignore',
                drop='first',
                sparse_output=False
            ))
        ]), cat_cols_linear)
    ])

num_cols_Tree = ['CreditScore', 'Balance', 'EstimatedSalary', 'TenurePerAge', 'BalancePerSalary' , 'Age', 'HasCrCard', 'IsActiveMember']

cat_cols_Tree = ['Geography', 'Gender', 'NumOfProducts']

def get_preprocess_tree():
    return ColumnTransformer([
        ('num', SimpleImputer(strategy='median'), num_cols_Tree),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ]), cat_cols_Tree)
    ])