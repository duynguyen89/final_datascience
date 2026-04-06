import pandas as pd
import numpy as np
import os
import re
import joblib
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder, FunctionTransformer

def get_numerical_for_ml(df):
    all_numerical_cols = df.select_dtypes(include=['number']).columns.tolist()
    pattern = r"^(.*)(_log|_sqrt|_boxcox)$"
    transformed_map = {}
    for col in all_numerical_cols:
        match = re.match(pattern, col)
        if match:
            root_name = match.group(1)
            transformed_map[root_name] = col
    
    numerical_cols_for_ml = []
    seen_roots = set()

    for col in all_numerical_cols:
        match = re.match(pattern, col)
        root = match.group(1) if match else col
        if "gia_ban" in root:
            continue
        if root not in seen_roots:
            if root in transformed_map:
                numerical_cols_for_ml.append(transformed_map[root])
            else:
                numerical_cols_for_ml.append(root)
            seen_roots.add(root)
    return numerical_cols_for_ml

# 1. Load data
file_path = os.path.join('Cleaned_data', 'clean_data_without_outliers_without_skewness_trimmed_2.csv')
data_trimmed_2 = pd.read_csv(file_path, encoding='utf-8-sig')

# Get features
numerical_features = get_numerical_for_ml(data_trimmed_2.drop(columns=['data_label'] if 'data_label' in data_trimmed_2.columns else data_trimmed_2))
categorical_features = ['loai_hinh', 'giay_to_phap_ly', 'tinh_trang_noi_that', 'huong_cua_chinh', 'dac_diem', 'quan_huyen']

print("Numerical Features:", numerical_features)

# Transformers
numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', RobustScaler(with_centering=True, with_scaling=True, quantile_range=(25.0, 75.0)))
])

def to_str_func(x):
    return np.asarray(x, dtype=str)

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='unknown')),
    ('to_string', FunctionTransformer(func=to_str_func, validate=False)),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# X data
X = data_trimmed_2[numerical_features + categorical_features]

# Fit preprocessor
print("Fitting preprocessor...")
preprocessor.fit(X)

# Save
joblib.dump(preprocessor, 'preprocessor_2.pkl')
print("Saved preprocessor to preprocessor_2.pkl")
