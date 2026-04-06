import pandas as pd
import numpy as np
import seaborn as sns
from seaborn._core.typing import default
import matplotlib.pyplot as plt
import re, os, math, unicodedata
from scipy import stats
from scipy.special import inv_boxcox
from scipy.stats import skew
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, OneHotEncoder, FunctionTransformer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import builtins
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import pickle



# --- CELL ---

file_path = os.path.join('Cleaned_data', 'clean_data_without_outliers_without_skewness_trimmed_2.csv')
data_trimmed_2 = pd.read_csv(
    file_path, 
    encoding='utf-8-sig'
)

# --- CELL ---

data_trimmed_2.columns

# --- CELL ---

def get_numerical_for_ml(df):
    """
    Lấy danh sách các cột số cho ML, ưu tiên các cột đã được biến đổi (_log, _sqrt, _boxcox)
    và loại bỏ hoàn toàn các cột liên quan đến 'gia_ban'.
    """
    # Lấy tất cả các cột có kiểu dữ liệu là số (int, float, long, v.v.)
    all_numerical_cols = df.select_dtypes(include=['number']).columns.tolist()

    # Xác định các cột đã được biến đổi bằng Regex
    pattern = r"^(.*)(_log|_sqrt|_boxcox)$"
    transformed_map = {}

    for col in all_numerical_cols:
        match = re.match(pattern, col)
        if match:
            root_name = match.group(1)
            transformed_map[root_name] = col

    # Logic lọc và ưu tiên
    numerical_cols_for_ml = []
    seen_roots = set()

    for col in all_numerical_cols:
        match = re.match(pattern, col)
        # Nếu là cột biến đổi thì lấy root, nếu không thì lấy chính nó
        root = match.group(1) if match else col

        # Kiểm tra nếu root chứa "gia_ban" thì bỏ qua hoàn toàn (Target leakage)
        if "gia_ban" in root:
            continue

        if root not in seen_roots:
            # Nếu gốc này có bản biến đổi trong map, lấy bản biến đổi đó
            if root in transformed_map:
                numerical_cols_for_ml.append(transformed_map[root])
            else:
                # Nếu không có bản biến đổi, lấy tên gốc
                numerical_cols_for_ml.append(root)

            seen_roots.add(root)

    return numerical_cols_for_ml

# --- CELL ---

numerical_features = get_numerical_for_ml(data_trimmed_2.drop(columns=['data_label']))
categorical_features = ['loai_hinh', 'giay_to_phap_ly', 'tinh_trang_noi_that', 'huong_cua_chinh', 'dac_diem', 'quan_huyen']

# --- CELL ---

numerical_features

# --- CELL ---

# Pipeline xử lý số: Điền khuyết (Imputer) -> Chuẩn hóa (RobustScaler)
numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', RobustScaler(with_centering=True, with_scaling=True, quantile_range=(25.0, 75.0)))
])

# --- CELL ---

# Redefine categorical_transformer to include a string conversion step
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='unknown')),
    ('to_string', FunctionTransformer(lambda x: x.astype(str), validate=False)),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# --- CELL ---

# Redefine preprocessor with the fixed categorical_transformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# --- CELL ---

# Tách đặc trưng và nhãn
transformed_target_cols = [col for col in data_trimmed_2.columns if 'gia_ban_' in col]
if transformed_target_cols:
    tf_target_col = transformed_target_cols[0]
else:
    tf_target_col = 'gia_ban'

X = data_trimmed_2[numerical_features + categorical_features]
y = data_trimmed_2[tf_target_col]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training data count: {len(X_train)}")
print(f"Testing data count: {len(X_test)}")

# --- CELL ---

# def build_and_evaluate_models(X_train, y_train, X_test, y_test,
#                                param_grid=False,
#                                transformed_target_col="gia_ban_log", 
#                                best_lambda_gia_ban=None):

#     # ── 1. Định nghĩa models (Đã nâng cấp default của XGBoost) ──────────
#     models = [
#         LinearRegression(),
#         # RandomForestRegressor(n_estimators=100, max_depth=20, random_state=42),
#         RandomForestRegressor(n_estimators=200, max_depth=20, random_state=42),
#         XGBRegressor(
#             n_estimators=500,        # Tăng số lượng cây mặc định
#             learning_rate=0.05,      # Học chậm nhưng chắc
#             max_depth=10,            # Cho cây mọc sâu để nhạy diện tích
#             random_state=42, 
#             verbosity=0,
#             tree_method='hist'       # Tăng tốc độ huấn luyện
#         ),
#         LGBMRegressor(n_estimators=200, max_depth=7, learning_rate=0.1, objective="regression", random_state=42, verbose=-1),
#         GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
#     ]

#     model_names = ["Linear Regression", "Random Forest Regressor",
#                    "XGBoost", "LightGBM Regressor", "Gradient-Boosted Trees Regressor"]

#     # ── 2. Param grids (BỘ THÔNG SỐ GIÚP XGBOOST LẬT KÈO) ───────────────
#     param_grids = [
#         {}, # Linear
#         # {"model__n_estimators": [100, 200], "model__max_depth": [10, 20]}, # RF
#         {"model__n_estimators": [200], "model__max_depth": [20]}, # RF
        
#         # XGBOOST TUNING: Tập trung vào chiều sâu và độ phủ dữ liệu
#         {
#             "model__n_estimators": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 200, 300, 400, 500],
#             "model__max_depth": [2, 3, 4, 8, 10, 12],
#             "model__learning_rate": [0.01, 0.05, 0.1],
#             "model__subsample": [0.8, 0.9],
#             "model__colsample_bytree": [0.8, 0.9]
#         },
        
#         {"model__learning_rate": [0.01, 0.1], "model__num_leaves": [31, 60], "model__n_estimators": [100, 200]}, # LGBM
#         {"model__max_depth": [5, 10], "model__n_estimators": [20, 30], "model__learning_rate": [0.01, 0.1]}, # GBT
#     ]

#     # ── 3. Inverse transform helper ───────────────────────────────────
#     def inverse_transform(preds):
#         if transformed_target_col == "gia_ban_log":
#             return np.expm1(preds)
#         elif transformed_target_col == "gia_ban_sqrt":
#             return np.maximum(0, preds) ** 2
#         elif transformed_target_col == "gia_ban_boxcox":
#             if best_lambda_gia_ban is not None:
#                 return (preds * best_lambda_gia_ban + 1) ** (1 / best_lambda_gia_ban)
#             return preds
#         else:
#             return preds

#     # ── 4. Vòng lặp train / evaluate ─────────────────────────────────
#     results          = {}
#     trained_models   = []
#     all_predictions  = []

#     for i, (model, name) in enumerate(zip(models, model_names)):
        
#         # Bỏ Scaler cho các model dạng cây
#         if name in ["XGBoost", "Random Forest Regressor", "LightGBM Regressor", "Gradient-Boosted Trees Regressor"]:
#             pipe = Pipeline([("model", model)])
#         else:
#             pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])

#         if param_grid:
#             print(f"--- Đang tối ưu (Tuning) cho {name}... ---")
#             search = GridSearchCV(
#                 pipe,
#                 param_grids[i],
#                 cv=5,
#                 scoring={
#                     "r2": "r2",
#                     "mae": "neg_mean_absolute_error"
#                 },
#                 refit="mae",  # ưu tiên mae thấp nhất
#                 n_jobs=-1
#                 # scoring="neg_root_mean_squared_error",
#                 # n_jobs=-1,
#                 # refit=True,
#             )
#             search.fit(X_train, y_train)
#             fitted_pipe  = search.best_estimator_
#             print(f"[{name}] Best params: {search.best_params_}")
#         else:
#             pipe.fit(X_train, y_train)
#             fitted_pipe = pipe

#         trained_models.append(fitted_pipe)

#         # Dự báo và đưa về giá trị thực
#         raw_preds       = fitted_pipe.predict(X_test)
#         final_preds     = inverse_transform(raw_preds)
#         all_predictions.append(final_preds)
        
#         y_test_real = inverse_transform(y_test)

#         # Tính Metrics
#         rmse = round(float(np.sqrt(mean_squared_error(y_test_real, final_preds))), 3)
#         mae  = round(float(mean_absolute_error(y_test_real, final_preds)), 3)
#         r2   = round(float(r2_score(y_test_real, final_preds)), 3)

#         results[name] = {"R2": r2, "MAE": mae, "RMSE": rmse}
#         print(f"Metrics {name}: RMSE={rmse}, MAE={mae}, R2={r2}")

#     return trained_models, model_names, all_predictions

# --- CELL ---

def build_and_evaluate_models(X_train, y_train, X_test, y_test,
                               param_grid=False,
                               transformed_target_col="gia_ban_log"):

    # ── 1. Định nghĩa models (Đã nâng cấp default của XGBoost) ──────────
    models = [
        
        XGBRegressor(
            n_estimators=80,        # Tăng số lượng cây mặc định
            learning_rate=0.1,      # Học chậm nhưng chắc
            max_depth=8,            # Cho cây mọc sâu để nhạy diện tích
            random_state=42, 
            verbosity=0,
            tree_method='hist'       # Tăng tốc độ huấn luyện
        )
        
    ]

    model_names = ["XGBoost"]

    # ── 2. Param grids ───────────────
    param_grids = [
        
        # XGBOOST TUNING: Tập trung vào chiều sâu và độ phủ dữ liệu
        {
            "model__subsample": [0.9],
            "model__colsample_bytree": [0.8]
        }

    ]

    # ── 3. Inverse transform helper ───────────────────────────────────
    def inverse_transform(preds):
        if transformed_target_col == "gia_ban_log":
            return np.expm1(preds)

    # ── 4. Vòng lặp train / evaluate ─────────────────────────────────
    results          = {}
    trained_models   = []
    all_predictions  = []

    for i, (model, name) in enumerate(zip(models, model_names)):

        pipe = Pipeline(steps=[("preprocessor", preprocessor),
                               ("model", model)])

        if param_grid:
            print(f"--- Đang tối ưu (Tuning) cho {name}... ---")
            search = GridSearchCV(
                pipe,
                param_grids[i],
                cv=5,
                scoring={
                    "r2": "r2",
                    "mae": "neg_mean_absolute_error"
                },
                refit="mae",  # ưu tiên mae thấp nhất
                n_jobs=-1
            )
            search.fit(X_train, y_train)
            fitted_pipe  = search.best_estimator_
            print(f"[{name}] Best params: {search.best_params_}")
        else:
            pipe.fit(X_train, y_train)
            fitted_pipe = pipe

        trained_models.append(fitted_pipe)

        # Dự báo và đưa về giá trị thực
        raw_preds       = fitted_pipe.predict(X_test)
        final_preds     = inverse_transform(raw_preds)
        all_predictions.append(final_preds)
        
        y_test_real = inverse_transform(y_test)

        # Tính Metrics
        rmse = round(float(np.sqrt(mean_squared_error(y_test_real, final_preds))), 3)
        mae  = round(float(mean_absolute_error(y_test_real, final_preds)), 3)
        r2   = round(float(r2_score(y_test_real, final_preds)), 3)

        results[name] = {"R2": r2, "MAE": mae, "RMSE": rmse}
        print(f"Metrics {name}: RMSE={rmse}, MAE={mae}, R2={r2}")

    return trained_models, model_names, all_predictions

# --- CELL ---

# CHỈ DÙNG MỘT ĐOẠN NÀY THAY CHO CẢ HAI ĐOẠN TRÊN
# Ép dùng Log và bật Tuning để Model thông minh nhất
trained_models, model_names, all_predictions = build_and_evaluate_models(
    X_train, y_train, X_test, y_test,
    param_grid=True,                 # Bật Tuning để tìm tham số tốt nhất
    transformed_target_col="gia_ban_log" # Bắt buộc dùng Log để giá nhạy
)

# Lấy đúng model XGBoost theo tên để tránh lệch index
xgb_index = model_names.index("XGBoost")
best_model_pipeline = trained_models[xgb_index]
print("✅ Đã huấn luyện xong Model XGBoost tối ưu với Log Transform!")

# --- CELL ---

print(data_trimmed_2.columns.tolist())

# --- CELL ---

import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# 1. Tạo list chứa kết quả
results_list = []

for model, name in zip(trained_models, model_names):
    # Dự báo trên tập Test
    y_pred_log = model.predict(X_test)
    
    # Đưa về giá trị thực (tỷ đồng)
    y_test_real = np.expm1(y_test)
    y_pred_real = np.expm1(y_pred_log)
    
    # Tính toán các chỉ số
    r2 = r2_score(y_test_real, y_pred_real)
    mae = mean_absolute_error(y_test_real, y_pred_real)
    rmse = np.sqrt(mean_squared_error(y_test_real, y_pred_real))
    
    results_list.append({
        "Model": name,
        "R2 Score": f"{r2:.4f}",
        "MAE (Tỷ)": f"{mae:.2f}",
        "RMSE (Tỷ)": f"{rmse:.2f}"
    })

# 2. In bảng
df_compare = pd.DataFrame(results_list).sort_values("R2 Score", ascending=False).reset_index(drop=True)
print("--- KẾT QUẢ SO SÁNH ---")
display(df_compare)

# --- CELL ---

# print("--- KẾT LUẬN ---")
# print("Dựa trên kết quả so sánh, XGBoost là model cho hiệu năng tốt nhất với R2 cao nhất (0.7523) "
#       "và sai số thấp nhất. Do đó, tôi chọn XGBoost làm model chính để dự báo và phát hiện bất thường.")

# --- CELL ---

# Lấy model XGBoost
best_model_pipe = trained_models[0]
xgb_model = best_model_pipe.named_steps['model']

# Lấy tên cột sau khi preprocessor biến đổi dữ liệu
preprocessor_fitted = best_model_pipe.named_steps['preprocessor']
cat_encoder = preprocessor_fitted.named_transformers_['cat'].named_steps['onehot']

numerical_feature_names = list(numerical_features)
categorical_feature_names = list(cat_encoder.get_feature_names_out(categorical_features))
feature_names = np.array(numerical_feature_names + categorical_feature_names)

importances = xgb_model.feature_importances_

# Đảm bảo số lượng feature name và importance khớp nhau
top_n = min(10, len(importances), len(feature_names))
indices = np.argsort(importances)[-top_n:]

# Làm gọn tên cột để hiển thị đẹp hơn
display_feature_names = [feature_names[i].replace('num__', '').replace('cat__', '') for i in indices]

# Vẽ biểu đồ
plt.figure(figsize=(10, 8))
plt.title('Top 10 Feature Importances - Giải thích model XGBoost', fontsize=14, fontweight='bold')
plt.barh(range(len(indices)), importances[indices], color='skyblue', align='center')
plt.yticks(range(len(indices)), display_feature_names)
plt.xlabel('Mức độ quan trọng (Importance Score)')
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

print("\n**Nhận xét:**")
top_feature = feature_names[indices[-1]].replace('num__', '').replace('cat__', '')
print(f"Yếu tố '{top_feature}' có sức ảnh hưởng lớn nhất đến việc định giá nhà của mô hình.")
print("Mô hình tập trung vào các đặc điểm thực tế của bất động sản để đưa ra dự báo, giúp kết quả có tính giải thích cao.")



# --- CELL ---

# # Lưu mô hình (đã gồm scaler)
# # best_lambda_gia_ban = 0
# model_filename = 'model_gia_nha_xgboost_2.pkl'
# xgb_index = model_names.index('XGBoost')

# serializable_categorical_transformer = Pipeline(steps=[
# 	('imputer', SimpleImputer(strategy='constant', fill_value='unknown')),
# 	('to_string', FunctionTransformer(np.asarray, kw_args={'dtype': str}, validate=False)),
# 	('onehot', OneHotEncoder(handle_unknown='ignore'))
# ])

# # Fit lại preprocessor với đúng dữ liệu train để giữ nguyên thứ tự đặc trưng
# serializable_preprocessor = ColumnTransformer(
# 	transformers=[
# 		('num', numerical_transformer, numerical_features),
# 		('cat', serializable_categorical_transformer, categorical_features)
# 	]
# )
# serializable_preprocessor.fit(X_train)

# model_to_save = Pipeline(steps=[
# 	('preprocessor', serializable_preprocessor),
# 	('model', trained_models[xgb_index].named_steps['model'])
# ])

# joblib.dump(model_to_save, model_filename)

# print(f"Đã lưu mô hình vào file: {model_filename}")


# --- CELL ---

# Lưu mô hình (đã gồm scaler)

best_model_pipe = trained_models[0]
xgb_model = best_model_pipe.named_steps['model']

model_filename = 'model_gia_nha_xgboost_2.pkl'

joblib.dump(xgb_model, model_filename)

print(f"Đã lưu mô hình vào file: {model_filename}")


# --- CELL ---

# Tạo dữ liệu giả lập
new_data = {
    'id_nha': [0, 1, 2, 3, 4],
    'dien_tich_dat': [32, 41, 40, 40, 45],
    'dien_tich_su_dung': [64, 82, 120, 120, 90],
    'chieu_ngang': [3.5, 5, 5, 4, 4.5],
    'tong_so_tang': [1, 2, 3, 3, 2],
    'so_phong_ngu': [3, 3, 4, 4, 3],
    'loai_hinh': ['nha_pho_lien_ke', 'nha_ngo_hem', 'nha_mat_pho_mat_tien', 'nha_ngo_hem', 'nha_ngo_hem'],
    'giay_to_phap_ly': ['da_co_so', 'da_co_so', 'da_co_so', 'da_co_so', 'da_co_so'],
    'tinh_trang_noi_that': ['noi_that_cao_cap', 'noi_that_day_du', 'noi_that_cao_cap', 'noi_that_day_du', 'noi_that_cao_cap'],
    'huong_cua_chinh': ['dong_nam', 'dong_nam', 'dong_nam', 'dong_bac', 'nam'],
    'dac_diem': ['hem_xe_hoi', 'hem_xe_hoi', 'hem_xe_hoi', 'hem_xe_hoi', 'hem_xe_hoi'],
    'quan_huyen': ['quan_go_vap', 'quan_go_vap', 'quan_go_vap', 'quan_phu_nhuan', 'quan_binh_thanh'],
    'gia_ban': [5.56, 4.35, 7.6, 6.3, 6.7]

}

# Khởi tạo DataFrame
df_sample = pd.DataFrame(new_data)

# Đặt id_nha làm index (giống như cách bạn đang làm với df_transformed)
df_sample.set_index('id_nha', inplace=True)

print("DataFrame mẫu bất động sản:")
df_sample

# --- CELL ---

df_X_test_new = df_sample.drop(columns=['gia_ban'])
df_X_test_new['dien_tich_dat_log'] = np.log1p(df_X_test_new['dien_tich_dat'])
df_X_test_new['dien_tich_su_dung_log'] = np.log1p(df_X_test_new['dien_tich_su_dung'])
df_X_test_new['chieu_ngang_log'] = np.log1p(df_X_test_new['chieu_ngang'])
df_X_test_new['tong_so_tang_log'] = np.log1p(df_X_test_new['tong_so_tang'])
df_X_test_new['so_phong_ngu_log'] = np.log1p(df_X_test_new['so_phong_ngu'])

df_X_test_new = df_X_test_new[numerical_features + categorical_features]
df_y_test_new = df_sample['gia_ban']

# --- CELL ---

df_X_test_new

# --- CELL ---

loaded_model = joblib.load('model_gia_nha_xgboost_2.pkl')

# --- CELL ---

# Dự báo với dữ liệu mới (df_X_test_new)

if hasattr(loaded_model, "named_steps"):
	raw_prediction = loaded_model.predict(df_X_test_new)
else:
	preprocessor_for_predict = best_model_pipe.named_steps['preprocessor']
	df_X_test_new_transformed = preprocessor_for_predict.transform(df_X_test_new)
	raw_prediction = loaded_model.predict(df_X_test_new_transformed)

df_prediction_new = pd.DataFrame(raw_prediction, index=df_X_test_new.index)
df_prediction_new.columns = ["final_prediction"]
df_prediction_new['final_prediction'] = np.expm1(df_prediction_new['final_prediction'])  # Đưa về giá trị thực

df_new_sample_final = df_sample.join(df_prediction_new, how='inner')
df_new_sample_final = df_new_sample_final[df_sample.columns.tolist() + df_prediction_new.columns.tolist()]


# --- CELL ---

df_new_sample_final

# --- CELL ---

r2 = r2_score(df_y_test_new, df_prediction_new['final_prediction'])
mae = mean_absolute_error(df_y_test_new, df_prediction_new['final_prediction'])
rmse = np.sqrt(mean_squared_error(df_y_test_new, df_prediction_new['final_prediction']))

print(f"R-squared: {r2}")
print(f"MAE: {mae}")
print(f"RMSE: {rmse}")