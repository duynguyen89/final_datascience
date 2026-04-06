import pandas as pd
import numpy as np
import joblib
import json
import __main__
import sys
sys.stdout.reconfigure(encoding='utf-8')

def to_str_func(x):
    return np.asarray(x, dtype=str)
__main__.to_str_func = to_str_func

def predict_price_single(dt, dt_su_dung, ngang, stang, pngu, loai, giay_to_phap_ly, tinh_trang_noi_that, huong_cua_chinh, dac_diem, quan, preprocessor, model):
    data = {
        'dien_tich_dat': [dt],
        'dien_tich_su_dung': [dt_su_dung],
        'chieu_ngang': [ngang],
        'tong_so_tang': [stang],
        'so_phong_ngu': [pngu],
        'loai_hinh': [loai],
        'giay_to_phap_ly': [giay_to_phap_ly],
        'tinh_trang_noi_that': [tinh_trang_noi_that],
        'huong_cua_chinh': [huong_cua_chinh],
        'dac_diem': [dac_diem],
        'quan_huyen': [quan]
    }
    df = pd.DataFrame(data)
    
    df['dien_tich_dat_log'] = np.log1p(df['dien_tich_dat'])
    df['dien_tich_su_dung_log'] = np.log1p(df['dien_tich_su_dung'])
    df['chieu_ngang_log'] = np.log1p(df['chieu_ngang'])
    df['tong_so_tang_log'] = np.log1p(df['tong_so_tang'])
    df['so_phong_ngu_log'] = np.log1p(df['so_phong_ngu'])
    
    numerical_features = ['dien_tich_dat_log', 'dien_tich_su_dung_log', 'chieu_ngang_log', 'tong_so_tang_log', 'so_phong_ngu_log']
    categorical_features = ['loai_hinh', 'giay_to_phap_ly', 'tinh_trang_noi_that', 'huong_cua_chinh', 'dac_diem', 'quan_huyen']
    df = df[numerical_features + categorical_features]
    
    X_transformed = preprocessor.transform(df)
    pred_log = model.predict(X_transformed)[0]
    return np.expm1(pred_log)

model = joblib.load('model_gia_nha_xgboost_2.pkl') 
preprocessor = joblib.load('preprocessor_2.pkl')
with open('categories_2.json', 'r', encoding='utf-8') as f:
    cats = json.load(f)

print("---")
for q in cats['quan_huyen']:
    gia = predict_price_single(50, 100, 4, 2, 2, 'Nhà ngõ, hẻm', 'da_co_so', 'noi_that_day_du', 'Đông Nam', 'Hẻm xe hơi', q, preprocessor, model)
    print(f"Quận: {q} - Giá: {gia:.2f} tỷ")
print("---")
