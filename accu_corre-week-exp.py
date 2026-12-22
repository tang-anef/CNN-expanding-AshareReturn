import pickle
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei']
plt.rcParams['axes.unicode_minus'] = False
import matplotlib
#matplotlib.use('Agg')
from pandas.tseries.offsets import MonthEnd
from datetime import date, timedelta
import os
# label_df_2010=pd.read_pickle(r'/mnt/Stock_CNN-main/notebooks/label_df_2010-week.pkl')
# label_df_2011=pd.read_pickle(r'/mnt/Stock_CNN-main/notebooks/label_df_2011-week.pkl')
# label_df_2012=pd.read_pickle(r'/mnt/Stock_CNN-main/notebooks/label_df_2012-week.pkl')
# label_df_2013=pd.read_pickle(r'/mnt/Stock_CNN-main/notebooks/label_df_2013-week.pkl')
# label_df_2014=pd.read_pickle(r'/mnt/Stock_CNN-main/notebooks/label_df_2014-week.pkl')
label_df_2015=pd.read_pickle(r'/mnt/Stock_CNN-main/notebooks/label_df_2015-week.pkl')
label_df_2016=pd.read_pickle(r'/mnt/Stock_CNN-main/notebooks/label_df_2016-week.pkl')
label_df_2017=pd.read_pickle(r'/mnt/Stock_CNN-main/notebooks/label_df_2017-week.pkl')
label_df_2018=pd.read_pickle(r'/mnt/Stock_CNN-main/notebooks/label_df_2018-week.pkl')
label_df_2019=pd.read_pickle(r'/mnt/Stock_CNN-main/notebooks/label_df_2019-week.pkl')
label_df_2020=pd.read_pickle(r'/mnt/Stock_CNN-main/notebooks/label_df_2020-week.pkl')
label_df_2021=pd.read_pickle(r'/mnt/Stock_CNN-main/notebooks/label_df_2021-week.pkl')
label_df_2022=pd.read_pickle(r'/mnt/Stock_CNN-main/notebooks/label_df_2022-week.pkl')
label_df_2023=pd.read_pickle(r'/mnt/Stock_CNN-main/notebooks/label_df_2023-week.pkl')
label_df_2024=pd.read_pickle(r'/mnt/Stock_CNN-main/notebooks/label_df_2024-week.pkl')
label_df = pd.concat([label_df_2015,label_df_2016,label_df_2017,label_df_2018,label_df_2019,
                       label_df_2020,label_df_2021,label_df_2022,label_df_2023,label_df_2024], ignore_index=True)
# label_df=pd.read_pickle(f'/mnt/Stock_CNN-main/notebooks/label_df_2015-2020.pkl')
print('我已开始运行')

df = pd.DataFrame()
df1 = pd.DataFrame()
df2 = pd.DataFrame()
# 定义文件夹路径列表  
folders = ["00-05","05-10","10-15","15-20","20-25"]  
n = 0
# 遍历每个文件夹  
for folder in folders:  
    #folder_path = os.path.join(r'D:\实证资产定价研究\Data\我的数据', folder)
    folder_path = os.path.join(r'/mnt/my_data', folder)
    print('now is a new folder',folder)  #设置个进度条
      
    # 获取文件夹中的所有CSV文件  
    csv_files = [f for f in os.listdir(folder_path) if f.startswith("TRD_Dalyr") and f.endswith(".csv")]  
    
    # 遍历每个CSV文件  
    for file in csv_files:  
        file_path = os.path.join(folder_path, file) 
        # print(file_path)
        df2 = pd.read_csv(file_path)
        df = pd.concat([df, df2], ignore_index=True)  
#提取月末最后一个样本
df.columns = ['StockID','date','Open','High','Low','Close','Vol','MarketCap','Ret']
df['Trdmnt']=pd.to_datetime(df['date'])+MonthEnd(0)

# 将日期转换为 datetime 类型，并提取月份
df['date'] = pd.to_datetime(df['date'])
df['day'] = df['date'].dt.day
df['month'] = df['date'].dt.month
df['year'] = df['date'].dt.year
df.sort_values(['StockID','date'],inplace=True)
df['adjust_factor'] = df.groupby(['StockID'], group_keys=False)['Ret'].apply(lambda x: (x + 1).cumprod())

# 这里利用收益率（包含现金红利）进行调整
df['Open']=(df['adjust_factor'].copy()*df['Open'])/df['Close']
df['High']=(df['adjust_factor'].copy()*df['High'])/df['Close']
df['Low']=(df['adjust_factor'].copy()*df['Low'])/df['Close']
df['Close']=df['adjust_factor'].copy()

del df['adjust_factor']

# 计算 5 日和 10 日,20日移动平均线
df['ma5'] = df.groupby(['StockID'], group_keys=False)['Close'].rolling(window=5).mean().reset_index(level=0, drop=True)
df['ma10'] = df.groupby(['StockID'], group_keys=False)['Close'].rolling(window=10).mean().reset_index(level=0, drop=True)
df['ma20'] = df.groupby(['StockID'], group_keys=False)['Close'].rolling(window=20).mean().reset_index(level=0, drop=True)
# 读取CSV文件
df_ST = pd.read_csv('/mnt/my_data/个股停牌标识日.csv')  
df_ST.rename(columns={'Stkcd': 'StockID','Suspdate':'date'}, inplace=True)
# 提取“个股停牌标识日”列并赋值给df_ST
df_ST['date'] = pd.to_datetime(df_ST['date'])
df = pd.merge(df, df_ST, on=['StockID', 'date'], how='left')
df = df[~((df['AllDay'] == 'Y') | (df['ST'] == 'Y'))]
# 1. 复制数据并排序 
df_try = df.copy() 
df_try['date'] = pd.to_datetime(df_try['date']) 
df_try = df_try.sort_values(by=['StockID',  'date'])
 
# 2. 确保收益率列为数值 
df_try['Ret'] = pd.to_numeric(df_try['Ret'],  errors='coerce')

# 4. 计算每只股票每个月的天数和开盘天数 
df_try['day_num'] = df_try.groupby(['StockID',  'year', 'month'])['day'].transform('count')
df_try['day_num_max'] = df_try.groupby(['year',  'month'])['day_num'].transform('max')

# 创建一个新的组合字段 year_month 
df_try['year_month'] = df_try['year'].astype(str) + '-' + df_try['month'].astype(str)
# 6. 计算每个股票总月份数 
df_try['month_num'] = df_try.groupby(['StockID'])['year_month'].transform('nunique') 
 
# 7. 剔除不符合条件的数据 
# 找到需要剔除的行的索引 
remove_indices = df_try[df_try['day_num'] < 0.75 * df_try['day_num_max']].index 
# 创建布尔型Series标记需要剔除的行 
remove_mask = pd.Series(False, index=df_try.index) 
remove_mask[remove_indices] = True  # 直接标记需要剔除的行 
print(df_try)
# 剔除不符合条件的数据 
df_try = df_try[~remove_mask]
 
# 8. 只保留需要的列 
df_result = df_try[['StockID', 'date', 'Ret', 'MarketCap']]
# 剔除首尾各一行数据以避免边缘效应 
df = df_result.groupby('StockID').apply(lambda  x: x.iloc[:]).reset_index(drop=True) 

import pandas as pd
import numpy as np
from tqdm import tqdm

# 确保数据的时间格式正确
df['date'] = pd.to_datetime(df['date'])
label_df['date'] = pd.to_datetime(label_df['date'])

# 初始化新的列
label_df['MOM_ret'] = np.nan
label_df['STR_ret'] = np.nan
label_df['WSTR_ret'] = np.nan

# 计算累计收益率的函数
def calculate_cumulative_return(stock_data, start_date, end_date):
    stock_data_in_range = stock_data[(stock_data['date'] >= start_date) & (stock_data['date'] <= end_date)]
    if stock_data_in_range.empty:
        return np.nan  # 避免空数据误导计算
    return (1 + stock_data_in_range['Ret']).prod() - 1

# 使用字典存储结果，避免逐行赋值的低效问题
results = {'index': [], 'MOM_ret': [],'STR_ret': [],'WSTR_ret': []}

# 处理每只股票
for stock_id, stock_data in tqdm(df.groupby('StockID'), desc="Processing Stocks"):
    stock_label_df = label_df[label_df['StockID'] == stock_id]

    for index, row in stock_label_df.iterrows():
        current_date = row['date']
        
        # 计算MOM (过去2-12个月)
        start_date_mom = current_date - pd.DateOffset(months=12)
        end_date_mom = current_date - pd.DateOffset(months=2)
        cumulative_return_mom = calculate_cumulative_return(stock_data, start_date_mom, end_date_mom)
        
        # 计算STR (过去1个月)
        start_date_str = current_date - pd.DateOffset(months=1)
        end_date_str = current_date - pd.Timedelta(days=1)
        cumulative_return_str = calculate_cumulative_return(stock_data, start_date_str, end_date_str)
        
        # 计算WSTR (过去7天)
        start_date_wstr = current_date - pd.Timedelta(days=7)
        end_date_wstr = current_date - pd.Timedelta(days=1)
        cumulative_return_wstr = calculate_cumulative_return(stock_data, start_date_wstr, end_date_wstr)
        
        # 存储结果，避免逐行写入DataFrame
        results['index'].append(index)
        results['MOM_ret'].append(cumulative_return_mom)
        results['STR_ret'].append(cumulative_return_str)
        results['WSTR_ret'].append(cumulative_return_wstr)

# 一次性更新 label_df，提高性能
label_df.loc[results['index'], ['MOM_ret', 'STR_ret', 'WSTR_ret']] = np.array([results['MOM_ret'], results['STR_ret'], results['WSTR_ret']]).T

print("计算完成！")
print('label_df:',label_df)
def convert_date_to_sunday(d):
    """将日期转换为最近的星期日"""
    if pd.isna(d):  # 处理 NaT（空值）
        return None
    if isinstance(d, str):  # 避免字符串格式的日期
        d = datetime.fromisoformat(d)

    if isinstance(d, pd.Timestamp):  # pandas 时间戳
        d = d.to_pydatetime()
    # 计算距离最近的星期天
    return d - timedelta(days=d.weekday() + 1) if d.weekday() != 6 else d


# 添加新列，存储处理后的日期
label_df['date'] = pd.to_datetime(label_df['date'], errors='coerce')
label_df['new_date'] = label_df['date'].apply(convert_date_to_sunday)
label_df['new_date'] = pd.to_datetime(label_df['new_date'], errors='coerce')
label_df = label_df.drop('date', axis=1)
# 方法一：使用 rename() 方法
label_df = label_df.rename(columns={'new_date': 'date'})
print('label_df:',label_df)
df_cal = label_df.copy()
df_cal['date'] = pd.to_datetime(df_cal['date'])  # 确保日期格式
df_cal = df_cal.sort_values(by=['StockID', 'date'])
df_cal['Size'] = df_cal['MarketCap']
# 计算 MOM 信号的涨跌（基于横截面中位数划分，不受 NaN 影响）
median_mom = df_cal.groupby('date')['MOM_ret'].transform(lambda x: x.median(skipna=True))
df_cal['MOM_signal'] = (df_cal['MOM_ret'] > median_mom).astype(int)
median_str = df_cal.groupby('date')['STR_ret'].transform(lambda x: x.median(skipna=True))
df_cal['STR_signal'] = (df_cal['STR_ret'] <= median_str).astype(int)  # 反
median_wstr = df_cal.groupby('date')['WSTR_ret'].transform(lambda x: x.median(skipna=True))
df_cal['WSTR_signal'] = (df_cal['WSTR_ret'] <= median_wstr).astype(int)  # 反向
median_size = df_cal.groupby('date')['Size'].transform(lambda x: x.median(skipna=True))
df_cal['Size_signal'] = (df_cal['Size'] <= median_size).astype(int)
df_cal.to_csv('/mnt/my_data/traditional_factor.csv')


# 计算 y_true 和 y_pred
df_cal['y_pred'] = (df_cal['prob'] > 0.5).astype(int)
df_cal['y_true'] = (df_cal['Ret_5d'] > 0).astype(int)  # 未来涨跌方向

# 计算预测准确率
accuracy_mom = df_cal['MOM_signal'].eq(df_cal['y_true']).mean()
accuracy_str = df_cal['STR_signal'].eq(df_cal['y_true']).mean()
accuracy_wstr = df_cal['WSTR_signal'].eq(df_cal['y_true']).mean()
accuracy_size = df_cal['Size_signal'].eq(df_cal['y_true']).mean()
# 计算 y_pred 的预测准确率
accuracy_prob = df_cal['y_pred'].eq(df_cal['y_true']).mean()

# 输出结果
print(f"Accuracy (Model Prediction): {accuracy_prob:.4f}")
print(f"Accuracy (WSTR): {accuracy_wstr:.4f}")
print(f"Accuracy (STR): {accuracy_str:.4f}")
print(f"Accuracy (MOM): {accuracy_mom:.4f}")
print(f"Size（市值）准确率: {accuracy_size:.4f}")
# 定义一个函数来计算每个信号的时间序列平均相关性
def compute_signal_correlation(signal_name):
    correlation_series = df_cal.groupby('date').apply(
        lambda group: group[signal_name].corr(group['y_true'])
    )
    return correlation_series.mean()

# 计算每个信号的时间序列平均相关性
correlation_size = compute_signal_correlation('Size_signal')
correlation_wstr = compute_signal_correlation('WSTR_signal')
correlation_str = compute_signal_correlation('STR_signal')
correlation_mom = compute_signal_correlation('MOM_signal')
correlation_prob = compute_signal_correlation('y_pred')

# 输出各个信号的相关性
print(f"Size 与 Ret_5d 的平均相关性: {correlation_size:.4f}")
print(f"WSTR 与 Ret_5d 的平均相关性: {correlation_wstr:.4f}")
print(f"STR 与 Ret_5d 的平均相关性: {correlation_str:.4f}")
print(f"MOM 与 Ret_5d 的平均相关性: {correlation_mom:.4f}")
print(f"prob 与 Ret_5d 的平均相关性: {correlation_prob:.4f}")