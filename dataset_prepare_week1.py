#!/usr/bin/env python
# coding: utf-8

# In[8]:


#question: 剩下的15天舍弃
import os
import sys
sys.path.append(r'/mnt/raw_code/trend_submit/trend_code_submit')
# sys.path.append(r'C:\Users\Zhiyong\Desktop\trend_code_submit')
from Data.chart_library import DrawOHLC
import pandas as pd
from pandas.tseries.offsets import MonthEnd
from PIL import Image
import numpy as np
from tqdm import tqdm
import pickle
import warnings
from matplotlib import pyplot as plt
warnings.filterwarnings("ignore")


# In[9]:


#==================导入使用的价格数据========================
print('我已开始运行')

df = pd.DataFrame()
df1 = pd.DataFrame()
df2 = pd.DataFrame()

# 定义文件夹路径列表  
folders = ["00-05","05-10","10-15","15-20","20-25"]  
n = 0
# 遍历每个文件夹  
for folder in folders:  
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


# In[10]:


#提取月末最后一个样本
print('提取月末最后一个样本')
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
print('计算移动均线')
df['ma5'] = df.groupby(['StockID'], group_keys=False)['Close'].rolling(window=5).mean().reset_index(level=0, drop=True)
df['ma10'] = df.groupby(['StockID'], group_keys=False)['Close'].rolling(window=10).mean().reset_index(level=0, drop=True)
df['ma20'] = df.groupby(['StockID'], group_keys=False)['Close'].rolling(window=20).mean().reset_index(level=0, drop=True)

#==================剔除停牌、ST、交易月份小于半年的数据========================
# In[11]:
# 读取CSV文件
print('剔除停牌、ST')
df_ST = pd.read_csv('个股停牌标识日.csv')  
df_ST.rename(columns={'Stkcd': 'StockID','Suspdate':'date'}, inplace=True)
print('提取“个股停牌标识日”列并赋值给df_ST')
df_ST['date'] = pd.to_datetime(df_ST['date'])
print('1')
df = pd.merge(df, df_ST, on=['StockID', 'date'], how='left')
print('剔除ing')
df = df[~((df['AllDay'] == 'Y') | (df['ST'] == 'Y'))]

print('剔除上市小于半年的数据')
df_listing = pd.read_csv('listing.csv')  
df_listing['Listdt'] = pd.to_datetime(df_listing['Listdt'])
df_listing.rename(columns={'Stkcd': 'StockID'}, inplace=True)
# 删除辅助列
df_listing = df_listing.drop(columns=['Stknme'])
# 计算每个股票的最早上市日期
df_listing['cutoff_date'] = df_listing['Listdt'] + pd.DateOffset(months=6)  # 6个月后
# 合并到原数据
df = df.merge(df_listing[['StockID', 'cutoff_date']], on='StockID')
# 过滤数据，剔除前六个月的记录
df = df[df['date'] >= df['cutoff_date']]
# 删除辅助列
df = df.drop(columns=['cutoff_date'])
# 过滤掉所有 'date' 小于 2000 年的数据
df = df[df['date'] >= '2000-01-01']

#==================剔除不活跃股票======================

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

#==================剔除上月开盘日不足75%，总交易月份小于6个月的股票======================
print('生成df中')
import pandas as pd 
import numpy as np 
from tqdm import tqdm 
 
# 1. 复制数据并排序 
df_try = df.copy() 
df_try['date'] = pd.to_datetime(df_try['date']) 
df_try = df_try.sort_values(by=['StockID',  'date'])
 
# 2. 确保收益率列为数值 
df_try['Ret'] = pd.to_numeric(df_try['Ret'],  errors='coerce')
 
# 3. 计算累计收益率（每5天作为时间节点）
def calculate_cumulative_returns_interval(group):
    group = group.sort_values('date') # 按日期排序 
    dates = group['date'].unique()# 获取所有唯一的日期 
    days_diff = (dates - dates[0]).days # 计算每个日期相对于第一个上市日的天数差 
    group['time_node'] = False # 初始化时间节点列 
    
    # 找出每5天的时间节点 
    for i in range(len(dates)):
        if days_diff[i] % 5 == 0:
            # print(days_diff[i])
            current_date = dates[i]
            group.loc[group['date']  == current_date, 'time_node'] = True 
    
    # 计算未来收益率（基于每5天的时间节点）
    # 计算未来5天、20天、60天的累计收益率 
    group['Ret_5d'] = group['Ret'].rolling(window=5, min_periods=1).apply(lambda x: (1 + x).prod() - 1, raw=True).shift(-5)
    group['Ret_20d'] = group['Ret'].rolling(window=20, min_periods=1).apply(lambda x: (1 + x).prod() - 1, raw=True).shift(-20)
    group['Ret_60d'] = group['Ret'].rolling(window=60, min_periods=1).apply(lambda x: (1 + x).prod() - 1, raw=True).shift(-60)
    
    return group 

# df_try = df_try.groupby('StockID',  group_keys=False).apply(calculate_cumulative_returns_interval)
# 直接应用函数，不使用 groupby
df_try = calculate_cumulative_returns_interval(df_try)
# 4. 计算每只股票每个月的天数和开盘天数 
df_try['day_num'] = df_try.groupby(['StockID',  'year', 'month'])['day'].transform('count')
df_try['day_num_max'] = df_try.groupby(['year',  'month'])['day_num'].transform('max')
 
# 5. 只保留每隔5天的时间节点数据 
df_try_last = df_try[df_try['time_node']].copy().reset_index(drop=True)


# 创建一个新的组合字段 year_month 
df_try_last['year_month'] = df_try_last['year'].astype(str) + '-' + df_try_last['month'].astype(str)
# 6. 计算每个股票总月份数 
df_try_last['month_num'] = df_try_last.groupby(['StockID'])['year_month'].transform('nunique') 
 
# 7. 剔除不符合条件的数据 
# 找到需要剔除的行的索引 
remove_indices = df_try_last[df_try_last['day_num'] < 0.75 * df_try_last['day_num_max']].index 
# 创建布尔型Series标记需要剔除的行 
remove_mask = pd.Series(False, index=df_try_last.index) 
remove_mask[remove_indices] = True  # 直接标记需要剔除的行 
 
# 剔除不符合条件的数据 
df_try_last = df_try_last[~remove_mask]
 
# 8. 只保留需要的列 
df_result = df_try_last[['StockID', 'date', 'Ret_5d', 'Ret_20d', 'Ret_60d', 'MarketCap']]
# 剔除首尾各一行数据以避免边缘效应 
df_result = df_result.groupby('StockID').apply(lambda  x: x.iloc[:]).reset_index(drop=True) 
 
print('生成完成！')

# In[12]:


#====================  绘制图像  ====================#
print('绘制图像中')

df_draw = df[['StockID', 'date', 'Open', 'High', 'Low', 'Close', 'Vol', 'ma5', 'ma10', 'ma20']].copy()
df_draw['date'] = pd.to_datetime(df_draw['date'])
df_draw = df_draw.sort_values(by=['StockID', 'date'])

# 筛选出 StockID 大于 660 的行
df_align = df_result
df_align['date'] = pd.to_datetime(df_align['date'])
# 拼接 df_result 的 'max_day' 和 'stock_id' 列
df_align['key'] = df_align['date'].astype(str) + ' 00:00:00' + f"的股票" + df_align['StockID'].astype(str)

img_dict = {}

for stock_id in tqdm(df_draw['StockID'].unique()):  
    df_stock = df_draw[df_draw['StockID'] == stock_id].copy().reset_index(drop=True)

    # 选取每5条数据的时间点
    time_nodes = df_result[df_result['StockID'] == stock_id]['date'].tolist()

    for time_node in time_nodes:
        # print(time_node)
        # 找到该时间节点的索引
        if time_node in df_stock['date'].values:
            end_idx = df_stock[df_stock['date'] == time_node].index[0]
        else:
            print(time_node,'is not in time_nodes')
            continue  # 如果时间点不存在，则跳过

        # 获取时间节点的过去5天数据
        df_temp = df_stock.iloc[max(0, end_idx - 4): end_idx + 1]  

        # 确保数据完整
        if len(df_temp) < 5:
            continue
        
        # 归一化数据
        df_temp = df_temp.reset_index(drop=True)
        a = df_temp.iloc[0]['Close']
        df_temp[['Open', 'High', 'Low', 'Close', 'ma5']] /= a

        # 绘制 OHLC 图表
        try:
            # print(df_temp)
            drawer = DrawOHLC(df_temp, has_volume_bar=True, ma_lags=[5], chart_type="bar")
            img = drawer.draw_image().convert('L')  # 获取图像
            array = np.array(img, dtype=np.uint8)  # 转换为 numpy 数组
            key = f"{time_node}的股票{stock_id}"
            # 只在 df_align 中的 'key' 存在时才存储到 img_dict
            if key in df_align['key'].values:
                img_dict[key] = array
            else:
                # print(f"Warning: Key '{key}' not found in df_align. Skipping.")
                continue
            img_dict[key] = array  # 存入字典
            
        except Exception as e:
            continue  # 遇到异常就跳过
    if stock_id > 300000:
        break
print(f"生成 {len(img_dict)} 张图像")
# img_dict



# In[ ]:


# 只筛选出 df_align['key'] 存在于 img_dict.keys() 中的行
df_result_filtered = df_align[df_align['key'].isin(img_dict.keys())]

print(len(df_result_filtered))
# 删除临时的 'key' 列
df_result_filtered = df_result_filtered.drop(columns=['key'])

# 切割数据，分为 2010.1.1 之前和之后
split_date = pd.to_datetime('2010-01-01')

# 切分为两份
df_train = df_result_filtered[df_result_filtered['date'] < split_date]
df_test = df_result_filtered[df_result_filtered['date'] >= split_date]

# 保存为 csv 文件
df_train.to_csv(r'/mnt/my_data/train_data_weekspl1.csv', index=False)
df_test.to_csv(r'/mnt/my_data/test_data_weekspl1.csv', index=False)

# 指定保存文件的路径
output_file_path_train = r'/mnt/my_data/train_img_dict_weekspl1.pkl'
output_file_path_test = r'/mnt/my_data/test_img_dict_weekspl1.pkl'

# 切分字典，分为 2010.1.1 之前和之后
train_img_dict = {key: value for key, value in img_dict.items() if pd.to_datetime(key.split('的股票')[0]) < split_date}
test_img_dict = {key: value for key, value in img_dict.items() if pd.to_datetime(key.split('的股票')[0]) >= split_date}

# 将 img_dict 保存为 .pkl 文件
with open(output_file_path_train, 'wb') as file:
    pickle.dump(train_img_dict, file)

with open(output_file_path_test, 'wb') as file:
    pickle.dump(test_img_dict, file)


