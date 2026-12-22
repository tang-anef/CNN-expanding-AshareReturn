#!/usr/bin/env python
# coding: utf-8

# In[8]:


#question: 剩下的15天舍弃
import os
import sys
sys.path.append(r'/mnt/raw_code/trend_submit/trend_code_submit')
from Data.chart_library import DrawOHLC
import pandas as pd
from pandas.tseries.offsets import MonthEnd
from PIL import Image
import numpy as np
from tqdm import tqdm
import pickle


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

#==================剔除停牌、ST========================
# In[11]:
# 读取CSV文件
df_ST = pd.read_csv('个股停牌标识日.csv')  
df_ST.rename(columns={'Stkcd': 'StockID','Suspdate':'date'}, inplace=True)
# 提取“个股停牌标识日”列并赋值给df_ST
df_ST['date'] = pd.to_datetime(df_ST['date'])
df = pd.merge(df, df_ST, on=['StockID', 'date'], how='left')
df = df[~((df['AllDay'] == 'Y') | (df['ST'] == 'Y'))]


#==================剔除上月开盘日不足75%，总交易月份小于6个月的股票======================
# 1. 确保对原始数据进行复制和排序
print('正在生成df_result')
df_try = df.copy()
df_try['date'] = pd.to_datetime(df_try['date'])
df_try = df_try.sort_values(by=['StockID', 'date'])

# 2. 确保 Ret 列为数值类型
df_try['Ret'] = pd.to_numeric(df_try['Ret'], errors='coerce')

# 3. 确保每个月的最后一天
df_try['max_day'] = df_try.groupby(['StockID','year','month'])['day'].transform('max')

# 计算每只股票每个月的天数、每个月的开盘天数
df_try['day_num'] = df_try.groupby(['StockID','year','month'])['day'].transform('count')
df_try['day_num_max'] = df_try.groupby(['year','month'])['day_num'].transform('max')

# 4. 计算每个月的累计收益率
df_try['Ret_month'] = df_try.groupby(['StockID', 'year', 'month'])['Ret'].transform(lambda x: (1 + x).prod() - 1)

# 5. 计算未来 5 天、20 天、60 天的累计收益率
def calculate_cumulative_returns_rolling(group):
    if isinstance(group, pd.DataFrame):
        group['Ret_5d'] = group['Ret'].rolling(window=5, min_periods=1).apply(lambda x: (1 + x).prod() - 1, raw=True).shift(-5)
        group['Ret_20d'] = group['Ret'].rolling(window=20, min_periods=1).apply(lambda x: (1 + x).prod() - 1, raw=True).shift(-20)
        group['Ret_60d'] = group['Ret'].rolling(window=60, min_periods=1).apply(lambda x: (1 + x).prod() - 1, raw=True).shift(-60)
    return group

# 对每只股票应用计算累计收益率函数
df_try = df_try.groupby('StockID').apply(calculate_cumulative_returns_rolling)

# 6. 只保留每个月的最后一天的数据
df_try_last = df_try[df_try['day'] == df_try['max_day']].copy()
df_try_last=df_try_last.reset_index(drop=True)
# 计算每个股票总月份数
df_try_last['month_num'] = df_try_last.groupby(['StockID'])['month'].transform('count')

# 剔除每一个'day_num'小于0.75*'day_num_max'的数据，以及每一个'month_num'小于6的数据
# 找到需要剔除的行的索引
remove_indices = df_try_last[df_try_last['day_num'] < 0.75 * df_try_last['day_num_max']].index
# 创建一个布尔型的 Series，用于标记需要剔除的行
remove_mask = pd.Series(False, index=df_try_last.index)
# 标记需要剔除的行的下一行
remove_mask[remove_indices + 1] = True
# 剔除每一个'day_num'小于0.75*'day_num_max'的数据，以及每一个'month_num'小于6的数据
df_try_last = df_try_last[~remove_mask & (df_try_last['month_num'] >= 6)]

# 7. 只保留需要的列
df_result = df_try_last[['StockID', 'date', 'Ret_5d', 'Ret_20d', 'Ret_60d', 'Ret_month','MarketCap']]
#df_result = df_result.drop(columns=['StockID'])
df_result['Ret_month']=df_result.groupby('StockID')['Ret_month'].shift(-1)

df_result=df_result.reset_index(drop=True)
#df_result=df_result.drop(columns=['level_1'])

df_result = df_result.groupby('StockID').apply(lambda x: x[1 :-1]).reset_index(drop=True)

# In[12]:


#==================清理图表========================
df = df[['StockID', 'date', 'Open', 'High', 'Low', 'Close', 'Vol','ma5','ma10','ma20']]
df.head()
# In[14]:


img_dict = {}
n = 0

# 筛选出 StockID 大于 660 的行
df_align = df_result
df_align['date'] = pd.to_datetime(df_align['date'])
# 拼接 df_result 的 'max_day' 和 'stock_id' 列
df_align['key'] = df_align['date'].astype(str) + ' 00:00:00' + f"的股票" + df_align['StockID'].astype(str)

# 1. 确保对原始数据进行复制和排序
df_draw = df.copy()
df_draw['date'] = pd.to_datetime(df_draw['date'])  # 确保日期格式正确
df_draw = df_draw.sort_values(by=['StockID', 'date'])  # 按照股票ID和日期排序

# 2. 确保每个月的最后一天
df_draw['year'] = df_draw['date'].dt.year
df_draw['month'] = df_draw['date'].dt.month

# 3. 获取每个月实际交易的最后一天
# 过滤掉没有交易数据的行
df_draw_valid = df_draw[df_draw['date'].notnull()]  # 保留有效日期
df_draw_valid['max_day'] = df_draw_valid.groupby(['StockID', 'year', 'month'])['date'].transform('max')

# 4. 更新原始数据中的 max_day 列
df_draw['max_day'] = df_draw_valid['max_day']

# 3. 计算每个月最后一条数据的前20条数据
for stock_id in tqdm(df_draw['StockID'].unique()): # 这里tqdm给循环加一下进度条，这样方便知道跑到什么位置了。
    #if stock_id > 1:
    #    break
    #     continue

    df_stock = df_draw[df_draw['StockID'] == stock_id].copy().reset_index()  # 提取当前股票的数据

    # 4. 获取每月最后一天的数据
    for month_end in df_stock['max_day'].unique():
        
        # 获取当前月份的最后一条数据的索引
        month_end_row = df_stock[df_stock['date'] == month_end].iloc[0]
        
        # 获取以月末为结束的前20条数据
        end_idx = df_stock[df_stock['date'] == month_end].index[0]  # 月末数据的索引
        df_temp = df_stock.iloc[end_idx - 19 : end_idx + 1]  # 用rolling方法获取前20天的数据
        
        # 确保 df_temp 包含 20 条数据
        if len(df_temp) < 20:
            # print(f"Warning: For stock {stock_id}, not enough data before month-end {month_end}. Skipping.")
            continue
        
        # 归一化数据
        df_temp = df_temp.reset_index(drop=True)
        a = df_temp.loc[0, 'Close']
        for i in range(len(df_temp)):
            df_temp.loc[i, 'Open'] = df_temp.loc[i, 'Open'] / a
            df_temp.loc[i, 'High'] = df_temp.loc[i, 'High'] / a
            df_temp.loc[i, 'Low'] = df_temp.loc[i, 'Low'] / a
            df_temp.loc[i, 'Close'] = df_temp.loc[i, 'Close'] / a
            df_temp.loc[i, 'ma20'] = df_temp.loc[i, 'ma20'] / a

        # 绘制 OHLC 图表
        try:
            drawer = DrawOHLC(df_temp, has_volume_bar=True, ma_lags=[20], chart_type="bar")
            img = drawer.draw_image().convert('L')  # 获取图像
            array = np.array(img, dtype=np.uint8)  # 转换为 numpy 数组
            # plt.imshow(array, cmap='gray')  # 使用 .T 转置图像数据
            # plt.show()
            
            # 获取对应的 key
            key = f"{df_temp['max_day'].iloc[-1]}的股票{stock_id}"

            # 只在 df_align 中的 'key' 存在时才存储到 img_dict
            if key in df_align['key'].values:
                img_dict[key] = array
            else:
                # print(f"Warning: Key '{key}' not found in df_align. Skipping.")
                continue
            
        except Exception as e:
            # print(f"Error drawing image for stock {stock_id} on {month_end}: {e}")
            continue

    # if stock_id > 6:
    #     break
    #     break
    # break  # 只处理第一个股票，删除这行后会处理所有股票

print(len(img_dict))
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
df_train.to_csv('train_data_active.csv', index=False)
df_test.to_csv('test_data_active.csv', index=False)


# In[ ]:


import pickle

# 指定保存文件的路径
output_file_path_train = '/mnt/my_data/train_img_dict_active.pkl'
output_file_path_test = '/mnt/my_data/test_img_dict_active.pkl'

# 切分字典，分为 2010.1.1 之前和之后
train_img_dict = {key: value for key, value in img_dict.items() if pd.to_datetime(key.split('的股票')[0]) < split_date}
test_img_dict = {key: value for key, value in img_dict.items() if pd.to_datetime(key.split('的股票')[0]) >= split_date}

# 将 img_dict 保存为 .pkl 文件
with open(output_file_path_train, 'wb') as file:
    pickle.dump(train_img_dict, file)

with open(output_file_path_test, 'wb') as file:
    pickle.dump(test_img_dict, file)


