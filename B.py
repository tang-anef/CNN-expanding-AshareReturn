import pickle
import numpy as np
import pandas as pd
from tqdm import tqdm
from pandas.tseries.offsets import MonthEnd

import collections
from collections import abc

import os
import sys
sys.path.insert(0, '..')

use_gpu = True
import torch
for i in range(torch.cuda.device_count()):
    print(torch.cuda.get_device_name(i))

import torch
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)
    

#if use_gpu:
#    from utils.gpu_tools import *
#    os.environ["CUDA_VISIBLE_DEVICES"] = ','.join([ str(obj) for obj in select_gpu(query_gpu())])


os.environ["CUDA_VISIBLE_DEVICES"] = '0'
os.environ["CUDA_LAUNCH_BLOCKING"] = '1'
os.environ["TORCH_USE_CUDA_DSA"] = '1'

print(os.environ["CUDA_VISIBLE_DEVICES"])
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torch.utils.data import random_split

torch.manual_seed(42)

IMAGE_WIDTH = {5: 15, 20: 60, 60: 180}
IMAGE_HEIGHT = {5: 32, 20: 64, 60: 96}  


# 合并数据的函数
def merge_data():
    # 读取pkl文件
    with open('/mnt/my_data/train_img_dict_week.pkl', 'rb') as file: 
        train_img_dict = pickle.load(file)
    
    # 读取CSV文件
    label_df = pd.read_csv('/mnt/my_data/train_data_week.csv')
    
    # 读取test_img_dict，假设test_img_dict是以相同的方式存储在一个文件中
    with open('/mnt/my_data/test_img_dict_week.pkl', 'rb') as file: 
        test_img_dict = pickle.load(file)
    
    # 读取test_data（同样假设test_data的csv路径是这样）
    test_data = pd.read_csv('/mnt/my_data/test_data_week.csv')
    
    # 合并train_data和test_data
    full_data = pd.concat([label_df, test_data], ignore_index=True)
    
    # 合并train_img_dict和test_img_dict
    full_img_dict = {**train_img_dict, **test_img_dict}
    
    return full_data, full_img_dict

def split_data_by_decision_year(full_data, full_img_dict, decision_year):
    # 切割数据的时间段
    start_train_date = '2000-01-01'
    end_train_date = f'{decision_year}-01-01'
    start_test_date = f'{decision_year}-01-01'
    end_test_date = f'{decision_year+1}-01-01'

    # 切割dataframe，训练集是2000-2011年的数据，测试集是2012年的数据
    train_data = full_data[(full_data['date'] >= start_train_date) & (full_data['date'] <= end_train_date)]
    test_data = full_data[(full_data['date'] >= start_test_date) & (full_data['date'] <= end_test_date)]

    # 切割字典，训练集是2000-2011年的数据，测试集是2012年的数据
    train_img_dict = {date: img for date, img in full_img_dict.items() if start_train_date <= date <= end_train_date}
    test_img_dict = {date: img for date, img in full_img_dict.items() if start_test_date <= date <= end_test_date}
    
    return train_data, test_data, train_img_dict, test_img_dict

def sort_img_dict_by_stockid_and_date(img_dict):
    # 提取键并排序
    sorted_keys = sorted(
        img_dict.keys(),
        key=lambda x: (int(x.split('的')[-1].replace('股票', '')), x.split(' ')[0])  # 按股票ID（数字）和日期排序
    )
    sorted_dict = {key: img_dict[key] for key in sorted_keys}  # 构建排序后的字典
    return sorted_dict

def sort_dataframe(df):
    # 按照 'StockID' 和 'date' 排序
    return df.sort_values(by=['StockID', 'date'])

class MyDataset(Dataset):
    
    def __init__(self, img, label):
        self.img = torch.Tensor(img.copy())
        self.label = torch.Tensor(label)
        self.len = len(img)
  
    def __len__(self):
        return self.len

    def __getitem__(self, idx):
        return self.img[idx], self.label[idx]
    
def eval_loop(dataloader, net, loss_fn):
    
    running_loss = 0.0
    total_loss = 0.0
    current = 0
    net.eval()
    target = []
    predict = []
    with torch.no_grad():
        with tqdm(dataloader) as t:
            for batch, (X, y) in enumerate(t):              
                X = X.to(device)
                y = y.to(device)
                y = y.squeeze()  # 确保目标标签的维度是 (batch_size,)
                y_pred = net(X)
                target.append(y.detach())
                predict.append(y_pred.detach())
                loss = loss_fn(y_pred, y.long())
                print(loss)
                
                running_loss = (len(X) * loss.item() + running_loss * current) / (len(X) + current)
                current += len(X)
                t.set_postfix({'running_loss':running_loss})
            
    return total_loss, torch.cat(predict), torch.cat(target)

# 获取合并后的数据
full_data, full_img_dict = merge_data()

for i in range(2010,2025):
        decision_year=i
        # 根据决策年份进行数据切割
        train_data, test_data, train_img_dict, test_img_dict = split_data_by_decision_year(full_data, full_img_dict, decision_year)
        print(decision_year)

        # 对train_img_dict和test_img_dict排序
        train_img_dict_sorted = sort_img_dict_by_stockid_and_date(train_img_dict)
        test_img_dict_sorted = sort_img_dict_by_stockid_and_date(test_img_dict)
        # 对train_data和test_data排序
        train_data_sorted = sort_dataframe(train_data)
        test_data_sorted = sort_dataframe(test_data)

        # 获取字典中的所有值（二维数组） 
        all_arrays = list(test_img_dict_sorted.values())

        # 假设所有二维数组的形状相同（如果不同，需要进一步处理）
        shape_2d = all_arrays[0].shape
        num_slices = len(all_arrays)

        # 创建三维矩阵
        three_d_matrix = np.zeros((num_slices, shape_2d[0], shape_2d[1]), dtype=np.uint8)

        # 将每个二维数组填充到三维矩阵中
        for i, arr in enumerate(all_arrays):
            three_d_matrix[i] = arr

        images=three_d_matrix

        # 读取CSV文件
        label_df = test_data_sorted

        print(images.shape)
        print(label_df.shape)

        # label_df['date']=pd.to_datetime(label_df['date'])+MonthEnd(0)
        dataset = MyDataset(images, (label_df.Ret_5d > 0).values) 
        
        decision_year_str = str(decision_year)
        test_dataloader = DataLoader(dataset, batch_size=1024, shuffle=False)
        sys.path.append(r'/mnt/Stock_CNN-main')
        net_path = os.path.join('/mnt/Stock_CNN-main/week_pt', decision_year_str, 'best_epoch.pt')
        net = torch.load(net_path)
        loss_fn = nn.CrossEntropyLoss()
        test_loss, y_pred, y_target = eval_loop(test_dataloader, net, loss_fn)
        predict_logit = (torch.nn.Softmax(dim=1)(y_pred)[:,1]).cpu().numpy()
        predict_logit.shape
        label_df['prob'] = predict_logit
        threshold = 0.
        #label_df['ret'] = (predict_logit>threshold) * label_df.Ret_20d
        label_df.head()
        label_df.to_pickle(f'/mnt/Stock_CNN-main/notebooks/label_df_{decision_year}.pkl')