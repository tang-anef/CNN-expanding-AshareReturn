# 设置变量
use_gpu = True #是否使用GPU
use_ramdon_split = False #是否使用随机分割：训练集和测试集
use_dataparallel = True #是否使用多卡并行

from thop import profile as thop_profile

import torch # 导入PyTorch库
print(torch.__version__) #打印PyTorch版本号
print(torch.cuda.is_available())
print(torch.version.cuda)

for i in range(torch.cuda.device_count()): # 打印GPU设备名称和数量
    print(torch.cuda.get_device_name(i))

import os
import sys
sys.path.insert(0, '..') # 把上级目录添加到变量中

sys.path.append(r'\mnt\Stock_CNN-main')
from models import baseline

# 导入自定义模块
# if use_gpu:
#    from utils.gpu_tools import *
#    os.environ["CUDA_VISIBLE_DEVICES"] = ','.join([ str(obj) for obj in select_gpu(query_gpu())])

import collections
from collections import abc
from pandas.tseries.offsets import MonthEnd

import time
import pickle
import datetime
import numpy as np
import pandas as pd
from tqdm import tqdm # 进度条

import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torch.utils.data import random_split
from torch.profiler import profile, record_function, ProfilerActivity # 分析模型性能
from torch.utils.tensorboard import SummaryWriter

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu") # 自动选择GPU或CPU
print(device)

os.environ["CUDA_VISIBLE_DEVICES"] = '0'# 选择GPU
os.environ["CUDA_LAUNCH_BLOCKING"] = '1'
os.environ["TORCH_USE_CUDA_DSA"] = '1'

torch.manual_seed(41) # 固定随机种子，以确保在多次运行代码时，随机数生成的结果是可重复的

IMAGE_WIDTH = {5: 15, 20: 60, 60: 180} # 图像宽度
IMAGE_HEIGHT = {5: 32, 20: 64, 60: 96}  # 图像高度

# 合并数据的函数
def merge_data():
    # 读取pkl文件
    with open('/mnt/my_data/train_img_dict_active.pkl', 'rb') as file: 
        train_img_dict = pickle.load(file)
    
    # 读取CSV文件
    label_df = pd.read_csv('/mnt/my_data/train_data_active.csv')
    
    # 读取test_img_dict，假设test_img_dict是以相同的方式存储在一个文件中
    with open('/mnt/my_data/test_img_dict_active.pkl', 'rb') as file: 
        test_img_dict = pickle.load(file)
    
    # 读取test_data（同样假设test_data的csv路径是这样）
    test_data = pd.read_csv('/mnt/my_data/test_data_active.csv')
    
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
    end_test_date = f'{decision_year}-12-31'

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
        self.img = torch.Tensor(img.copy()) #img 数据转换为PyTorch张量
        self.label = torch.Tensor(label)
        self.len = len(img)#计算了 img 数据的长度（即元素个数），用于表示数据集的大小。
  
    def __len__(self):
        return self.len

    def __getitem__(self, idx):
        return self.img[idx], self.label[idx]
    
def init_weights(m): 
    if isinstance(m, nn.Linear): #线性层
        torch.nn.init.xavier_uniform_(m.weight)
        m.bias.data.fill_(0.) # 偏置项初始化为0
    elif isinstance(m, nn.Conv2d): #卷积层
        torch.nn.init.xavier_uniform_(m.weight)# 使用xavier初始化

#train
def train_loop(dataloader, net, loss_fn, optimizer): 
    running_loss = 0.0  # 累计损失
    current = 0
    net.train()
    
    with tqdm(dataloader) as t:  # tqdm用于显示循环的进度
        for batch, (X, y) in enumerate(t):
            # 检查最后一批数据，若不符合要求则跳过
            if X.size(0) != 128:
                continue
            
            X = X.to(device)
            y = y.to(device)
            # 动态调整X的形状，确保X的大小是符合的
            X = X.view(X.size(0), -1)  # 将X变为(batch_size, -1)，-1让PyTorch根据数据自动计算
            
            y_pred = net(X)  # 前向传播
            loss = loss_fn(y_pred, y.long())  # 计算损失
            
            optimizer.zero_grad()  # 梯度清零
            loss.backward()  # 反向传播
            optimizer.step()  # 更新模型参数

            running_loss += loss.item() * len(X)  # 累计损失
            current += len(X)  # 累计样本数
            t.set_postfix({'running_loss': running_loss / current})

    return running_loss / current

# 同样修改 val_loop 中的 X 处理
def val_loop(dataloader, net, loss_fn):
    running_loss = 0.0  # 累计损失
    current = 0
    net.eval()  # 设置模型为评估模式
    
    with torch.no_grad():  # 禁用梯度计算，节省内存
        for batch, (X, y) in enumerate(dataloader):
            X = X.to(device)
            y = y.to(device)
            X = X.view(X.size(0), -1)  # 变形为(batch_size, -1)，自动计算每个样本的形状
            y_pred = net(X)  # 前向传播
            loss = loss_fn(y_pred, y.long())  # 计算损失

            running_loss += loss.item() * len(X)  # 累计损失
            current += len(X)  # 累计样本数

    return running_loss / current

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

for i in range(2024,2025):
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
        all_arrays = list(train_img_dict_sorted.values())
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
        label_df = train_data_sorted

        print(images.shape)
        print(label_df.shape)

        label_df['date']=pd.to_datetime(label_df['date'])+MonthEnd(0)

        #创建了训练集/验证集的数据加载器
        if not use_ramdon_split:  # 不使用随机划分
                train_val_ratio = 0.7
                split_idx = int(images.shape[0] * 0.7) # 划分点
                train_dataset = MyDataset(images[:split_idx], (label_df.Ret_20d > 0).values[:split_idx])# 训练集
                val_dataset = MyDataset(images[split_idx:], (label_df.Ret_20d > 0).values[split_idx:])# 验证集
        else: # 使用随机划分
                dataset = MyDataset(images, (label_df.Ret_20d > 0).values)
                train_val_ratio = 0.7
                train_dataset, val_dataset = random_split(dataset, \
                [int(dataset.len*train_val_ratio), dataset.len-int(dataset.len*train_val_ratio)], \
                generator=torch.Generator().manual_seed(42)) # 随机种子
                del dataset

        #从128, 256改成了384，怎么理解
        train_dataloader = DataLoader(train_dataset, batch_size=128, shuffle=True, pin_memory=True) # 训练集数据加载器
        val_dataloader = DataLoader(val_dataset, batch_size=256, shuffle=False, pin_memory=True)# 验证集数据加载器

        device = 'cuda:0' if use_gpu else 'cpu'
        export_onnx = True
        net = baseline.Net().to(device)
        net.apply(init_weights)

        if export_onnx:
                import torch.onnx
                x = torch.randn([1,1,64,60]).to(device)
                torch.onnx.export(net,               # model being run
                                x,                         # model input (or a tuple for multiple inputs)
                                "../cnn_baseline.onnx",   # where to save the model (can be a file or file-like object)
                                export_params=False,        # store the trained parameter weights inside the model file
                                opset_version=10,          # the ONNX version to export the model to
                                do_constant_folding=False,  # whether to execute constant folding for optimization
                                input_names = ['input_images'],   # the model's input names
                                output_names = ['output_prob'], # the model's output names
                                dynamic_axes={'input_images' : {0 : 'batch_size'},    # variable length axes
                                                'output_prob' : {0 : 'batch_size'}})

        count = 0
        for name, parameters in net.named_parameters():
                print(name, ':', parameters.size())
                count += parameters.numel()
        print('total_parameters : {}'.format(count))

        flops, params = thop_profile(net, inputs=(next(iter(train_dataloader))[0].to(device),)) # 计算FLOPs（浮点运算次数→复杂程度）和参数量
        print('FLOPs = ' + str(flops/1000**3) + 'G') # 单位转换为G
        print('Params = ' + str(params/1000**2) + 'M') # 单位转换为M

        inputs = next(iter(train_dataloader))[0].to(device) # 获取输入数据

        #记录模型性能
        with profile(activities=[ 
                ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
                with record_function("model_inference"):
                        net(inputs)

        prof.export_chrome_trace("../trace.json") # 导出性能数据
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))

        # 在满足使用GPU和数据并行的条件下，将模型移动到GPU上，并对其进行并行化处理，以便在多个GPU上高效地训练模型
        if use_gpu and use_dataparallel and 'DataParallel' not in str(type(net)): # 多卡训练
                net = net.to(device) # 模型移动到GPU上
                net = nn.DataParallel(net) # 模型并行化处理

        loss_fn = nn.CrossEntropyLoss()# pytorch中的定义损失函数
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-5) # 定义优化器，学习率

        start_epoch = 0 # 定义开始的epoch，从第几次epoch开始
        min_val_loss = 1e9 # 定义最小的损失函数
        last_min_ind = -1 # 定义最小损失函数的epoch
        early_stopping_epoch = 5 # 定义早停的epoch

        tb = SummaryWriter() 

        # 获取当前时间，用于创建保存模型的目录
        start_time = datetime.datetime.now().strftime('%Y%m%d_%H_%M_%S')
        # 创建保存模型的目录
        decision_year_str = str(decision_year)
        os.mkdir(os.path.join(r'/mnt/Stock_CNN-main/pt', decision_year_str))

        epochs = 100 # 定义训练的总 epoch 数

        # 从 start_epoch 开始，循环训练 epochs 次
        for t in range(start_epoch, epochs):
                print(f"Epoch {t}\n-------------------------------")# 打印当前 epoch 信息
                time.sleep(0.2) # 暂停 0.2 秒，避免打印信息过快

                train_loss = train_loop(train_dataloader, net, loss_fn, optimizer) # 调用 train_loop，获取训练损失
                val_loss = val_loop(val_dataloader, net, loss_fn) # 调用 val_loop，获取验证损失
                tb.add_histogram("train_loss", train_loss, t) # 将训练损失添加到 TensorBoard 中，为可视化

                # 保存模型参数
                #torch.save(net.st, r'C:\Users\Zhiyong\Desktop\CNN参考资料\Stock_CNN-main\Stock_CNN-main\pt'+os.sep+start_time+os.sep+'baseline_epoch_{}_train_{:5f}_val_{:5f}.pt'.format(t, train_loss, val_loss)) 
                # torch.save(net,os.path.join(r'/mnt/Stock_CNN-main/pt', start_time,'baseline_epoch_{}_train_{:5f}_val_{:5f}.pt'.format(t, train_loss, val_loss)))


                # 如果当前验证损失小于最小验证损失，则更新最小验证损失和最佳 epoch
                if val_loss < min_val_loss:
                        last_min_ind = t
                        min_val_loss = val_loss
                        torch.save(net,os.path.join(r'/mnt/Stock_CNN-main/pt', decision_year_str,'best_epoch.pt'))
                        print('存入','/mnt/Stock_CNN-main/pt', decision_year_str,'best_epoch.pt','，当前最佳epoch为',t,'，当前最小验证损失为',val_loss)

                # 如果当前 epoch 与最佳 epoch 之差大于等于 early_stopping_epoch，则停止训练，防止过拟合
                elif t - last_min_ind >= early_stopping_epoch:
                        break

        print('Done!')
        print('Best epoch: {}, val_loss: {}'.format(last_min_ind, min_val_loss))# 打印最佳 epoch 和对应的验证损失

#         # 获取字典中的所有值（二维数组） 
#         all_arrays = list(test_img_dict_sorted.values())
#         # 假设所有二维数组的形状相同（如果不同，需要进一步处理）
#         shape_2d = all_arrays[0].shape
#         num_slices = len(all_arrays)
#         # 创建三维矩阵
#         three_d_matrix = np.zeros((num_slices, shape_2d[0], shape_2d[1]), dtype=np.uint8)
#         # 将每个二维数组填充到三维矩阵中
#         for i, arr in enumerate(all_arrays):
#                 three_d_matrix[i] = arr
#         images=three_d_matrix

#         # 读取CSV文件
#         label_df = test_data_sorted

#         print(images.shape)
#         print(label_df.shape)

#         label_df['date']=pd.to_datetime(label_df['date'])+MonthEnd(0)
#         dataset = MyDataset(images, (label_df.Ret_20d > 0).values) 

#         test_dataloader = DataLoader(dataset, batch_size=1024, shuffle=False)
#         sys.path.append(r'/mnt/Stock_CNN-main')
#         net_path = os.path.join('/mnt/Stock_CNN-main/pt', decision_year_str, 'best_epoch.pt')
#         net = torch.load(net_path)
#         loss_fn = nn.CrossEntropyLoss()
#         test_loss, y_pred, y_target = eval_loop(test_dataloader, net, loss_fn)
#         predict_logit = (torch.nn.Softmax(dim=1)(y_pred)[:,1]).cpu().numpy()
#         predict_logit.shape
#         label_df['prob']=predict_logit
#         threshold = 0.
#         #label_df['ret'] = (predict_logit>threshold) * label_df.Ret_20d
#         label_df.head()
#         label_df.to_pickle(f'/mnt/Stock_CNN-main/notebooks/label_df_{decision_year}.pkl')