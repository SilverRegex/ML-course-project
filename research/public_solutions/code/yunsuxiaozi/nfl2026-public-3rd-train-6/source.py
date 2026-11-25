# Cell 1
!pip install scikit-learn==1.7.0

# Cell 3
from sklearn.model_selection import GroupKFold
import numpy as np
import pandas as pd
import os
import random
import pathlib
from tqdm import tqdm
import copy
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

# Cell 5
FIELD_WIDTH: float = 120.0
FIELD_HEIGHT: float = 53.3
MAX_PLAYER_NUM: int = 22
MAX_IN_PLAYER_NUM: int = 22
MAX_OUT_PLAYER_NUM: int = 22
player_roles = ['Defensive Coverage', 'Targeted Receiver', 'Passer', 'Other Route Runner']
player_role_to_idx = {role: idx for idx, role in enumerate(player_roles)}
src_feat_names = ["x", "y", "s", "a", "dir", "o"]
src_feat_idx = {name: i for i, name in enumerate(src_feat_names)}

# Pre-computed feature statistics
feature_mean = {'x': 60.82776974002471,
                'y': 26.66586819309761,
                'ori_sin': -0.028771674664162084,
                'ori_cos': -0.0860770011312027,
                'distance_to_ball': 19.420012294946886,
                'distance_to_receiver': 13.905649795712955,
                'ball_land_x_dx': 4.807716986443858,
                'ball_land_y_dy': -0.6598223350763681,
                'receiver_dx': -3.034959448458881,
                'receiver_dy': -0.3004955149788581,
                'dir_sin_s': -0.04365514987349996,
                'dir_cos_s': 1.7474138934015886,
                'dir_sin_a': -0.022489013627792452,
                'dir_cos_a': 1.0584119108147563,
                'diff_dir_o_sin': -0.0064997680282648995,
                'diff_dir_o_cos': 0.1363704308055112,
                'player_role_encoded': 1.1193698534538628,
                'num_frame_output': 11.64147,
                'passer_x': 49.05013399503722,
                'passer_y': 26.528289259127966,
                'ball_land_x': 65.33169440307206,
                'ball_land_y': 26.221190352646918,
                'rot_x': -12.97965036,
                'rot_y': 0.54228895,
                'dir_sin': -0.008201030098231301,
                'dir_cos': 0.45047703362132063,
                'a': 2.118334968043749,
                's': 3.0198784693373515,
                'diff_x': 0.1789712431138102,
                'diff_y': -0.004446990066127387,
                'player_last_x': 60.82776974002471,
                'player_last_y': 26.66586819309761,
                'passer_last_x': 49.05013399503722,
                'passer_last_y': 26.528289259127966,
                }


feature_std = {'x': 23.479941313323085,
               'y': 10.00749618625406,
               'ori_sin': 0.543936436139763,
               'ori_cos': 0.8342039901959803,
               'distance_to_ball': 10.76441761817005,
               'distance_to_receiver': 8.820358107267353,
               'ball_land_x_dx': 12.124398080266454,
               'ball_land_y_dy': 17.957146201379818,
               'receiver_dx': 7.586012961533925,
               'receiver_dy': 14.293949140615915,
               'dir_sin_s': 2.29624100410567,
               'dir_cos_s': 2.399019308047086,
               'dir_sin_a': 1.5753721593310632, 'dir_cos_a': 1.699787386078158,
               'diff_dir_o_sin': 0.6532995066440124,
               'diff_dir_o_cos': 0.7446884008166831,
               'player_role_encoded': 1.3341219458609044,
               'num_frame_output': 5.3315372,
               'passer_x': 23.15646164494253,
               'passer_y': 4.039143779870031,
               'ball_land_x': 24.721183980071213,
               'ball_land_y': 15.253264763883333,
               'rot_x': 12.98279418,
               'rot_y': 12.47606231,
               'dir_sin': 0.6209186583613782,
               'dir_cos': 0.6414541045817329,
               'a': 1.4157939116699676,
               's': 2.227938568313042,
               'diff_x': 0.24064030768643296,
               'diff_y': 0.23067443165381496,
               'player_last_x': 23.479941313323085,
               'player_last_y': 10.00749618625406,
               'passer_last_x': 23.15646164494253,
               'passer_last_y': 4.039143779870031,
               }

#需要预测的特征和辅助特征的均值和方差.
target_mean = {'dx': 2.4863890033680556,'dy': -0.0003338034874301969,
               'sx': 0.24357714,'sy': -0.00259809,
               'ax': -0.00855656,'ay': 0.00024983,
               }
target_std = {'dx': 3.9917733048457364,'dy': 3.728388769750037,
              'sx': 0.30963882,'sy': 0.42498858,
              'ax': 0.02965129,'ay': 0.0291162
              }

# Cell 7
#固定随机种子,保证程序可以复现,具体每行代码什么意思没有深究.
def fix_seed(seed=0):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

#根据真实值和预测值计算分数(评估指标)的函数.
def calc_score(valid_df):
    diff = valid_df[["x", "y"]].values - valid_df[["pred_x", "pred_y"]].values
    score = (diff**2).mean()**0.5
    return score

# Cell 9
#为了让模型少学习一种模式.统一为从左向右进攻,另一种进攻就按中间旋转180度.
#这里因为输入和输出文件分开的,所以写了2个处理函数.
def unify_play_direction_input(df):
    df = df.copy()
    play_direction_mask = df["play_direction"] == "left"
    df.loc[play_direction_mask, "x"] = FIELD_WIDTH - df.loc[play_direction_mask, "x"]
    df.loc[play_direction_mask, "y"] = FIELD_HEIGHT - df.loc[play_direction_mask, "y"]
    df.loc[play_direction_mask, "ball_land_x"] = FIELD_WIDTH - df.loc[play_direction_mask, "ball_land_x"]
    df.loc[play_direction_mask, "ball_land_y"] = FIELD_HEIGHT - df.loc[play_direction_mask, "ball_land_y"]
    df.loc[play_direction_mask, "dir"] = (df.loc[play_direction_mask, "dir"] + 180.0) % 360.0
    df.loc[play_direction_mask, "o"] = (df.loc[play_direction_mask, "o"] + 180.0) % 360.0
    return df
def unify_play_direction_output(df):
    df = df.copy()
    play_direction_mask = df["play_direction"] == "left"
    df.loc[play_direction_mask, "x"] = FIELD_WIDTH - df.loc[play_direction_mask, "x"]
    df.loc[play_direction_mask, "y"] = FIELD_HEIGHT - df.loc[play_direction_mask, "y"]
    return df


def read_csvs(TRAIN_PATH):

    #这里应该是要使用的所有特征
    csv_cols = ['game_id', 'play_id', 'player_to_predict', 'nfl_id', 'frame_id',
                'play_direction', 'player_side', 'player_role',
                'x', 'y', 's', 'a', 'dir', 'o', 'num_frames_output', 'ball_land_x', 'ball_land_y']
    #比赛的id,每个视频片段的id,每个选手的id用字符串表示.
    df_dtype = {'game_id': str, "play_id": str, "nfl_id": str}

    
    #取出input的所有文件的path(str).
    input_paths = sorted(TRAIN_PATH.glob("input_2023_w*.csv"))
    #将input文件读取并拼接
    input_df = pd.concat((pd.read_csv(p, dtype=df_dtype, usecols=csv_cols)
                          for p in input_paths), ignore_index=True)
    #game和play组合新特征,具体到一个视频片段.
    input_df["game_play_id"] = input_df["game_id"] + "_" + input_df["play_id"]

    #dir,o翻转了一下,换了个参考0度,我感觉没什么用,也有可能是我没搞懂.
    input_df[["dir", "o"]] = (90.0 - input_df[["dir", "o"]]) % 360.0
    #数据统一为从左向右进攻,减少一种学习模式.
    input_df = unify_play_direction_input(input_df)

    #将input中的操作应用在output上,得到路径->读取+拼接,然后加game_play_id.
    output_paths = sorted(TRAIN_PATH.glob("output_2023_w*.csv"))
    output_df = pd.concat((pd.read_csv(p, dtype=df_dtype) 
                           for p in output_paths), ignore_index=True)
    output_df["game_play_id"] = output_df["game_id"] + "_" + output_df["play_id"]

    #取出需要预测的nfl_id的最后一帧的x和y的last(input_df)
    tmp_df = input_df[['game_id', 'play_id', 'nfl_id', 
                       'player_to_predict', 'play_direction', 'x', 'y']].copy()
    tmp_df = tmp_df.query("player_to_predict==True").drop("player_to_predict",
                                                          axis=1).reset_index(drop=True)
    tmp_df = tmp_df.rename({"x": "x_last", "y": "y_last"}, axis=1)
    tmp_df = tmp_df.drop_duplicates(subset=["game_id", "play_id", "nfl_id"],
                                    keep="last").reset_index(drop=True)
    #相当于给output数据加上x_last和y_last和player_direction.
    output_df = pd.merge(output_df, tmp_df, on=["game_id", "play_id", "nfl_id"],
                         how="inner", suffixes=("_exp", "_out"))
    
    #x_last和y_last因为是从input_df取的,input已经做对齐了,output只需要对x,y做对齐.
    output_df = unify_play_direction_output(output_df)
    return input_df, output_df


def make_fold_df(input_df, n_fold):
    #取出需要预测的所有的game_play_id.
    fold_df = input_df[["game_id", "play_id", "player_to_predict"]].copy()
    fold_df = fold_df[fold_df["player_to_predict"]==True].reset_index(drop=True)[["game_id", "play_id"]]
    fold_df = fold_df.drop_duplicates().reset_index(drop=True)
    fold_df["game_play_id"] = fold_df["game_id"] + "_" + fold_df["play_id"]

    #删除异常数据,比如太长了,模型预测3秒之后就效果不行了.
    too_long_ids = ["2023091100_3167", "2023122100_1450"]
    #没有passer这一角色的数据,据说测试数据没有这种异常情况,所以不用学了.
    no_passer_ids = ["2023091001_3216", "2023112606_4180", "2023121009_3594"]
    exclude_ids = too_long_ids + no_passer_ids
    #得到去掉异常game_play_id以后的game_play_id
    fold_df = fold_df[~fold_df["game_play_id"].isin(exclude_ids)].reset_index(drop=True)

    #1个种子,得到game_play_id进行kfold的fold.
    for seed in range(1):
        gkf = GroupKFold(n_splits=n_fold, shuffle=True, random_state=seed)
        fold_df[f"fold{seed}"] = -1
        for fold, (train_idx, val_idx) in enumerate(gkf.split(fold_df, groups=fold_df["game_id"])):
            fold_df.loc[val_idx, f"fold{seed}"] = fold

    return fold_df

#开始构造每个game_play_id的数据.
def make_data_dict(input_df, output_df):
    input_groups = input_df.groupby("game_play_id")
    output_groups = output_df.groupby("game_play_id")

    #所有的game_play_id去重排序后的结果.
    game_play_ids = sorted(input_df["game_play_id"].unique().tolist())
    #存储这步构造的结果.
    data_dict = {}
    #具体到一个game_play_id.
    for game_play_id in tqdm(game_play_ids):
        #根据具体的一个game_play_id到input和output里取数据.
        i_df = input_groups.get_group(game_play_id).reset_index(drop=True)
        o_df = output_groups.get_group(game_play_id).reset_index(drop=True)
        
        #input中nfl_id,player_role,player_to_predict的所有组合.
        i_info_df = i_df[["nfl_id", "player_role", "player_to_predict"]].drop_duplicates().reset_index(drop=True)
        #input和output中出现的所有的nfl_id
        i_nfl_ids = i_df["nfl_id"].drop_duplicates().values.copy()
        o_nfl_ids = o_df["nfl_id"].drop_duplicates().values.copy()
        #前面是需要预测的nfl_id,后面是不用预测的nfl_id.
        sort_order = [i for i, x in enumerate(i_nfl_ids) if x in set(o_nfl_ids)]
        sort_order += [i for i, x in enumerate(i_nfl_ids) if x not in set(o_nfl_ids)]

        #input和output有几个nfl_id
        num_player_input,num_player_output = len(i_nfl_ids),len(o_nfl_ids)
        #有几帧输入和几帧输出.
        num_frame_input,num_frame_output = len(i_df) // num_player_input,o_df["frame_id"].max()

        #核心6特征:坐标、速度、加速度、角度(dir,o),变成(有多少人,多少帧,每帧的特征)
        i_data = i_df[src_feat_names].values.astype(np.float32).reshape(num_player_input,num_frame_input, -1)
        #预测未来的坐标:(有多少人,多少帧,每帧的特征)
        o_data = o_df[["x", "y"]].values.astype(np.float32).reshape(num_player_output,num_frame_output, -1)
        #一个game_play_id中Target球手和Passer球手的运动轨迹.
        receiver_xy = i_df[i_df["player_role"] == "Targeted Receiver"][["x", "y"]].values.astype(np.float32)
        passer_xy = i_df[i_df["player_role"] == "Passer"][["x", "y"]].values.astype(np.float32)
        #一个game_play_id中的球的落点的位置.
        ball_land_xy = i_df.loc[0, ["ball_land_x", "ball_land_y"]].values.astype(np.float32)
        
        #数据按照是否要预测来排序,除了数据还有对应的球员(nfl_id)对应的信息info_df也要调整.
        i_data = i_data[sort_order]
        i_info_df = i_info_df.iloc[sort_order].reset_index(drop=True)
        #将这个game_play_id的数据存储起来.
        data_dict[game_play_id] = {
            "i_data": i_data,#输入(有多少人,多少帧,每帧的特征)
            "o_data": o_data,#输出(有多少人,多少帧,每帧的特征)
            "o_df": o_df,#output数据的df.
            "i_info_df": i_info_df,#输入球员对应的身份信息.
            "receiver_xy": receiver_xy,#这一game_play的target球手的轨迹
            "passer_xy": passer_xy,#这一game_play的passer球手的轨迹
            "ball_land_xy": ball_land_xy,##这一game_play的落球点
        }
    return data_dict

# Cell 11
class TrainDataset(torch.utils.data.Dataset):
    def __init__(self,
                 df,
                 data_dict,
                 CFG,
                 data_repeat_factor=1,
                 is_train=False,
                 ):
        pass
        #这里就是把传入的参数复制了一遍.
        self.df = df.copy()
        self.data_dict = data_dict.copy()
        #这里的参数应该是用历史2秒的数据来预测未来4.8秒的数据,太长的数据不参与训练因为预测也预测不准.
        self.input_sequence_size = CFG.input_sequence_size
        self.output_sequence_size = CFG.output_sequence_size
        self.data_repeat_factor = data_repeat_factor#数据repeat次数
        #判断是训练数据还是验证/测试数据.
        self.is_train = is_train
        #在之前只是读取数据,然后把数据按game_play_id存入data_dict字典,这些应该是额外要构造的特征.
        self.ext_feat_names = CFG.ext_feat_names.copy()
        #特征字符串和index的对应关系.
        self.ext_feat_idx = {name: i for i, name in enumerate(self.ext_feat_names)}

        #数据增强的操作,就是将轨迹加上个随机数,比如[1,2,3]变成[1.5,2.5,3.5].
        self.x_bias_std,self.y_bias_std=CFG.x_bias_std,CFG.y_bias_std
        #上下翻转,除了统一为从左往右进攻,还有左上往右下和左下往右上进攻,其实描述的是同一件事情。
        self.flipud_rate = CFG.flipud_rate

        #均匀旋转和高斯旋转,都是以最后一帧球员位置(x,y)的均值作为中心.
        #均匀的概率和高斯的概率,均匀就是0-360度随机选一个角度,高斯就是均值为0,然后设一个方差来生成旋转角度.
        self.angle_uni_rate = CFG.angle_uni_rate
        self.angle_std_rate = CFG.angle_std_rate
        self.angle_std = CFG.angle_std

        #原来用3秒预测1秒,数据input和output做调整就变成2.5秒预测1.5秒的数据增强.
        self.max_shift_size = CFG.max_shift_size#你自己想最大shift多少帧
        self.least_input_frame = 5#最少要几帧输入,没有输入可不行.
        self.frame_shift_rate = CFG.frame_shift_rate#进行shift操作的概率.

        #从字典取出额外特征的均值、方差.
        self.feat_mean = np.array([feature_mean[name] for name in self.ext_feat_names])
        self.feat_std = np.array([feature_std[name] for name in self.ext_feat_names])
        #取出dx,dy的均值方差
        self.target_mean = np.array([target_mean[name] for name in ("dx", "dy")])
        self.target_std = np.array([target_std[name] for name in ("dx", "dy")])
        #取出sx,sy,ax,ay的均值和方差.
        self.target_sa_mean = np.array([target_mean[name] for name in ("sx", "sy", "ax", "ay")])
        self.target_sa_std = np.array([target_std[name] for name in ("sx", "sy", "ax", "ay")])
        #player的last_xy的均值和方差
        self.player_last_xy_mean = np.array([feature_mean[name] for name in
                                             ("player_last_x", "player_last_y")])
        self.player_last_xy_std = np.array([feature_std[name] for name in 
                                            ("player_last_x", "player_last_y")])
        #传球手的last_xy的均值和方差
        self.passer_last_xy_mean = np.array([feature_mean[name] for name in 
                                             ("passer_last_x", "passer_last_y")])
        self.passer_last_xy_std = np.array([feature_std[name] for name in 
                                            ("passer_last_x", "passer_last_y")])
        #球落地点的的x,y的均值和方差
        self.ball_land_xy_mean = np.array([feature_mean[name] for name in 
                                           ("ball_land_x", "ball_land_y")])
        self.ball_land_xy_std = np.array([feature_std[name] for name in 
                                          ("ball_land_x", "ball_land_y")])
        #output有几帧的均值和方差.
        self.num_frame_output_mean = np.array([feature_mean[name] for name in ("num_frame_output",)])
        self.num_frame_output_std = np.array([feature_std[name] for name in ("num_frame_output",)])

        #这里验证集好像是一种叫法,self.df(fold_df)可以是训练集,也可以是验证集。就是显示'game_play_id'在哪一折.
        #特征:game_id\play_id\nfl_id\frame_id\x\y\game_play_id\play_direction\x_last\y_last
        valid_df = []
        for i in range(len(self.df)):
            #第i个game_play_id从字典里取出output_df的数据.
            data = self.data_dict[self.df.iloc[i]["game_play_id"]]
            valid_df.append(data["o_df"].copy())
        #每个game_play_id的output_df数据.
        self.valid_df = pd.concat(valid_df).reset_index(drop=True)
        
    #len就是看有多少个不同的game_play_id.
    def __len__(self):
        return len(self.df)* self.data_repeat_factor

    def target_scaling(self, target):
        return (target - self.target_mean) / self.target_std
    def feature_scaling(self, feature):
        return (feature - self.feat_mean) / self.feat_std
    def target_rescaling(self, target):
        return (target * self.target_std) + self.target_mean

    def feat_pad(self, x, max_num_player=MAX_PLAYER_NUM, input_sequence_size=20, val=0.0):

        pad0 = max_num_player - x.shape[0]
        pad1 = input_sequence_size - x.shape[1]
        #第1维度是player维度,如果选手的数量不足最大值,最后用0填充,作为虚拟球员.
        #第2维度是时序维度,如果input序列太短,就填充前面pad1个维度.
        #第3维度是特征维度,这个前后都不用填充.
        x = np.pad(x,
                   ((0, pad0), (pad1, 0), (0, 0)),
                   mode='constant',constant_values=val)
        return x

    def target_pad(self, x, max_num_player=MAX_PLAYER_NUM, output_sequence_size=48, val=0.0):

        pad0 = max_num_player - x.shape[0]
        pad1 = output_sequence_size - x.shape[1]
        #第一维度是player维度,输入有虚拟选手,输出也填充相同的.
        #第二维度是时序维度,输出序列太短,最后用0填充.
        #输出特征不用动.
        x = np.pad(x,
                   ((0, pad0), (0, pad1), (0, 0)),
                   mode='constant',constant_values=val)
        return x

    def __flipud__(self, i_data, o_data, ball_land_xy):
        if random.random() < self.flipud_rate:#小于概率进行增强.
            #传入的数据复制一份.
            i_data,o_data,ball_land_xy = i_data.copy(),o_data.copy(),ball_land_xy.copy()
            #所有人所有帧,根据src_feat_idx找到y特征对应的特征index,翻转,比如10变成43.3
            i_data[:, :, src_feat_idx["y"]] = FIELD_HEIGHT - i_data[:, :, src_feat_idx["y"]] 
            #角度满足加起来等于360度,因为是按照x轴进行翻转的,原来是150度就变成210度.
            i_data[:, :, src_feat_idx["dir"]] = (360.0 - i_data[:, :, src_feat_idx["dir"]]) % 360.0 
            i_data[:, :, src_feat_idx["o"]] = (360.0 - i_data[:, :, src_feat_idx["o"]]) % 360.0 
            #输出数据的x(index=0)不用动,y(index=1)同样翻转
            o_data[:, :, 1] = FIELD_HEIGHT - o_data[:, :, 1]  
            #球的落点也进行同样的翻转
            ball_land_xy[1] = FIELD_HEIGHT - ball_land_xy[1]  # y
        return i_data, o_data, ball_land_xy

    def __rotation__(self, i_data, o_data, ball_land_xy):
        #[0,1]分成3个区间,小于uni_rate均匀分布生成angle,在uni_rate和uni+std_rate之间用正态分布.
        #大于uni+std_rate什么都不做.
        r = random.random()
        if r >= self.angle_std_rate + self.angle_uni_rate:#当apply_rate为0的时候,也满足这个,合并为一句.
            return i_data, o_data, ball_land_xy,0.0# angle_rad,旋转了0度的意思,没有做数据增强.
        if r < self.angle_uni_rate:
            angle = np.random.uniform(0.0, 360.0)
        else:
            angle = np.random.normal(loc=0, scale=self.angle_std)%360
        
        #旋转角度转成弧度 pi/2
        angle_rad = np.deg2rad(angle)
        #每个人最后一帧的坐标求均值,作为旋转的中心.
        center = (i_data[:, -1, [src_feat_idx["x"], src_feat_idx["y"]]]).mean(axis=0)
        #逆时针旋转矩阵
        R = np.array([[np.cos(angle_rad), -np.sin(angle_rad)], 
                      [np.sin(angle_rad), np.cos(angle_rad)]])
        #所有人所有帧的(x,y)坐标.
        xy = i_data[:, :, [src_feat_idx["x"], src_feat_idx["y"]]]
        #得到旋转之后的坐标(把中心转移到(0,0),然后旋转,再把中心移回去)
        i_data[:, :, [src_feat_idx["x"], src_feat_idx["y"]]] = (xy - center) @ R.T + center
        #选手朝向和运动方向也需要逆时针旋转angle度(%360).
        i_data[:, :, [src_feat_idx["dir"], src_feat_idx["o"]]] += angle
        i_data[:, :, [src_feat_idx["dir"], src_feat_idx["o"]]] %= 360.0
        #输出数据的x,y以及球的落点也需要改变.
        xy = o_data[:, :, [0, 1]] 
        o_data[:, :, [0, 1]] = (xy - center) @ R.T + center
        ball_land_xy = (ball_land_xy - center) @ R.T + center
        #返回数据.
        return i_data, o_data, ball_land_xy, angle_rad

    def __frame_shift__(self, i_data, o_data):
        #输入和输出有多少帧的数据
        num_frame_output,num_frame_input = o_data.shape[1],i_data.shape[1]
        shift_size = 0
        if self.frame_shift_rate and random.random() < self.frame_shift_rate:
            #你自己想shift几帧和输入条件允许shift几帧综合考虑.
            max_size_from_input = min(self.max_shift_size, 
                                      #最大shift几帧,原来20帧,至少保留5帧,最大shift15帧.
                                      max(0, num_frame_input - self.least_input_frame)
                                     )
            #最终能够shift多少帧.
            max_size = min(max_size_from_input - 1, #shift了多少帧.
                           #还能接多少帧,就是加上这些shift帧的新的output不会超过帧数。
                           self.output_sequence_size - num_frame_output)
            
            if max_size >= 1:
                #正态分布的3sigma原则,所以为了保证最终shift_size是在[0,max_size]范围内.
                shift_size = abs(np.random.normal(0, max_size / 3.0))
                #四舍五入clip转int.
                shift_size = int(np.clip(np.round(shift_size), 0, max_size))
                #如果shift_size大于0才需要shift.
                if shift_size > 0:
                    #全部数据input后面shift_size帧,放到output里只需要(x,y)这2个特征
                    input_to_output_xy = i_data[:len(o_data), -shift_size:, :2]
                    #i_data保留前-shift_size帧
                    i_data = i_data[:, :-shift_size]
                    #o_data加上新增的几帧.
                    o_data = np.concatenate(
                        (input_to_output_xy.astype(o_data.dtype), o_data),
                        axis=1
                    )
        return i_data, o_data, shift_size

    def __xy_shift__(self, i_data, o_data, ball_land_xy):
        #如果x要偏移,正态分布生成偏移量,然后对输入、输出、球的落点都做偏移.
        if self.x_bias_std:
            x_shift = np.random.normal(loc=0.0, scale=self.x_bias_std)
            i_data[:, :, src_feat_idx["x"]] = i_data[:, :, src_feat_idx["x"]] + x_shift
            o_data[:, :, 0] = o_data[:, :, 0] + x_shift
            ball_land_xy[0] = ball_land_xy[0] + x_shift
        #如果y要偏移,正态分布生成偏移量,然后对输入、输出、球的落点都做偏移.
        if self.y_bias_std:
            y_shift = np.random.normal(loc=0.0, scale=self.y_bias_std)
            i_data[:, :, src_feat_idx["y"]] = i_data[:, :, src_feat_idx["y"]] + y_shift
            o_data[:, :, 1] = o_data[:, :, 1] + y_shift
            ball_land_xy[1] = ball_land_xy[1] + y_shift
        return i_data, o_data, ball_land_xy

    def __getitem__(self, i):
        #第i个样本就是第i个game_play_id.
        i = i % len(self.df)
        #根据第i个game_play_id取出数据字典:{}.
        data = self.data_dict[self.df.iloc[i]["game_play_id"]].copy()

        #从数据字典中取出输入、输出数据,每个球员的身份信息,球的落点.
        i_data,o_data = data["i_data"].copy(),data["o_data"].copy()
        i_info_df,ball_land_xy= data["i_info_df"].copy(),data["ball_land_xy"].copy()
        #i_info_df:["nfl_id", "player_role", "player_to_predict"]
        #接球者是哪几个人,传球者是哪几个人。
        receiver_idx = i_info_df.index[i_info_df["player_role"] == "Targeted Receiver"].tolist()[0]
        passer_idx = i_info_df.index[i_info_df["player_role"] == "Passer"].tolist()[0]

        frame_shift_size = 0.0
        #如果是训练数据,使用一系列的数据增强操作.
        if self.is_train:
            #原始数据用2秒预测1秒,现在用1.5秒预测1.5秒.
            i_data, o_data, frame_shift_size = self.__frame_shift__(i_data, o_data)
            #绕着所有球员的中心点旋转.
            i_data, o_data, ball_land_xy, _ = self.__rotation__(i_data, o_data, ball_land_xy)
            #对称x轴进行翻转.
            i_data, o_data, ball_land_xy = self.__flipud__(i_data, o_data, ball_land_xy)
            #对所有坐标(x,y)进行一个偏移.
            i_data, o_data, ball_land_xy = self.__xy_shift__(i_data, o_data, ball_land_xy)

        
        #有多少球员,多少输入和输出帧,这里有6个特征:["x", "y", "s", "a", "dir", "o"]
        num_player_input, num_frame_input, _ = i_data.shape
        num_player_output, num_frame_output, _ = o_data.shape

        #接球者全部的数据、传球这最后一帧的数据.
        receiver_xy,passer_xy= i_data[receiver_idx],i_data[passer_idx, -1]

        #准备构造额外特征,以及额外特征的index.
        ext_feat_idx,ext_feat_names = self.ext_feat_idx,self.ext_feat_names
        #存储(多少人,多少帧,多少特征)
        ext_data = np.zeros((num_player_input, num_frame_input, len(ext_feat_names)), dtype=np.float32)
        #这里就是构造x,y特征.
        ext_data[:, :, ext_feat_idx["x"]] = i_data[:, :, src_feat_idx["x"]].copy()
        ext_data[:, :, ext_feat_idx["y"]] = i_data[:, :, src_feat_idx["y"]].copy()
        #角度o转弧度pi/2,然后sin和cos特征.
        ext_data[:, :, ext_feat_idx["ori_sin"]] = np.sin(np.deg2rad(i_data[:, :, src_feat_idx["o"]]))
        ext_data[:, :, ext_feat_idx["ori_cos"]] = np.cos(np.deg2rad(i_data[:, :, src_feat_idx["o"]]))
        #速度*运动的角度的sin/cos.
        ext_data[:, :, ext_feat_idx["dir_sin_s"]] = np.sin(np.deg2rad(i_data[:, :, src_feat_idx["dir"]])) * i_data[:, :, src_feat_idx["s"]]
        ext_data[:, :, ext_feat_idx["dir_cos_s"]] = np.cos(np.deg2rad(i_data[:, :, src_feat_idx["dir"]])) * i_data[:, :, src_feat_idx["s"]]
        #球落点减去当前的球员的位置(相对的坐标)
        ext_data[:, :, ext_feat_idx["ball_land_x_dx"]] = ball_land_xy[0] - i_data[:, :, src_feat_idx["x"]]
        ext_data[:, :, ext_feat_idx["ball_land_y_dy"]] = ball_land_xy[1] - i_data[:, :, src_feat_idx["y"]]
        #相对接球球员的坐标.
        ext_data[:, :, ext_feat_idx["receiver_dx"]] = receiver_xy[:, 0] - i_data[:, :, src_feat_idx["x"]]
        ext_data[:, :, ext_feat_idx["receiver_dy"]] = receiver_xy[:, 1] - i_data[:, :, src_feat_idx["y"]]

        #预测的也是相对的坐标,所有球员相对最后一帧的位移.
        target_xy = o_data - i_data[:num_player_output, -1:, [ext_feat_idx["x"], ext_feat_idx["y"]]]
        #额外数据只需要最后留下输入模型的seq_size大小即可.
        ext_data = ext_data[:, -self.input_sequence_size:].copy()

        #所有球员最后2帧(x,y)坐标.
        last_xy_input = i_data[:len(o_data), -2:, [src_feat_idx["x"], src_feat_idx["y"]]].copy()
        #1帧的x,y的距离,就是速度,只不过是0.1秒单位而已.
        targets_s = np.diff(np.concatenate((last_xy_input, o_data), axis=1), axis=1)
        #速度的diff就是加速度.
        targets_a = np.diff(targets_s, axis=1)
        #它保留了input的最后2帧,速度diff去掉了1帧,所以它是从[1:]开始,就是output的速度.
        targets_s = targets_s[:, 1:].copy()
        #需要预测的2个target,速度和加速度.
        target_sa = np.concatenate((targets_s, targets_a), axis=2)

        #对额外特征和taregt进行标准化.
        ext_data,target_xy = self.feature_scaling(ext_data),self.target_scaling(target_xy)
        #target的速度和加速度也进行标准化.
        target_sa = (target_sa - self.target_sa_mean) / self.target_sa_std
        #将缺失值和无穷大替换为0,毕竟标准化会除以std.
        ext_data,target_xy,target_sa= np.nan_to_num(ext_data),np.nan_to_num(target_xy),np.nan_to_num(target_sa)

        #特征填充,球员不够最后用0替代,时序太短前面用0填充,特征不变.
        ext_data = self.feat_pad(ext_data)
        #目标填充.球员不够最后用0替代,时序太短后面用0填充,特征不变.
        target_xy = self.target_pad(target_xy)
        target_sa = self.target_pad(target_sa)
        #每个选手有一个player_role,4种身份分别映射成[0,1,2,3].
        player_role = [player_role_to_idx[role] for role in i_info_df["player_role"]]
        #得到onehot编码.
        player_role_onehot = np.identity(len(player_role_to_idx))[player_role]
        #输出有几帧进行标准化.
        num_frame_output_feat = (num_frame_output - self.num_frame_output_mean) / self.num_frame_output_std

        #每个球员最后一帧的(x,y)坐标,坐标用全局的均值和方差进行标准化.
        player_last_xy = i_data[:, -1, [src_feat_idx["x"], src_feat_idx["y"]]].copy()
        player_last_xy = (player_last_xy - self.player_last_xy_mean) / self.player_last_xy_std

        #传球者最后一帧的最后一个特征'o'特征的数据.
        passer_last_xy = passer_xy[-1]

        #这里可能是bug,取出传球者的o的值,然后用传球者最后的(x,y)的均值和方差标准化.
        passer_last_xy = (passer_last_xy - self.passer_last_xy_mean) / self.passer_last_xy_std
        #这里对球的落点标准化
        ball_land_xy = (ball_land_xy - self.ball_land_xy_mean) / self.ball_land_xy_std

        #静态特征和选手相关,总共12个特征. 前4个特征是角色身份的onehot.(role)
        #第5个特征是输出帧有多少帧标准化后的数值.
        #第6个是数据增强shift多少帧的数据,存储的应该是标准化后的数值.
        #7-8是传球者最后一帧标准化后的坐标,9-10是落地的球标准化后的坐标.
        #11-12是每个球员自己最后一帧标准化后的坐标.
        static_feat = np.zeros((MAX_PLAYER_NUM, 12), dtype=np.float32)
        static_feat[:len(player_role_onehot), :4] = player_role_onehot
        static_feat[:, 4] = num_frame_output_feat
        static_feat[:, 5] = (frame_shift_size - 3.0) / 3.0
        static_feat[:, 6:8] = passer_last_xy
        static_feat[:, 8:10] = ball_land_xy
        static_feat[:len(player_last_xy), 10:12] = player_last_xy

        #将数据都转成(FEATURES,num_players,num_frame)的shape.
        #数据分别是10个特征的额外数据,相对最后一帧的位移,速度和加速度.
        dynamic_feat = np.transpose(ext_data, (2, 0, 1))
        target_xy = np.transpose(target_xy, (2, 0, 1))  
        target_sa = np.transpose(target_sa, (2, 0, 1)) 
        #target中后面的player和后面的几帧是填充的,填充的值不用计算损失,1.0就是要计算损失,0.0就是不用.
        target_mask = np.zeros_like(target_xy)
        target_mask[:, :num_player_output, :num_frame_output] = 1.0

        #构造最终的数据集.
        return {"dynamic_feat": torch.tensor(dynamic_feat).float(), #动态特征:(10,num_players,num_frame)
                "static_feat": torch.tensor(static_feat).float(),#静态特征:(MAX_PLAYER_NUM, 12)
                "target_xy": torch.tensor(target_xy).float(), #相对最后一帧的坐标:(2,num_players,num_frame)
                "target_sa": torch.tensor(target_sa).float(),#速度和加速度:(4,num_players,num_frame)
                #(2,num_players,num_frame).1.0就是真实值,0.0就是padding值.
                "target_mask": torch.tensor(target_mask).float(),
                "num_frame_output": torch.tensor(num_frame_output).long(),#一个数值,输出帧的长度
                "num_player_output": torch.tensor(num_player_output).long(),#输入player的数量
                "num_player_input": torch.tensor(num_player_input).long(),#输出player的数量.
               }

#保证dataloader的多进程加载也能够复现.
def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_loader(df, data_dict, CFG, i_fold=0):
    #训练数据
    df1 = df.query("fold!=@i_fold").reset_index(drop=True)
    #验证数据.
    df2 = df.query("fold==@i_fold").reset_index(drop=True)

    #随机数引擎,保证程序可以复现的.
    generator = torch.Generator()
    generator.manual_seed(CFG.seed)

    #构造traindataset和validdataset.
    T1 = TrainDataset(df1, data_dict, CFG,data_repeat_factor=CFG.train_data_repeat_factor,
                      is_train=True)
    T2 = TrainDataset(df2, data_dict, CFG,is_train=False)

    #训练数据集和验证数据集分别的数据加载器,
    #数据集,加载的批次,加载的子进程数量.
    #打乱顺序,防止模型学习样本顺序.drop_last是考虑到批次数据太少影响到归一化层BatchNorm归一化参数的迭代.
    #seed_worker和generator是保证程序的复现.
    #persistent_workers:持久就是是不是要每个epoch创建和销毁进程,持久的话程序会快.
    #pin_memory:加速数据从CPU到GPU的传输.
    I1 = DataLoader(T1, batch_size=CFG.batchsize1, num_workers=CFG.num_workers1, 
                    shuffle=True, drop_last=True,
                    worker_init_fn=seed_worker,generator=generator,
                    persistent_workers=CFG.persistent_workers,
                    pin_memory=CFG.pin_memory)

    I2 = DataLoader(T2, batch_size=CFG.batchsize2, num_workers=CFG.num_workers2, 
                    shuffle=False, drop_last=False,
                    worker_init_fn=seed_worker,
                    generator=generator,
                    persistent_workers=CFG.persistent_workers,
                    pin_memory=CFG.pin_memory)
    return T1, I1, df1, T2, I2, df2

# Cell 12
#https://timm.fast.ai/training_modelEMA
from copy import deepcopy
class ModelEmaV2(nn.Module):
    def __init__(self, model, decay=0.9999, device=None):
        super(ModelEmaV2, self).__init__()
        self.module = deepcopy(model)
        self.module.eval()
        self.decay = decay
        self.device = device  
        if self.device is not None:
            self.module.to(device=device)

    def _update(self, model, update_fn):
        with torch.no_grad():
            for ema_v, model_v in zip(self.module.state_dict().values(), model.state_dict().values()):
                if self.device is not None:
                    model_v = model_v.to(device=self.device)
                ema_v.copy_(update_fn(ema_v, model_v))

    def update(self, model):
        self._update(model, update_fn=lambda e, m: self.decay * e + (1. - self.decay) * m)

    def set(self, model):
        self._update(model, update_fn=lambda e, m: m)

# Cell 13
#这里的亮点就是grad_scaler和ema_model
def train_epoch(
    model,
    loader,
    optimizer,
    epoch,
    scheduler=None,
    ema_model=None,
    device="cuda"
):
    #模型转换成训练模式(会使用dropout),移动到cuda上. 如果有ema_model也用GPU.
    model.train().to(device)
    if ema_model is not None:
        ema_model.to(device)
    #是gpu还是cpu
    device_type ="cuda"  if "cuda" in device else "cpu"
    
    #将FP32的数据转成FP16能够减少浮点数的位数,减少内存,让数据变的简单,提升运算的速度,但是却带来了一个问题,
    #比如将数据clip(-128,128),对于10000变成了128,对于128也变成128,原来的比例关系被改变了,
    #所以才要用这个缩放器找到一个合适的缩放因子。
    grad_scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)

    batch_num = len(loader)
    for batch_idx, data in enumerate((loader)):
        #取出的data就是Dataset里get_item的return的字典,将数据移动到GPU上.
        data = {k: v.to(device) for k, v in data.items()}
        #初始清空梯度.
        optimizer.zero_grad()
        #torch.float16是自动混合精度,autocast在这段作用域,让框架自动安全的把能提速的运算换成float16.
        with torch.autocast(device_type=device_type, dtype=torch.float16):
            output_dict = model(data,return_pred=False)
        loss = output_dict["loss"]
        #损失缩放后再反向传播,FP16能在反向传播过程中减少显存加速计算。
        grad_scaler.scale(loss).backward()
        #缩放的梯度还原.
        grad_scaler.unscale_(optimizer)
        #优化器更新参数.
        grad_scaler.step(optimizer)
        grad_scaler.update()#根据上一步的结果给缩放因子乘2或者0.5 .
        #ema_model是推理用的.ema_model里存储的模型的参数朝着现在训练的模型的参数的方向移动一小点.
        if ema_model is not None:
            ema_model.update(model)

        #训练了几个epoch,每个epoch有几个step+这个epoch训练到哪里了.
        iteration = epoch * batch_num + batch_idx
        #这里就是根据step去调用scheduler更新学习率.
        if scheduler is not None:
            scheduler.step_update(iteration)

def valid_epoch(
    model,
    loader,
    act_func=nn.Identity(),
    device="cuda:0"
):
    #模型调成评估模式并移动到GPU.
    model.eval().to(device)

    preds = []
    for data in (loader):
        #数据移动到GPU
        data = {k: v.to(device) for k, v in data.items()}
        #推理模式输入数据,得到output_dict,其中有loss和pred.
        with torch.inference_mode():
            output_dict = model(data, calc_loss=False, return_pred=True)
        #取出预测结果存入preds,这里output_dict里只有这个批次的预测,而最终preds有所有数据的预测.
        #比如[0]*10000和[0]*64.
        for pred in output_dict["preds"]:
            preds.append(pred)
    #preds转成numpy.preds里的单个样本是第i个game_play的第j个player的前num_frame_output帧(x,y)的值.
    #单个样本就是(2,num_frame),拼接并转置就是(num_frame,2)这样的shape.
    preds = np.concatenate(preds, axis=1).T
    
    return preds

# Cell 15
#就是让字典可以['lr']访问,也可以.lr访问.
class DictDotNotation(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.__dict__ = self


CFG = DictDotNotation(
    batchsize1=64,
    batchsize2=64,
    num_workers1=2,
    num_workers2=2,
    epoch=35,
    train_data_repeat_factor=6,
    ema_decay=0.9995,
    #要先有ema_model才能验证.
    ema_update_after_epoch=5,
    start_valid_epoch=8,
    n_fold=5,
    seed=0,
    device="cuda:0",

    #这里的参数应该是用历史2秒的数据来预测未来4.8秒的数据,太长的数据不参与训练因为预测也预测不准.
    input_sequence_size=20,
    output_sequence_size=48,

    model_param=DictDotNotation(
        dim1=256,
        dim2=32,
        input_dim_multiplier=64,
        tfm_nhead=8,
        tfm_dropout=0.05,
        dim_feedforward=1024,
        num_layers=3,
        min_var=0.001,
        aux_loss_weight=0.8,
        aux_target_dim=4,
        static_feature_dim=12,
    ),

    # optimizer  params
    lr=0.0005,
    weight_decay=1e-4,

    # data augumentation params
    angle_std_rate=0.0,
    angle_uni_rate=0.5,
    angle_std=1.0,
    x_bias_std=1.0,
    y_bias_std=1.5,
    flipud_rate=0.5,
    max_shift_size=20,
    frame_shift_rate=0.675,

    persistent_workers=False,
    pin_memory=True,
    ext_feat_names=["x", "y",
                    "ori_sin", "ori_cos",
                    "ball_land_x_dx", "ball_land_y_dy",  
                    "receiver_dx", "receiver_dy",        
                    "dir_sin_s", "dir_cos_s",            
                    ]
)

# Cell 17
best_model_dir =  "/kaggle/working/models"
result_dir =  "/kaggle/working/results"

os.makedirs(best_model_dir, exist_ok=True)
os.makedirs(result_dir, exist_ok=True)

# Cell 18
TRAIN_PATH = pathlib.Path("/kaggle/input/nfl-big-data-bowl-2026-prediction/train")
#读取数据input和output.
input_df, output_df = read_csvs(TRAIN_PATH)
#就是'game_play_id',然后fold_{seed},其中有每个game_play_id属于哪一折.
fold_df = make_fold_df(input_df, CFG.n_fold)
#整理好每个game_play_id的数据.
data_dict = make_data_dict(input_df, output_df)


# Cell 20
#架构很普通,norm+激活+卷积+norm+激活+卷积
#亮点就是无偏置的卷积以及深度可分离卷积,目标是减少参数量抑制过拟合.
class Block(nn.Module):
    def __init__(self, dim, kernel_size=3, groups=1, padding=0, actf=nn.SiLU()):
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm1d(dim),
            actf,
            #深度可分离卷积:(32,3,k,k)变成(3,1,k,k)*(32,3,1,1)
            #无偏置卷积,因为batchnorm里已经有偏置,所以不需要再搞一个偏置.
            nn.Conv1d(dim, dim, kernel_size=kernel_size, groups=groups,
                      padding=padding, bias=False),
            nn.BatchNorm1d(dim),
            actf,
            nn.Conv1d(dim, dim, kernel_size=kernel_size, groups=groups, 
                      padding=padding, bias=False),
        )
    def forward(self, x):
        return self.block(x)

#就是在block的基础上实现了残差的结构.
class ResBlock(nn.Module):
    def __init__(self, dim, kernel_size=3, groups=1, actf=nn.SiLU()):
        padding = (kernel_size - 1) // 2
        super().__init__()
        self.block = Block(
            dim=dim,
            kernel_size=kernel_size,
            padding=padding,
            groups=groups,
            actf=actf
        )

    def forward(self, x):
        return x + self.block(x)

#粗略来看,就是一个卷积+3个残差块.
class SequenceStem(nn.Module):
    def __init__(self, input_dim, nbai, kernel_size=3):
        super().__init__()
        dim = input_dim * nbai

        self.stem = nn.Conv1d(
            input_dim, dim,
            kernel_size=kernel_size,
            groups=input_dim,bias=False
        )
        self.blocks = nn.ModuleList([
            Block(dim, kernel_size, padding=0, groups=input_dim),
            Block(dim, kernel_size, padding=0, groups=input_dim),
            Block(dim, kernel_size, padding=0, groups=input_dim // 2),
        ])
        self.crop = (kernel_size - 1) * 2  

    def forward(self, x):
        x = self.stem(x)
        for block in self.blocks:
            x = x[:, :, self.crop:] + block(x)
        return x

#layernorm+自注意力+残差  +  layernorm+升级的ffn+残差架构.
class MyTransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead,
                 dim_feedforward=2048,
                 dropout=0.1,
                 batch_first=True):
        super().__init__()

        #说白了,同样一个数据,比如数据是torch.randn(batch_size, seq_len, d_model),那就是True,
        #torch.randn( seq_len, batch_size,d_model)就为False,这个参数更多是行业的规范.
        self.batch_first = batch_first
        self.self_attn = nn.MultiheadAttention(
            d_model,nhead,dropout=dropout, batch_first=batch_first,
        )

        self.linear1_w1 = nn.Linear(d_model, dim_feedforward)
        self.linear1_w2 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    #原始的ffn是linear+relu+linear,这个是改进的架构.
    #a是对x进行变换,b是先对x变换得到权重,然后silu:x*sigmoid(x)就是对x也就是权重进行缩放,b其实是缩放因子.
    #x=a*b就是变换的x乘缩放变换的权重,a*b就是对linear+relu的升级.
    #最后再接一个dropout+linear,其实类似于最后一层linear.
    def _ffn_swiglu(self, x):
        a = self.linear1_w1(x)
        b = F.silu(self.linear1_w2(x))
        x = a * b
        return self.linear2(self.dropout(x))

    #src_mask,注意力掩码,防止看到未来信息,src_key_padding_mask:填充掩码,哪些数值是真实,哪些数值是填充的.
    def forward(self, src, src_mask=None, src_key_padding_mask=None):
        #layernorm+自注意力+残差
        src2 = self.norm1(src)
        attn_out, _ = self.self_attn(
            src2, src2, src2,
            attn_mask=src_mask,
            key_padding_mask=src_key_padding_mask,
            need_weights=False,
        )
        src = src + self.dropout(attn_out)

        #layernorm+升级的ffn+残差架构.
        src2 = self.norm2(src)
        src2 = self._ffn_swiglu(src2)
        src = src + self.dropout(src2)
        return src

#就是x传入num_layers的layer然后输出.
class MyTransformerEncoder(nn.Module):
    #将layer复制num_layers份.
    def __init__(self, layer, num_layers):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(num_layers)])

    def forward(self, x, src_mask=None, src_key_padding_mask=None):
        for layer in self.layers:
            x = layer(x, src_mask=src_mask, src_key_padding_mask=src_key_padding_mask)
        return x

#已经非常接近模型的输出层了.将输入的数据z经过2个残差块,然后得到target和辅助target的均值和方差,然后调整成4维.
class Head(nn.Module):
    def __init__(self, dim2, aux_target_dim, kernel_size=3):
        super().__init__()
        self.dim2 = dim2
        #aux:auxiliary辅助变量.
        self.aux_target_dim = aux_target_dim

        #2个残差块
        self.model = nn.Sequential(
            ResBlock(self.dim2, kernel_size=kernel_size),
            ResBlock(self.dim2, kernel_size=kernel_size),
        )

        #这4层分别得到x,y的均值和方差以及辅助变量的均值和方差.
        self.head_mu = nn.Sequential(
            nn.Conv1d(self.dim2, 2, kernel_size=1)
        )
        self.head_var = nn.Sequential(
            nn.Conv1d(self.dim2, 2, kernel_size=1)
        )
        self.head_aux_mu = nn.Sequential(
            nn.Conv1d(self.dim2, self.aux_target_dim, kernel_size=1)
        )
        self.head_aux_var = nn.Sequential(
            nn.Conv1d(self.dim2, self.aux_target_dim, kernel_size=1)
        )

    #维度重排函数,将3维变成4维,然后交换1,2维度的位置.
    def __reshape_permute(self, x, bsize, num_player):
        _, C, L = x.shape
        x = torch.permute(torch.reshape(x, (bsize, num_player, C, L)), (0, 2, 1, 3)) 
        return x

    #将输入的数据z经过2个残差块,然后得到target和辅助target的均值和方差,然后调整成4维.
    def forward(self, z, bsize, num_player):

        z = self.model(z)  
        pred_m = self.head_mu(z)  
        pred_v = self.head_var(z)  
        auxi_m = self.head_aux_mu(z)
        auxi_v = self.head_aux_var(z)

        pred_m = self.__reshape_permute(pred_m, bsize, num_player)
        pred_v = self.__reshape_permute(pred_v, bsize, num_player)
        auxi_m = self.__reshape_permute(auxi_m, bsize, num_player)
        auxi_v = self.__reshape_permute(auxi_v, bsize, num_player)

        return pred_m, pred_v, auxi_m, auxi_v


class Model(nn.Module):
    def __init__(self, input_dim, output_sequence_size, loss_fn, model_param):
        super().__init__()
        self.dim1 = model_param.dim1
        self.dim2 = model_param.dim2
        self.input_dim_multiplier = model_param.input_dim_multiplier
        self.tfm_nhead = model_param.tfm_nhead
        self.dim_feedforward = model_param.dim_feedforward
        self.tfm_dropout = model_param.tfm_dropout
        self.num_layers = model_param.num_layers
        self.aux_loss_weight = model_param.aux_loss_weight
        self.aux_target_dim = model_param.aux_target_dim
        self.static_feature_dim = model_param.static_feature_dim

        dim0 = (input_dim+1) * self.input_dim_multiplier

        self.sequence_stem = SequenceStem(input_dim, self.input_dim_multiplier)
        
        self.feature_stem = nn.Sequential(nn.Conv1d(self.static_feature_dim, 
                                                    self.input_dim_multiplier, 
                                                    kernel_size=1, bias=False),
                                          nn.BatchNorm1d(self.input_dim_multiplier),
                                          nn.SiLU()
                                          )

        self.merge_layer = nn.Sequential(
            nn.Conv1d(dim0, self.dim1, kernel_size=1, bias=False),
            nn.BatchNorm1d(self.dim1),
            ResBlock(self.dim1, kernel_size=1),
            ResBlock(self.dim1, kernel_size=1),
            nn.BatchNorm1d(self.dim1),
        )

        encoder_layer = MyTransformerEncoderLayer(d_model=self.dim1, nhead=self.tfm_nhead,
                                                  dim_feedforward=self.dim_feedforward,
                                                  dropout=self.tfm_dropout, batch_first=True)
        self.encoder = MyTransformerEncoder(encoder_layer, num_layers=self.num_layers)

        self.pred_sequence_layer = nn.Sequential(
            nn.Conv1d(self.dim1, output_sequence_size * self.dim2, kernel_size=1)
        )

        self.head = Head(self.dim2, self.aux_target_dim)
        self.output_sequence_size = output_sequence_size
        self.loss_fn = loss_fn
        self.min_var = model_param.min_var

    #(x,y),s,a用高斯负对数似然损失计算求loss.
    def __calc_loss__(self, pred_m, pred_v, auxi_m, auxi_v, 
                      target_xy, target_sa, target_mask):

        #(x,y)的预测均值和方差用高斯负对数似然来优化.
        pred_loss = self.loss_fn(pred_m, target_xy, pred_v)
        pred_loss = (pred_loss * target_mask).sum() / target_mask.sum()

        #速度和加速度也用高斯负对数似然来优化.
        aux_loss = self.loss_fn(auxi_m, target_sa, auxi_v)
        #这里有N个特征,乘2/N应该是和要预测的(x,y)这2个特征对齐,也就是速度和加速度各一半损失.
        aux_loss = aux_loss * (2.0 / aux_loss.shape[1])                                            
        aux_loss = (aux_loss * target_mask[:, :1]).sum() / target_mask.sum()
        
        #最终的损失是(x,y)预测的损失和速度,加速度的预测的损失加权求和.
        loss = (1.0 - self.aux_loss_weight) * pred_loss + self.aux_loss_weight * aux_loss

        return loss

    def forward(self, data, calc_loss=True, return_pred=True):
        #动态特征:(batch_size,10个动态特征,num_players,num_frame)
        #静态特征:(batch_size,num_players,12个静态特征)
        x_dynamic,static_feature = data["dynamic_feat"],data["static_feat"]  
        bsize, c, num_player, l = x_dynamic.shape
        #动态特征变成(batch_size*num_players,10个动态特征,num_frame)
        x_dynamic = torch.permute(x_dynamic, (0, 2, 1, 3))  
        x_dynamic = torch.reshape(x_dynamic, (bsize * num_player, c, l))  
        #静态特征:(batch_size,num_players,12个静态特征)->(batch_size*num_players,12个静态特征,1)
        #静态和动态都变3维了.
        static_feature = torch.reshape(static_feature, (bsize * num_player, -1, 1))
        
        #一个卷积三个残差块进行动态特征的提取.
        x_dynamic = self.sequence_stem(x_dynamic)
        #静态特征简单一点,卷积+标准化+silu激活.
        x_static = self.feature_stem(static_feature)

        #(batch_size*num_players,N个动态特征,-1),因为通过特征提取,特征已经提取到最后一帧.
        x_dynamic = x_dynamic[:, :, -1:]  
        #(batch_size*num_players,N个动态特征+M个静态特征,1)
        x = torch.concat((x_dynamic, x_static), dim=1)

        #卷积+标准化+残差块+残差块+标准化,对静态和动态特征进行交互
        #然后(batch_size*num_players,total,1)变成(batch_size,num_players,total)
        x = self.merge_layer(x).reshape(bsize, num_player, self.dim1)  
        #(batch_size,num_players),其中num_players这个维度是[0,1,2……,n],大于就是填充player,反之是真实player.
        key_padding_mask = torch.arange(num_player, device=x.device
                        ).expand(bsize, num_player)>= data["num_player_input"].unsqueeze(1).to(device=x.device)  
        #为了让数据在内存中连续,不然有些操作会报错.
        x = x.contiguous()
        #进入transformer的encoder进行特征的交互.
        x = self.encoder(x, src_key_padding_mask=key_padding_mask)
        #(batch_size,num_players,dim1) 变成(batch_size*num_players,dim1,1)
        x = x.reshape(bsize * num_player, self.dim1, 1)  
        #一个卷积层,把通用的、高维的共享特征，压缩成专门用于轨迹预测的低维专用特征,顺便扩展出时间这个维度.
        x = self.pred_sequence_layer(x)  
        #(batch_size*num_players,dim2*out,1)变成(batch_size*num_players,dim2,out)
        z = x.reshape(-1, self.dim2, self.output_sequence_size) 
        #输出每个batch每个player(x,y)和辅助特征的均值和方差.pred_m.shape:(batch,2(x和y),player,output_frame)
        pred_m, pred_v, auxi_m, auxi_var = self.head(z, bsize, num_player)

        output_dict = {}
        #如果要计算损失,就把target取出,对预测结果进行类似clip的操作,然后计算损失,存储到output字典.
        if calc_loss:
            target_xy,target_sa,target_mask = data["target_xy"],data["target_sa"],data["target_mask"]  

            #softplus:log(1+e^x)+min_var>log1+min_var=min_var
            pred_v = torch.nn.Softplus()(pred_v) + self.min_var
            auxi_var = torch.nn.Softplus()(auxi_var) + self.min_var
            loss = self.__calc_loss__(pred_m, pred_v, auxi_m, 
                                      auxi_var, target_xy, target_sa, target_mask)
            output_dict["loss"] = loss

        #存储好预测结果.
        preds = []
        if return_pred:
            bsize = len(pred_m)
            for i in range(bsize):#每个i就是一场(game_play),所以output的长度和player的数量都不一样.
                num_frame_output,num_player_output = data["num_frame_output"][i],data["num_player_output"][i]
                for j in range(num_player_output):
                    #第i个game_play的第j个player的前num_frame_output帧(x,y)的值.
                    pred = pred_m[i, :, j, :num_frame_output].detach().cpu().numpy()
                    preds.append(pred) 
        output_dict["preds"] = preds
        return output_dict

# Cell 21
#存储验证集的预测结果和分数.
valid_dfs = pd.DataFrame()
for seed in [0]:
    #当前的kfold种子选的是seed=0.
    fold_df["fold"] = fold_df[f"fold{seed}"]
    for i_fold in range(CFG.n_fold):#k折交叉验证的第i折
        #固定种子和启用确定性算法都是为了保证程序可复现.
        fix_seed(CFG.seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        """
        fold_df就是告诉你每个game_play_id在哪一折(j_fold)
        data_dict就是数据:  "i_data": i_data,#输入(有多少人,多少帧,每帧的特征)
            "o_data": o_data,#输出(有多少人,多少帧,每帧的特征)
            "o_df": o_df,#output数据的df.
            "i_info_df": i_info_df,#输入球员对应的身份信息.
            "receiver_xy": receiver_xy,#这一game_play的target球手的轨迹
            "passer_xy": passer_xy,#这一game_play的passer球手的轨迹
            "ball_land_xy": ball_land_xy,##这一game_play的落球点
        CFG就是可以['lr']访问也可以.lr访问的字典.
        i_fold:int.  
        返回:数据集/迭代器/训练df.
        """
        T1, I1, df1, T2, I2, df2 = get_loader(fold_df, data_dict, CFG, i_fold)
        model = Model(
            input_dim=len(CFG.ext_feat_names),
            output_sequence_size=CFG.output_sequence_size,
            #损失 = 0.5 * [ log(预测方差) + (真实坐标 - 预测均值)² / 预测方差 ]
            loss_fn=torch.nn.GaussianNLLLoss(eps=0.0, reduction='none'),
            model_param=CFG.model_param,
        )
        #优化模型速度的一行代码.
        model = torch.compile(model)
        
        optimizer = torch.optim.RAdam(model.parameters(), lr=CFG.lr, weight_decay=CFG.weight_decay, 
                                      decoupled_weight_decay=True)

        best_score = 1e6
        model_ema = None
        for epoch in tqdm(range(CFG.epoch)):
            #创建ema模型.
            if epoch == CFG.ema_update_after_epoch:
                model_ema = ModelEmaV2(model, CFG.ema_decay, device=CFG.device)
            #训练1个epoch的模型.
            train_epoch(model, I1, optimizer, epoch, ema_model=model_ema, scheduler=None,
                                  device=CFG.device)
            #如果模型还没有稳定下来,不用验证.
            if epoch < CFG.start_valid_epoch:
                continue
            #验证阶段,得到验证集的预测结果.
            preds = valid_epoch(model_ema.module, I2, device=CFG.device)
            #得到预测结果后反标准化再加上最后一帧的坐标,得到真正的预测值.
            valid_df = T2.valid_df.copy()
            preds_xy = T2.target_rescaling(preds) 
            preds_xy = preds_xy + valid_df[["x_last", "y_last"]].values 

            #存储什么种子,第i折,第epoch个epoch的预测结果.
            valid_df["seed"] = seed
            valid_df["i_fold"] = i_fold
            valid_df["epoch"] = epoch
            valid_df[["pred_x", "pred_y"]] = preds_xy
            #计算验证集分数,拼接到总的dfs里.
            score = calc_score(valid_df)
            valid_dfs = pd.concat((valid_dfs, valid_df))
            
            #如果分数是最好的,模型转成评估模式,保存模型.
            if score < best_score:
                best_score = score
                best_model_path = f"{best_model_dir}/{seed}_{i_fold}_best.pt"
                model.eval()
                torch.save(model_ema.module._orig_mod.state_dict(), best_model_path)

# Cell 23
best_dfs = []
for i_fold in range(CFG.n_fold):
    best_score = 1e6
    for epoch in range(CFG.start_valid_epoch, CFG.epoch):
        valid_df = valid_dfs.query("seed==0 and epoch==@epoch and i_fold==@i_fold").reset_index(drop=True)
        score = calc_score(valid_df)
        if score < best_score:
            best_score = score
            best_df = valid_df.copy()
    best_dfs.append(best_df)
best_dfs = pd.concat(best_dfs)
best_score = calc_score(best_dfs)
print(f"{best_score=}")
