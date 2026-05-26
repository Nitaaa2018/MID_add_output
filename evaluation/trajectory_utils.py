import numpy as np
import pdb
import pandas as pd
import pickle
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import binary_dilation
from scipy.stats import gaussian_kde

def inverse_normalize(data, shift, scale):
    """
    反归一化处理
    """
    return data * scale + shift

def prediction_output_to_trajectories(prediction_output_dict,
                                      dt,
                                      max_h,
                                      ph,
                                      env,  # 添加 env 参数用于反归一化
                                      data_class,  # 添加数据类别参数，用于确定归一化信息文件路径
                                      map=None,
                                      prune_ph_to_future=False):
    # -----反归一化------
    import os

    # 获取当前脚本所在目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # 获取上一级目录（MID-main）
    parent_dir = os.path.dirname(current_dir)

    # 根据数据类别确定归一化信息文件路径——shenzhen
    if data_class == 'test':
        norm_info_path = os.path.join(parent_dir, "processed_data_noise", "shenzhen_test_norm_info.pkl")
    elif data_class == 'val':
        norm_info_path = os.path.join(parent_dir, "processed_data_noise", "shenzhen_val_norm_info.pkl")
    elif data_class == 'train':
        norm_info_path = os.path.join(parent_dir, "processed_data_noise", "shenzhen_train_norm_info.pkl")
    else:
        raise ValueError(f"Unknown data class: {data_class}")

    with open(norm_info_path, 'rb') as f:
        norm_info = pickle.load(f)
    shift_x = norm_info['shift_x']
    shift_y = norm_info['shift_y']
    scale_x = norm_info['scale_x']
    scale_y = norm_info['scale_y']
    shift = np.array([shift_x, shift_y])
    scale = np.array([scale_x, scale_y])
    # ---------------------------------

    prediction_timesteps = prediction_output_dict.keys()

    output_dict = dict()
    histories_dict = dict()
    futures_dict = dict()

    result = [] # 输出csv结果

    for t in prediction_timesteps:
        histories_dict[t] = dict()
        output_dict[t] = dict()
        futures_dict[t] = dict()
        prediction_nodes = prediction_output_dict[t].keys()
        for node in prediction_nodes:
            node_id = node.id  # node 有 id 属性
            predictions_output = prediction_output_dict[t][node]
            position_state = {'position': ['x', 'y']}

            history = node.get(np.array([t - max_h, t]), position_state)  # History includes current pos
            history = history[~np.isnan(history.sum(axis=1))]
            #pdb.set_trace()
            future = node.get(np.array([t + 1, t + ph]), position_state)
            # replace nan to 0
            #future[np.isnan(future)] = 0
            future = future[~np.isnan(future.sum(axis=1))]

            if prune_ph_to_future:
                predictions_output = predictions_output[:, :, :future.shape[0]]
                if predictions_output.shape[2] == 0:
                    continue

            trajectory = predictions_output

            # --------反归一化处理-------------
            history_output = inverse_normalize(history, shift, scale)
            future_output = inverse_normalize(future, shift, scale)
            trajectory_output = inverse_normalize(trajectory, shift, scale)
            # 输出历史轨迹
            for i, hist in enumerate(history_output):
                result.append([t - max_h + i, node_id, hist[0], hist[1], np.nan, np.nan])

            # 计算所有预测的x和y的平均值（使用反归一化后的数据）
            if trajectory.shape[0] > 0:
                mean_pred_x = np.mean(trajectory_output[:, 0, :, 0], axis=0)
                mean_pred_y = np.mean(trajectory_output[:, 0, :, 1], axis=0)
                # 输出真实轨迹和预测轨迹
                for i, (fut, pre_x, pre_y) in enumerate(zip(future_output, mean_pred_x, mean_pred_y)):
                    result.append([t + 1 + i, node_id, float(fut[0]), float(fut[1]), float(pre_x), float(pre_y)])
            #------------------------------

            if map is None:
                histories_dict[t][node] = history
                output_dict[t][node] = trajectory
                futures_dict[t][node] = future
            else:
                histories_dict[t][node] = map.to_map_points(history)
                output_dict[t][node] = map.to_map_points(trajectory)
                futures_dict[t][node] = map.to_map_points(future)

    # 保存到 CSV 文件
    columns = ['t', 'id', 'x', 'y', 'pre_x', 'pre_y']
    df = pd.DataFrame(result, columns=columns)

    # 以追加模式保存文件
    df.to_csv('result.csv', index=False, mode='a', header=not pd.io.common.file_exists('result.csv'))

    return output_dict, histories_dict, futures_dict