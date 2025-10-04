import os
import numpy as np

def compare():
    predData = f"" # path of positions predicted using marker-less inputs
    gtData = f"" # path of ground truth positions
    gtDataPred = f"" # path of positions predicted using marker-based inputs

    # check correspondency of files
    for file in os.listdir(predData):
        if file not in os.listdir(gtData):
            print("file not in gt:", file)
    for file in os.listdir(gtData):
        if file not in os.listdir(predData):
            print("file not in pred:", file)

    # load files
    my_data = []
    for file in os.listdir(predData):
        my_data.append(np.load(f'{predData}/{file}'))
    my_data = np.concatenate(my_data, axis=0)

    gt_data = []
    for file in os.listdir(gtData):
        gt_data.append(np.load(f'{gtData}/{file}'))
    gt_data = np.concatenate(gt_data, axis=0)

    gt_data_pred = []
    for file in os.listdir(gtDataPred):
        gt_data_pred.append(np.load(f'{gtDataPred}/{file}'))
    gt_data_pred = np.concatenate(gt_data_pred, axis=0)

    print(my_data.shape, gt_data.shape, gt_data_pred.shape)

    # marker-based eval
    errors = np.linalg.norm(gt_data - gt_data_pred, axis=-1)
    errors_per_frame_per_prediction = errors.mean(axis=2)
    mpjpe_per_frame = errors_per_frame_per_prediction.mean(axis=0)

    avg_mpjpe = {2:0, 4:0, 8:0, 10:0, 14:0, 18:0, 22:0, 25:0}

    for k in avg_mpjpe.keys():
        avg_mpjpe[k] = float(sum(mpjpe_per_frame[:k]) / k)

    # marker-less eval and print
    errors = np.linalg.norm(gt_data - my_data, axis=-1)
    errors_per_frame_per_prediction = errors.mean(axis=2)
    mpjpe_per_frame = errors_per_frame_per_prediction.mean(axis=0)

    print("frames ms gt_eval my_eval")
    for k in avg_mpjpe.keys():
        print(k, k*40, 1000*avg_mpjpe[k], 1000*float(sum(mpjpe_per_frame[:k]) / k))
