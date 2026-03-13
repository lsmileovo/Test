import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import auc, precision_recall_curve
from PIL import Image
from PIL import __version__
import os
import pandas as pd
from pycocotools.mask import iou, decode
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import json
import logging

def load_files(directory, count):
    files = [f for f in os.listdir(directory) if os.path.isdir(os.path.join(directory, f))]
    sorted_files = sorted(files)
    
    return sorted_files[:count]

def cal_iou(dir, profile_num, pred_appendix):
    score_sum = 0
    matched_sum = 0
    
    selected_files = load_files(dir, profile_num)
    for i in range(profile_num):
        
        gt_file = f"{dir}{selected_files[i]}/out_coco_gt/{selected_files[i]}_gt.json"
        pr_file = f"{dir}{selected_files[i]}/{selected_files[i]}{pred_appendix}.json"
        
        with open(gt_file, 'r') as file:
            gt_data = json.load(file)
        
        with open(pr_file, 'r') as file:
            pr_data = json.load(file)
        
        score = 0
        matched = 0
        for i, gt_ann in enumerate(gt_data):
            gt_rle = {
                'counts': gt_ann['segmentation']['counts'],
                'size': gt_ann['segmentation']['size']
            }
            
            best_iou = 0
            best_predict_file = None
            
            for pr_ann in pr_data:
                
                pr_rle = {
                    'counts': pr_ann['counts'],
                    'size': pr_ann['size']
                }
                
                iou_score = iou([pr_rle], [gt_rle], [0])[0][0]
                # print(iou_score)
                if iou_score > best_iou:
                    best_iou = iou_score
                    best_predict_file = pr_ann
            if best_predict_file:
                matched += 1
                score += best_iou
                
        avg_score = score / matched if matched != 0 else 0
        score_sum += avg_score
        matched_sum += 1
    
    final_score = score_sum / matched_sum if matched_sum != 0 else 0
    print(f"Prediction: {pred_appendix}, Score: {final_score}")
    return pred_appendix, final_score

if __name__=="__main__":
    profile_num = 100
    dir = "./output/coco_output_val2014/"
    pred_appendix_list = [
                        # "_coco_h_box_filtering",
                        # "_coco_l_box_filtering",
                        # "_coco_t_box_filtering",
                        
                        "_coco_h_point_filtering",
                        "_coco_l_point_filtering",
                        "_coco_t_point_filtering",
                        
                        ]    
    # pred_appendix_list = [
    #                     # "_LVIS_h_box_filtering",
    #                     # "_LVIS_l_box_filtering",
    #                     # "_LVIS_t_box_filtering",
                        
                        
    #                     "_LVIS_h_point_filtering",
    #                     "_LVIS_l_point_filtering",
    #                     "_LVIS_t_point_filtering",
                        
    #                     ]    
    
    for pred_appendix in pred_appendix_list:
        cal_iou(dir, profile_num, pred_appendix)
    
    
    