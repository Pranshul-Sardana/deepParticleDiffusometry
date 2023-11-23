"""
A deep MNIST classifier using convolutional layers.

This file is a modification of the official pytorch mnist example:
https://github.com/pytorch/examples/blob/master/mnist/main.py
"""

import os
import re
import sys
import math
import json
import shutil
import argparse
import logging
import torch
import itertools
import numpy as np
from ilio import read
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
import torchvision.transforms as tvt

from dataloaders.entire_image_temporal_stride_dataloader_inference import *
#from config import get_params
#from architectures.HW5_ResNet import * #_bkp_bn
#from architectures.mnistNet import *
from architectures.ResNet_cifar import *

pd.options.display.width = 0

logging.basicConfig(level=logging.INFO) #DEBUG
logger = logging.getLogger('nni_2D_CNN_inference')
#logger.setLevel(logging.DEBUG)

#torch.utils.data._utils.MP_STATUS_CHECK_INTERVAL = 300

def seeding(seed:int = 0):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmarks = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    #np.random.seed(seed)
    #random.seed(seed)
    return None
    

def test_regression(args, model, df_input, device, test_data_loader, index, models_path): #
    model.eval()
    
    #Variables for predicted_vs_actual scatter plot
    loc_array = []
    prediction_array = []

    with torch.no_grad():
        for batch_idx, data in enumerate(test_data_loader):
            #print("I'm here" )
            #sys.exit()
            #inputs_array, class_labels, reg_labels = data
            inputs_array, dataIndex = data
            loc_array.append(dataIndex.tolist()) #list(dataIndex)
            #print(len(loc_array[0]), loc_array)
            #sys.exit()
            
            predicted_array = []
            for inputs in inputs_array:
                inputs = inputs.to(device)
                output = model(inputs)
                output = output.view(output.shape[0],)
                predicted_array.append(output) #Prediction per patch
                
            #print(len(predicted_array), predicted_array[0].shape, predicted_array[0])
            #temp = torch.mean(torch.stack(predicted_array), dim=0)
            #print(temp)
            #print(temp.tolist(), temp.tolist()[0])
            #sys.exit()
            
            if args['p_type'] == "mean":
                #prediction = 
                prediction_array.append([round(item, 4) for item in 
                                        torch.mean(torch.stack(predicted_array), dim=0).tolist()])
                                        #torch.round()* 10^4/10^4#.long()
                #print('aa', [round(item, 4) for item in 
                #torch.mean(torch.stack(predicted_array), dim=0).tolist()])
                #print(prediction_array)
                #sys.exit()
            else:
                print("Only mean regression implemented")
                print("sys.exit")
                sys.exit()
            #print(len(predicted), predicted) #[0] , predicted
            #sys.exit()
            
            #logger.info("Is this false: {}".format(model.training))
            #if batch_idx in args['test_log_interval']:
            #    logger.info("{}/{} Inference batches done: Single crop prediction = {}".format(
            #            batch_idx, len(test_data_loader), round(output[0].item(), 4)))
                    
    #Flattening the lists
    loc_array = [item for sublist in loc_array for item in sublist]
    prediction_array = [item for sublist in prediction_array for item in sublist]
    predictionDict=dict(zip(loc_array,prediction_array))
    #print(predictionDict)
    
    #df_input['DPD diffusion'] = 
    #print(df_input)
    
    #sys.exit()
    
    return [predictionDict[df_index] for df_index in df_input.index] #df_input

def r_squared(actual=[], predicted=[]):
        #print("r_squared", actual[:5], predicted[:5])
        correlation_matrix = np.corrcoef(actual, predicted)
        correlation_xy = correlation_matrix[0,1]
        r_squared = correlation_xy**2
        return round(r_squared, 3)

def meanSquareError(actual=[], predicted=[]):
    return round(np.square(np.subtract(actual, predicted)).mean(), 4)

def main(args):
    seeding(seed=args['seed'])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    df_input = pd.read_excel(args['pandasRoot'], sheet_name='Batch File')
    #print(df_input[:4])
    #sys.exit()
    
    experiment_path = os.path.join(args['nniSaveRoot'], args['experiment'])
    models_path = os.path.join(experiment_path, 'models')
    trials_path = os.path.join(experiment_path, 'trials')
    logger.debug("{}, {}".format(models_path, trials_path))
    #sys.exit()
    
    with open(os.path.join(models_path, 'trial_used.txt'), 'r') as f:
        trials_used = [str(item) for item in re.findall(r"[A-Za-z0-9\-\']+", f.read())]
    logger.debug('{}, {}'.format(trials_used, trials_used[0]))
    #sys.exit()
    
    saved_models = [item for item in os.listdir(models_path) if item.endswith('.pth')]
    saved_models = sorted(saved_models)
    #saved_models = saved_models[:2]
    logger.debug(saved_models)
    #sys.exit()
    
    transform = tvt.Compose([tvt.ToTensor(), tvt.Normalize((0.5), (0.5))])

    df = pd.DataFrame()
    df.index.name = 'model'
    df_prediction = df_input.copy()
    
    #df_DPDComparison = pd.DataFrame(columns=['DPD Model', 'trackPy R-squared', 'correlationEMSD R-squared'])
    df_DPDComparison = pd.DataFrame({'DPD Model' : [np.nan]*len(saved_models), 
                                'trackPy R-squared' : [np.nan]*len(saved_models), 
                                'correlationEMSD R-squared' : [np.nan]*len(saved_models),
                                'trackPy MSE' : [np.nan]*len(saved_models), 
                                'correlationEMSD MSE' : [np.nan]*len(saved_models)
                                })
    for i, item in enumerate(saved_models):
        #Read hyperparameter file
        with open(os.path.join(trials_path, trials_used[i],'parameter.cfg')) as json_file:
            hyperparameter = json.load(json_file)['parameters'] #Filenames: list(input_json.keys())[i]
        #print(hyperparameter)
        
        #Loading additional parameters
        with open(os.path.join(trials_path, trials_used[i],'additional_parameters.json')) as json_file:
            additional_parameters = json.load(json_file) #Filenames: list(input_json.keys())[i]
        #Adding important to hyperparameters
        hyperparameter['segments'] = additional_parameters['segments']
        hyperparameter['win_size'] = additional_parameters['win_size']
        hyperparameter['first_conv'] = additional_parameters['first_conv']
        #print(hyperparameter)
        #print(additional_parameters)
        #sys.exit()
        
        #Adding model specific hyperparameters
        for item2 in hyperparameter:
            logger.debug("{}, {}".format(item2, hyperparameter[item2]))
            args[item2] = hyperparameter[item2]
        #args['win_size'], type=int, default=256, metavar='WS', #256
        #                    help='size of crop to take from the image')
        #parser.add_argument('--segments', type=int, default=2, metavar='SEG',
        #                    help='number o
        logger.debug(args)
        
        #args['batch_size'] = 1
        
        test_dataset = Loader_V1(transform = transform, args = args, loop = "inference", df = df_input)
        logger.debug(len(test_dataset))
        #sys.exit()
        
        test_data_loader = torch.utils.data.DataLoader(dataset = test_dataset, batch_size = args['batch_size'],
                                                      shuffle = False, num_workers = args['num_workers']) #0) #
        
        #args['test_log_interval'] = [max(item) for item in np.array_split(
        #                range(len(test_data_loader)), args['log_frequency'])]
        
        #model = Net.Resnet(args = args, skip_connections = True, numLayers2Skip = 2).to(device) #Net
        model = ResNet(args, ResidualBlock, [args['ResNet_layers'], args['ResNet_layers'], 
                        args['ResNet_layers']]).to(device)
        model.load_state_dict(torch.load(os.path.join(models_path, item)))

        #Saving_onnx_model
        #if i == 1:
        #    break
        #    #torch.save(model, os.path.join(models_path, "model_"+str(i+1)+".pt"))
        #    torch.onnx.export(model, dummy_input, os.path.join(models_path, "model_"+str(i+1)+".pt"))
        #    sys.exit()
        
        temp = test_regression(args, model, df_input, device, test_data_loader, i, models_path)
        df_prediction['DPD model {}'.format(i)] = temp
        df_DPDComparison.loc[i, 'DPD Model'] = i
        df_DPDComparison.loc[i, 'trackPy R-squared'] = r_squared(df_prediction['TrackPyDiffusionCoefficient'], temp)
        df_DPDComparison.loc[i, 'correlationEMSD R-squared'] = r_squared(df_prediction['correlationEMSDDiffusionCoefficient'], temp)
        df_DPDComparison.loc[i, 'trackPy MSE'] = meanSquareError(df_prediction['TrackPyDiffusionCoefficient'], temp)
        df_DPDComparison.loc[i, 'correlationEMSD MSE'] = meanSquareError(df_prediction['correlationEMSDDiffusionCoefficient'], temp)
        
        logger.info('Models done: {}/{}'.format(i+1, len(saved_models))) #\n
        #sys.exit()


    dfTrackPy = pd.read_excel(args["pandasRoot"], sheet_name = "TrackPy Settings")
    dfCorrelationEMSD = pd.read_excel(args["pandasRoot"], sheet_name = "CorrelationEMSD Settings")
    dfOslenAdrian = pd.read_excel(args["pandasRoot"], sheet_name = "OslenAdrian Settings")
    dfSettings = pd.read_excel(args["pandasRoot"], sheet_name = "Global Settings")
    dfResamplingOriginal = pd.read_excel(args["pandasRoot"], sheet_name = "Resampling")
    
    #print(df_input)
    #sys.exit()
    
    with pd.ExcelWriter(args["pandasRoot"]) as writer:
        dfTrackPy.to_excel(writer, sheet_name='TrackPy Settings', index=False)
        dfCorrelationEMSD.to_excel(writer, sheet_name='CorrelationEMSD Settings', index=False)
        dfOslenAdrian.to_excel(writer, sheet_name='OslenAdrian Settings', index=False)
        dfSettings.to_excel(writer, sheet_name='Global Settings', index=False)
        dfResamplingOriginal.to_excel(writer, sheet_name='Resampling', index=False)
        df_input.to_excel(writer, sheet_name='Batch File', index=False)
        df_DPDComparison.to_excel(writer, sheet_name="DPD Comparison", index=False)
        df_prediction.to_excel(writer, sheet_name=args["experiment"], index=False)
        
def get_params(): #Yha: The parameters & their default values are defined here directly                
    # Training settings
    parser = argparse.ArgumentParser(description='HW5 ResNet PD nni try')
    
    #Experiment to analyse
    experiment = "veci2y8m" #"4hbeo6g2" #
    task = 'regression' #Choices: classification, regression
    prediction_type = "mean" #Choices: mean, mode
    temporal_locations = 10 #5
    temporal_stride = 2
    
    dataPrefix = "IMG_1242" #"IMG_1234" #"IMG_1309" #"IMG_1291" #
    dataSuffix = "" #"_end" #Options: "_end", ""
    dataNameJoined = dataPrefix+dataSuffix
    dataSuffixOptions = ["_end", ""]
    if dataSuffix not in dataSuffixOptions:
        logger.info("Choose the right suffix... sys.exit()")
        sys.exit()
        
    settingsFile = "{}_Resampled.xlsx".format(dataNameJoined) #"{}_settings.xlsx".format(dataPrefix)
    batchRoot = "Batch_files"
    pandasRoot = os.path.join(batchRoot, settingsFile)
    #print(pandasRoot)
    
    nniSaveRoot = "/scratch/gilbreth/psardana/nni_Brownian_Motion_Characterization/"
    
    if temporal_stride < 1:
        print('Minimum temporal_stride = 1... sys.exit()')
        sys.exit()
    
    if task == 'classification':
        class_bins = 10
        metric = 'Accuracy'
    elif task == 'regression':
        class_bins = 0 
        metric = 'r_squared'
    
    parser.add_argument('--task', type=str, default=task, metavar='T',
                        help='Choices: classification, regression') 
    parser.add_argument('--metric', type=str, default=metric, metavar='M',
                        help='Choices: Accuracy, r_squared') 
    parser.add_argument('--p_type', type=str, default=prediction_type, metavar='PT',
                        help='Choices: mean, mode') 
    parser.add_argument('--class_bins', type=int, default=class_bins, metavar='CB',
                        help='How many classes in classification?')
    
    parser.add_argument('--experiment', type=str, default=experiment,
                        help='Enter the experiment folder name')
    parser.add_argument("--nniSaveRoot", type=str, default=nniSaveRoot, help="nni data save directory") 
    
    
    #Fix these according to the experiment: The following would not be tuned
    #parser.add_argument('--first_conv', type=int, default=3, metavar='FC', #256
    #                    help='size of the first convolution filter')
    #parser.add_argument('--win_size', type=int, default=256, metavar='WS', #256
    #                    help='size of crop to take from the image')
    #parser.add_argument('--segments', type=int, default=2, metavar='SEG',
    #                    help='number of images to use from a video')
    parser.add_argument('--t_locations', type=int, default=temporal_locations, metavar='TL',
                        help='number of average images to use')
    parser.add_argument('--t_stride', type=int, default=temporal_stride, metavar='TS',
                        help='how many frames to skip when moving to next temporal location')
    
    #No need to change these arguments
    parser.add_argument('--seed', type=int, default=0, metavar='S',
                        help='random seed (default: 0)')
    parser.add_argument('--no_cuda', action='store_true', default=False,
                        help='disables CUDA training')
    
    #Probably: No need to change these too
    parser.add_argument('--log_frequency', type=int, default=5, metavar='N', #5
                        help='how many times should train and validation loss should be logged per epoch')
    parser.add_argument('--num_workers', type=int, default=len(os.sched_getaffinity(0)), metavar='NW',
                        help='number of workers')
    
    parser.add_argument('--pandasRoot', type=str, default=pandasRoot, #
                        help='excel contaning the data folder names and folder metadata')
    
    
    dataRoot = "/depot/wereley/data/HydrogelProject/ImagesResampledGaussian/"
    parser.add_argument("--dataRoot", type=str, default=dataRoot, help="data directory") 
    
    first_folder = sorted(os.listdir(dataRoot))[0]
    first_data_folder = os.path.join(dataRoot, first_folder, os.listdir(os.path.join(dataRoot, first_folder))[0])
    total_frames = len(os.listdir(first_data_folder))
    parser.add_argument('--total_frames', type=int, default=total_frames, metavar='TF',
                        help='total frames to use')
    
    args, _ = parser.parse_known_args()
    return args


if __name__ == '__main__':
    try:
        params = vars(get_params())
        main(params) #Yha: params passed as args
    except Exception as exception:
        logger.exception(exception)
        raise
