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

from dataloaders.entire_image_temporal_stride_dataloader_4flow_pandas import *
#from config import get_params
#from architectures.HW5_ResNet import * #_bkp_bn
#from architectures.mnistNet import *
from architectures.ResNet_cifar import *

logging.basicConfig(level=logging.INFO) #DEBUG
logger = logging.getLogger('nni_2D_CNN_inference')
#logger.setLevel(logging.DEBUG)

#torch.utils.data._utils.MP_STATUS_CHECK_INTERVAL = 300

import seaborn as sns
import matplotlib as mpl
#mpl.style.use('seaborn')
#cfb991 Boilermaker Gold, #8E6F3E Aged, #DAAA00 Rush, #DDB945 Field, #EBD99F Dust
#000000 Black, #555960 Steel, #6F727B Cool Gray, #9D9795 Railway Gray, #C4BFC0 Steam
#sns.set_style("darkgrid", {"grid.color": ".6", "grid.linestyle": ":"})
#sns.set(rc={'axes.facecolor':'#C4BFC0', 'figure.facecolor':'#FFFFFF'})



def seeding(seed:int = 0):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmarks = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    #np.random.seed(seed)
    #random.seed(seed)
    return None
    
def plot_confusion_matrix(args = None, cm = None, accuracy = 0, index:int = 0, models_path:str=""):
    text_size = 14
    confusion = plt.figure()
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Reds)
    plt.title('Confusion matrix')
    tick_marks = torch.arange(args['class_bins'])
    plt.xticks(tick_marks, np.arange(args['class_bins']), size=text_size) #, rotation=90
    plt.yticks(tick_marks, np.arange(start = args['class_bins']-1, stop = (0-1), step = (-1)),
                size=text_size) #Inverting Y-ticks to start 0 at bottom

    #thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], 'd'), horizontalalignment="center", color="black", size=text_size) #if cm[i, j] > thresh else "black""""

    plt.tight_layout()
    plt.ylabel('Predicted label', size=text_size)
    plt.xlabel('True label\n\nTest Accuracy=' + str(accuracy), size=text_size)
    plt.savefig(os.path.join(models_path, str(args['test_set']) + args['task'] + 
                '_segments'+ str(args['segments']) + "_" + args['p_type'] +
                "_entire_image_temporal_locations" + str(args['t_locations']) + "_t_stride" + 
                str(args['t_stride']) + "_confusion_matrix_" + str(index + 1).zfill(2)+ 
                '_seed' + str(args['seed']) + ".jpg"), dpi=300, bbox_inches='tight')
    #plt.show()
    
    confusion.clear()
    plt.close(confusion)

def r_squared(actual=[], predicted=[]):
        #print("r_squared", actual[:5], predicted[:5])
        correlation_matrix = np.corrcoef(actual, predicted)
        correlation_xy = correlation_matrix[0,1]
        r_squared = correlation_xy**2
        return round(r_squared, 3)

def meanSquareError(actual=[], predicted=[]):
    return round(np.square(np.subtract(actual, predicted)).mean(), 4)

def meanAbsoluteError(actual=[], predicted=[]):
    return round(abs(np.subtract(actual, predicted)).mean(), 4)

def plot_predicted_vs_actual(args = None, actual=[], predicted=[], flow=[], r_squared = 0, 
                            index:int = 0, models_path:str=""):
    text_size = 14
    linewidth = 1
    actual_arr = []
    predicted_arr = []
    dashed = [0, np.ceil(max(actual))] #np.linspace(0, np.ceil(max(actual)), len(actual))
    #colors = ['firebrick', 'forestgreen', 'darkviolet', 'royalblue', 'saddlebrown', 'darkorange']
    #colors = {"#000000": "Black", "#8E6F3E": "Aged", "#555960": "Steel", "#DAAA00": "Rush", 
    #          "#6F727B": "Cool Gray", "#cfb991": "Boilermaker Gold"}
    colors = ["#DAAA00", "#555960", "#9D9795", "#8E6F3E"] #"#000000"
     #, "#6F727B", "#cfb991"
    #print(dashed)
    
    #print("predicted_vs_actual", actual[:5], predicted[:5])
    pva = plt.figure()
    
    marker_list = ['s', 'o', 'x', '+'] #'^', 'o', 'v', 
    #fill_style_list = ['full', 'full', 'full', 'none']
    flow_unique = list(set(flow))
    #print(flow_unique)
    #sys.exit()
    for j, flow_type in enumerate(flow_unique):
        #print(flow_type)
        indicies = [i for i, x in enumerate(flow) if x == flow_type]
        #print(index)
        actual_indexed = [actual[i] for i in indicies]
        predicted_indexed = [predicted[i] for i in indicies]
        #print(actual_indexed)
        
        plt.plot(actual_indexed, predicted_indexed, marker_list[j], color=colors[j], fillstyle='none') #Plotting data
        #plt.plot(actual_indexed, predicted_indexed, 'o', color=colors[j], fillstyle=fill_style_list[j]) #Plotting data
        #plt.plot(actual_indexed, predicted_indexed, 'o', color=colors[j], fillstyle='none') #Plotting data
    
    plt.plot(dashed, dashed, '--', color = 'darkslategray', linewidth = linewidth) #Plotting dashed line, y = mx

    
    #legend_dict = {}
    legend_list = [item.replace("_", " ") for item in flow_unique]
    legend_list = ["".join(filter(lambda x: not x.isdigit(), item)) for item in legend_list]
    
    legend = legend_list
    #legend = list(set(flow))
    legend.append("y = x") #m.x
    plt.title("Predicted vs. Actual", fontsize = text_size)
    plt.legend(legend, loc='upper left', frameon=True, framealpha=1, fontsize=text_size)
    #plt.xlabel('Predicted label\n\nTest Accuracy=' + str(accuracy), size=text_size)
    plt.tight_layout()
    
    # Setting the background color of the plot
    # using set_facecolor() method
    #ax = plt.axes()
    #ax.set_facecolor("yellow")
    
    plt.xlabel("Actual Values\n\n$R^2$ = {}".format(str(r_squared)), size=text_size)
    plt.ylabel("Predicted Values", size=text_size)
    plt.xticks(fontsize=text_size)
    plt.yticks(fontsize=text_size)
    plt.savefig(os.path.join(models_path, str(args['test_set']) + args['task'] + 
                '_segments'+ str(args['segments']) + "_" + args['p_type'] +
                "_entire_image_temporal_locations" + str(args['t_locations']) + "_t_stride" + 
                str(args['t_stride']) + "predicted_vs_actual_" + str(index + 1).zfill(2)+
                '_seed' + str(args['seed']) + ".jpg"), dpi=1200, bbox_inches='tight')
    #plt.show()
    
    pva.clear()
    plt.close(pva)

def test_classification(args, model, device, test_data_loader, index, models_path): #
    model.eval()
    
    #Variables for consusion matrix
    confusion_matrix = torch.zeros(args['class_bins'], args['class_bins'], dtype = torch.int64)
    logger.debug('{}, {}'.format(confusion_matrix.size(), confusion_matrix[0][0]))
    logger.debug('{}'.format(confusion_matrix[9][9] + 1))
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch_idx, data in enumerate(test_data_loader):
            #print("I'm here" )
            inputs_array, class_labels, reg_labels = data
            #print(len(inputs_array), inputs_array[0].shape)
            #sys.exit()
            
            #print('Class Labels:', class_labels)
            
            class_labels = class_labels.to(device)
            
            predicted_array = []
            for inputs in inputs_array:
                inputs = inputs.to(device)
                output = model(inputs)
            
                #predicted_array is a list of tensors
                # get the index of the max log-probability
                #Need to convert to double to apply torch.mean()
                predicted_array.append(output.argmax(dim=1, keepdim=True).double()) #
                
            #Mean Prediction rounded to closest integer
            #Need to convert to double to calculate correct
            #print("predicted_array", len(predicted_array), predicted_array[0].shape) #predicted_array, 
            #print(predicted_array[0])
            #print(class_labels)
            #temp = torch.stack(predicted_array)
            #print("temp", temp.shape)
            #sys.exit()
            if args['p_type'] == "mean":
                predicted = torch.round(torch.mean(torch.stack(predicted_array), dim=0)).long()
            elif args['p_type'] == "mode":
                #mode returns 2 tensors: mode value and frequency of that value
                predicted = torch.mode(torch.stack(predicted_array), dim=0)[0].long()
            else:
                print("prediction_type can only be mean or mode")
                print("sys.exit")
                sys.exit()
            #print(len(predicted), predicted) #[0] , predicted
            #sys.exit()
            
            #Mode Prediction
            #freqs = itertools.groupby(Counter(predicted_array).most_common(), lambda x:x[1])
            #mode_predicted = [val for val,count in next(freqs)[1]]

            
            correct += predicted.eq(class_labels.view_as(predicted)).sum().item()
            total += class_labels.size(0)
            
            #logger.info("Is this false: {}".format(model.training))
            if batch_idx in args['test_log_interval']:
                logger.info("{}/{} Inference batches done\tSample classification label = {}, prediction = {}".format(
                        batch_idx, len(test_data_loader), class_labels[0], predicted[0].item()))
                
            for c_label, r_label, prediction in zip(class_labels, reg_labels, predicted):
                prediction = prediction.item()
                logger.debug("c_label = {}, prediction = {}".format(c_label, prediction))
                confusion_matrix[prediction][c_label] += 1 #Predicted: Vertical, True: Horizontal
                #sys.exit()
            
    confusion_matrix = torch.flip(confusion_matrix, [0]) #Select the axis to flip (0: Vertical)
    accuracy = round(100. * correct / total, 2)
    
    logger.info("Test Accuracy = {}".format(accuracy))
    
    plot_confusion_matrix(args = args, cm = confusion_matrix, accuracy = accuracy, index=index,
    models_path=models_path)

    return accuracy

def test_regression(args, model, df, device, test_data_loader, index, models_path): #
    model.eval()
    
    #Variables for predicted_vs_actual scatter plot
    actual_labels_array = []
    prediction_array = []
    flow_array = []

    with torch.no_grad():
        for batch_idx, data in enumerate(test_data_loader):
            #print("I'm here" )
            #inputs_array, class_labels, reg_labels, flow_type = data
            inputs_array, reg_labels, flow_type = data
            actual_labels_array.append([round(item, 4) for item in reg_labels.tolist()])
            #print(flow_type)
            flow_array.append([item for item in flow_type])
            #print(len(inputs_array), inputs_array[0].shape)
            #sys.exit()
            
            #print('Regression Labels:', reg_labels)
            
            reg_labels = reg_labels.to(device)
            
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
            if batch_idx in args['test_log_interval']:
                logger.info("{}/{} Inference batches done\tSample regresion label = {}, single crop prediction = {}".format(
                        batch_idx, len(test_data_loader), round(reg_labels[0].item(), 4), 
                        round(output[0].item(), 4)))
                    
    #Flattening the lists
    actual_labels_array = [item for sublist in actual_labels_array for item in sublist]
    prediction_array = [item for sublist in prediction_array for item in sublist]
    flow_array = [item for sublist in flow_array for item in sublist]
    #print(len(flow_array), flow_array)
    #print(len(prediction_array), prediction_array)
    #print(len(actual_labels_array), actual_labels_array[0])
    #print(len(prediction_array), prediction_array[0])
    #sys.exit()
    r_sq = r_squared(actual=actual_labels_array, predicted=prediction_array)
    MSE = meanSquareError(actual_labels_array, prediction_array)
    MAE = meanAbsoluteError(actual_labels_array, prediction_array)
    logger.info("Test r_squared = {}, MSE = {}, MAE = {}".format(r_sq, MSE, MAE))
    
    plot_predicted_vs_actual(args = args, actual = actual_labels_array, predicted = prediction_array, 
                            flow = flow_array, r_squared = r_sq, index = index, 
                            models_path = models_path)
                            
    df["DPDDiffusionCoefficient"] = prediction_array

    return r_sq, MSE, MAE, df

def copy_loss_plots(models_path:str="", trials_path:str="", trials_used = []):
    for i, trial in enumerate(trials_used):
        shutil.copy2(os.path.join(trials_path, trial, "train_val_loss.png"),
                    os.path.join(models_path, "train_val_loss_"+str(i + 1).zfill(2)+".png"))

def main(args):
    seeding(seed=args['seed'])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    df_input = pd.read_excel(args['pandasRoot'])
    df_input = df_input[df_input['Trial'].isin(args['test_set'])].reset_index(drop=True)

    #with open(args['test_jsonRoot']) as json_file:
    #    test_json = json.load(json_file) #Filenames: list(input_json.keys())[i]
    
    experiment_path = os.path.join(args['nniSaveRoot'], args['experiment'])
    models_path = os.path.join(experiment_path, 'models')
    trials_path = os.path.join(experiment_path, 'trials')
    
    with open(os.path.join(models_path, 'trial_used.txt'), 'r') as f:
        trials_used = [str(item) for item in re.findall(r"[A-Za-z0-9\-\']+", f.read())]
    logger.debug('{}, {}'.format(trials_used, trials_used[0]))
    #sys.exit()
    
    #Copy loss plots
    copy_loss_plots(models_path = models_path, trials_path = trials_path, 
                    trials_used = trials_used)
    
    saved_models = [item for item in os.listdir(models_path) if item.endswith('.pth')]
    saved_models = sorted(saved_models)
    
    transform = tvt.Compose([tvt.ToTensor(), tvt.Normalize((0.5), (0.5))])

    #Netron dummy
    #from torch.autograd import Variable
    #dummy_input = Variable(torch.randn(1, 1, 256, 256)) 

    df = pd.DataFrame()
    df.index.name = 'model'
    log_array = []
    MSE_array = []
    MAE_array = []
    diffusionDict = {}
    for i, item in enumerate(saved_models):
        #Read hyperparameter file
        with open(os.path.join(trials_path, trials_used[i],'parameter.cfg')) as json_file:
            hyperparameter = json.load(json_file)['parameters'] #Filenames: list(input_json.keys())[i]
        #print(hyperparameter)
        
        #Loading additional parameters
        with open(os.path.join(trials_path, trials_used[i],'additional_parameters.json')) as json_file:
            additional_parameters = json.load(json_file) #Filenames: list(input_json.keys())[i]
        #Adding important additional hyperparameters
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
        logger.debug(args)
        
        #args['batch_size'] = 1
        
        test_dataset = Loader_V1(transform = transform, args = args, loop = "test", df = df_input) #input_json = test_json)
        test_data_loader = torch.utils.data.DataLoader(dataset = test_dataset, batch_size = args['batch_size'],
                                                      shuffle = True, num_workers = args['num_workers']) #0) #
        
        args['test_log_interval'] = [max(item) for item in np.array_split(
                        range(len(test_data_loader)), args['log_frequency'])]
        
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
        
        if args['task'] == 'classification':
            log_array.append(test_classification(args, model, device, test_data_loader, i, models_path))
        elif args['task'] == 'regression':
            regression_output = test_regression(args, model, df_input, device, test_data_loader, i, models_path)
            log_array.append(regression_output[0])
            MSE_array.append(regression_output[1])
            MAE_array.append(regression_output[2])
            diffusionDict["Model {}".format(i)] = regression_output[3]
        
        logger.info('Models done: {}/{}\n'.format(i+1, len(saved_models)))

    df[args['metric']] = log_array
    df["MeanSquareError"] = MSE_array
    df["MeanAbsoluteError"] = MAE_array
    df.index = df.index + 1
    #Saving overall performance
    with pd.ExcelWriter(os.path.join(models_path, str(args['test_set']) + args['task'] + 
                        '_segments'+ str(args['segments']) + "_" + args['p_type'] + 
                        "_entire_image_temporal_locations" + str(args['t_locations']) +
                        "_t_stride" + str(args['t_stride']) + '_seed' + str(args['seed']) + 
                        '.xlsx')) as writer:
        df.to_excel(writer, sheet_name=args['metric'])
    #Saving individual results
    with pd.ExcelWriter(os.path.join(models_path, str(args['test_set']) + args['task'] + 
                        '_segments'+ str(args['segments']) + "_" + args['p_type'] + 
                        "_entire_image_temporal_locations" + str(args['t_locations']) +
                        "_t_stride" + str(args['t_stride']) + '_seed' + str(args['seed']) + 
                        '_allPredictions' + '.xlsx')) as writer:  
        for k, v in diffusionDict.items():
            v.to_excel(writer, sheet_name=k, index=False)
        
def get_params(): #Yha: The parameters & their default values are defined here directly                
    # Training settings
    parser = argparse.ArgumentParser(description='HW5 ResNet PD nni try')
    
    #Experiment to analyse
    experiment = "pw0e41mu" #No_Flow: veci2y8m, 4flow: 28krf97b
    task = 'regression' #Choices: classification, regression
    flows = ["No_Flow", "Couette_Flow", "Poiseuille_Flow", "Uniform_Flow"] #
    test_set = [3] #test_set = 3
    temporal_locations = 5 #5
    temporal_stride = 4 #veci2y8m: 2, 28krf97b: 4
    
    prediction_type = "mean" #Choices: mean, mode
    nniSaveRoot = "/scratch/gilbreth/psardana/nni_Brownian_Motion_Characterization/"
    
    
    pandasRoot = "Batch_files/test_4flow.xlsx" #test_4flow #test_4flow_set3_quarter_size 
    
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
    parser.add_argument('--test_set', default=['{}_{}'.format(item, item2) for item in #["S", "L_S", "S_S", "DS_S"]
                        flows for item2 in test_set], help='test dataset')
    
    #No need to change these arguments
    parser.add_argument('--seed', type=int, default=1, metavar='S',
                        help='random seed (default: 0)')
    parser.add_argument('--no_cuda', action='store_true', default=False,
                        help='disables CUDA training')
    
    #Probably: No need to change these too
    parser.add_argument('--log_frequency', type=int, default=5, metavar='N', #5
                        help='how many times should train and validation loss should be logged per epoch')
    parser.add_argument('--num_workers', type=int, default=len(os.sched_getaffinity(0)), metavar='NW', #len(os.sched_getaffinity(0))
                        help='number of workers') #4
    
    #Task and data paths: Change these if needed
    parser.add_argument('--pandasRoot', type=str, default=pandasRoot, #
                        help='excel contaning the data folder names and folder metadata')
    
    #parser.add_argument('--test_jsonRoot', type=str, 
    #                    default="/home/psardana/Batch_files/test_4flow_set3_quarter_size.json",
    #                    help='json contaning the data folder names and folder metadata')
    
    dataRoot = "/scratch/gilbreth/psardana/data/Brownian_Motion_Images" #/
    #dataRoot = "/depot/wereley/data/Brownian_Motion_Images/"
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
