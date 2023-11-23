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

from dataloaders.entire_image_temporal_stride_dataloader import *
#from config import get_params
#from architectures.HW5_ResNet import * #_bkp_bn
#from architectures.mnistNet import *
from architectures.ResNet_cifar import *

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

def plot_predicted_vs_actual(args = None, actual=[], predicted=[], r_squared = 0, index:int = 0,
                            models_path:str=""):
    text_size = 14
    linewidth = 1
    actual_arr = []
    predicted_arr = []
    dashed = [0, np.ceil(max(actual))] #np.linspace(0, np.ceil(max(actual)), len(actual))
    #print(dashed)	
    
    #print("predicted_vs_actual", actual[:5], predicted[:5])
    pva = plt.figure()
    
    plt.plot(actual, predicted, 'o', color='firebrick') #Plotting data
    plt.plot(dashed, dashed, '--', color = 'darkslategray', linewidth = linewidth) #Plotting dashed line, y = mx

    plt.title(" Predicted vs. Actual")
    plt.legend(["Data point", "y = m.x"], loc='upper left')
    #plt.xlabel('Predicted label\n\nTest Accuracy=' + str(accuracy), size=text_size)
    plt.tight_layout()
    plt.xlabel("Actual Values\n\nR-Squared=" + str(r_squared), size=text_size)
    plt.ylabel("Predicted Values", size=text_size)
    plt.savefig(os.path.join(models_path, str(args['test_set']) + args['task'] + 
                '_segments'+ str(args['segments']) + "_" + args['p_type'] +
                "_entire_image_temporal_locations" + str(args['t_locations']) + "_t_stride" + 
                str(args['t_stride']) + "predicted_vs_actual_" + str(index + 1).zfill(2)+
                '_seed' + str(args['seed']) + ".jpg"), dpi=300, bbox_inches='tight')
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

def test_regression(args, model, device, test_data_loader, index, models_path): #
    model.eval()
    
    #Variables for predicted_vs_actual scatter plot
    actual_labels_array = []
    prediction_array = []

    with torch.no_grad():
        for batch_idx, data in enumerate(test_data_loader):
            #print("I'm here" )
            inputs_array, class_labels, reg_labels = data
            actual_labels_array.append([round(item, 4) for item in reg_labels.tolist()])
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
    
    #print(len(actual_labels_array), actual_labels_array[0])
    #print(len(prediction_array), prediction_array[0])
    #sys.exit()
    r_sq = r_squared(actual=actual_labels_array, predicted=prediction_array)
    logger.info("Test r_squared = {}".format(r_sq))
    
    plot_predicted_vs_actual(args = args, actual = actual_labels_array, predicted = prediction_array, 
    r_squared = r_sq, index = index, models_path = models_path)

    return r_sq

def copy_loss_plots(models_path:str="", trials_path:str="", trials_used = []):
    for i, trial in enumerate(trials_used):
        shutil.copy2(os.path.join(trials_path, trial, "train_val_loss.png"),
                    os.path.join(models_path, "train_val_loss_"+str(i + 1).zfill(2)+".png"))

def main(args):
    seeding(seed=args['seed'])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    with open(args['jsonRoot']) as json_file:
        input_json = json.load(json_file) #Filenames: list(input_json.keys())[i]
    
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
        
        test_dataset = Loader_V1(transform = transform, args = args, loop = "test", input_json = input_json)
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
            log_array.append(test_regression(args, model, device, test_data_loader, i, models_path))
        
        logger.info('Models done: {}/{}\n'.format(i+1, len(saved_models)))

    df[args['metric']] = log_array
    with pd.ExcelWriter(os.path.join(models_path, str(args['test_set']) + args['task'] + 
                        '_segments'+ str(args['segments']) + "_" + args['p_type'] + 
                        "_entire_image_temporal_locations" + str(args['t_locations']) +
                        "_t_stride" + str(args['t_stride']) + '_seed' + str(args['seed']) + 
                        '.xlsx')) as writer:
        df.to_excel(writer, sheet_name=args['metric'])
        
def get_params(): #Yha: The parameters & their default values are defined here directly                
    # Training settings
    parser = argparse.ArgumentParser(description='HW5 ResNet PD nni try')
    
    #Experiment to analyse
    experiment = "veci2y8m" #"4hbeo6g2" #
    task = 'regression' #Choices: classification, regression
    prediction_type = "mean" #Choices: mean, mode
    temporal_locations = 5 #5
    temporal_stride = 2
    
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
    parser.add_argument('--test_set', default=["S5"], #3,1,1
                        help='test dataset')
    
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
    
    #Task and data paths: Change these if needed
    parser.add_argument('--jsonRoot', type=str, 
                        default="Batch_files/S_1_3.json",
                        help='json contaning the data folder names and folder metadata')
    
    dataRoot = "/scratch/gilbreth/psardana/Brownian_Motion_Images/"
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
