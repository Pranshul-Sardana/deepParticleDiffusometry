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

#from dataloaders.entire_image_temporal_stride_dataloader_temperature import *
from dataloaders.entire_image_temporal_stride_dataloader_temperature import *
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
mpl.rcParams.update({'errorbar.capsize': 2})
#cfb991 Boilermaker Gold, #8E6F3E Aged, #DAAA00 Rush, #DDB945 Field, #EBD99F Dust
#000000 Black, #555960 Steel, #6F727B Cool Gray, #9D9795 Railway Gray, #C4BFC0 Steam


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

def four_parameter_dynamic_viscosity(t=273.15): #Document: Temperature_dependence_of_viscosity
    a = 1.856*(10**-11) #Units: mPa·s
    b = 4209 #Units: K
    c = 0.04527 #Units: K^-1
    d = -3.376*(10**-5) #Units: K^-2
    
    visc = a*math.exp((b/t)+c*t+d*(t**2)) #Units: mPa.S
    
    return visc

def diffusion_coefficient(t=273.15, p_dia=400*(10**-9), visc=1.726):
    kb = 1.38064852*(10**-16)*(10**-4) #Boltzmann Constant, Units (cgs): m^2.g.s^-2.K^-1
    
    diff = kb*t/(3*math.pi*p_dia*visc)
    
    return diff

def plot_predicted_vs_actual(args = None, df_result = None, middle_r_squared = 0, #actual=[], predicted=[], 
                            index:int = 0, models_path:str=""): #max_r_squared = 0, 
    #colors = ['firebrick', 'forestgreen', 'darkviolet', 'black', 'saddlebrown', 'darkorange'] #'royalblue'
    colors = ["#8E6F3E"] #"#DAAA00", "#555960", "#9D9795", 
    #legend = ['Mean prediction']#sorted(list(df_result['Trial'].unique()))
    #Create vertical boundries between Actual Values of different images
    image_tmax = sorted(list(df_result['t_max'].unique()))
    image_viscosity = [four_parameter_dynamic_viscosity(item) 
                        for item in image_tmax]
    image_boundaries = [diffusion_coefficient(t=item[0], p_dia=400*(10**-9), visc=item[1])*(10**12)
                        for item in zip(image_tmax, image_viscosity)]
    text_size = 14
    linewidth = 1
    #dashed_min = [0, np.ceil(max(df_result['True Min']))] #np.linspace(0, np.ceil(max(actual)), len(actual))
    dashed_middle = [min(df_result['True Middle']), np.ceil(max(df_result['True Middle']))] #np.linspace(0, np.ceil(max(actual)), len(actual))
    #dashed_max = [0, np.ceil(max(df_result['True Max']))] #np.linspace(0, np.ceil(max(actual)), len(actual))
    #print(dashed_middle)	
    
    #print("predicted_vs_actual", actual[:5], predicted[:5])
    pva = plt.figure()

    #Plotter scatter
    #for plot_i, item in enumerate(sorted(list(df_result['True Middle'].unique()))):
    df_mean = df_result.groupby('True Middle').mean()
    df_std = df_result.groupby('True Middle').std()
    #df_temp['True Middle'] #.to_list()
    #plt.plot(df_temp.index, df_temp['Predicted'], 'o', color=colors[plot_i]) #, color='firebrick' #Plotting data
    errorbar = plt.errorbar(df_mean.index, df_mean['Predicted'], yerr=df_std['Predicted'],
                            fmt='o', color=colors[0]) #, label='Mean prediction' #'firebrick'
    #plt.legend(legend, loc='upper left')
    #legend = []
    
    
    #for plot_i, item in enumerate(legend):
    #    df_temp = df_result[df_result['Trial'] == item]
    #    plt.plot(df_temp['True Middle'], df_temp['Predicted'], 'o', color=colors[plot_i]) #, color='firebrick' #Plotting data
    
    plt.plot(df_result['True Middle'], df_result['True Min'], '-', color='darkslategray', linewidth = linewidth) #Plotting TRUE (NOT y=mx) coefficeint dashed 
    diff_line = plt.plot(df_result['True Middle'], df_result['True Middle'], '-', color='darkslategray', linewidth = linewidth) #Plotting TRUE (NOT y=mx) coefficeint dashed line
    plt.plot(df_result['True Middle'], df_result['True Max'], '-', color='darkslategray', linewidth = linewidth) #Plotting TRUE (NOT y=mx) coefficeint dashed 
    #plt.plot(dashed_middle, dashed_middle, '--', color = 'darkslategray', linewidth = linewidth) #Plotting dashed line, y = mx
    
    #Plotting vertical lines for image_boundaries
    for item in image_boundaries[:-1]:
        im_bound = plt.plot([item]*len(dashed_middle), dashed_middle, '--', color = 'black', linewidth = linewidth) #'firebrick' #royalblue
    
    #legend.append("y = m.x")
    #legend.append("True Value")
    #legend.append("Image boundaries")

    plt.title("Predicted vs. Actual", fontsize = text_size)
    #plt.legend(legend, loc='upper left')
    plt.legend([errorbar, diff_line[0], im_bound[0]], 
                ['Mean prediction (& SD)', 'Diffusion Coefficient', 'Image boundaries'], 
                loc='upper left', frameon=True, framealpha=1, fontsize = text_size) #[0]
    plt.tight_layout()
    # = {}".format(str(r_squared)
    plt.xticks(fontsize=text_size)
    plt.yticks(fontsize=text_size)
    plt.xlabel("Actual Values\n\nMiddle $R^2$ = {}\nMean SD = {}".format( #, \nMax R-Squared= {}
                middle_r_squared, round(df_std['Predicted'].mean(), 3)), size=text_size) #middle_r_squared, max_r_squared
    plt.ylabel("Predicted Values", size=text_size)
    plt.savefig(os.path.join(models_path, str(args['test_set']) + args['task'] + 
                '_segments'+ str(args['segments']) + "_" + args['p_type'] +
                "_temperature_dataset_temporal_locations" + str(args['t_locations']) + "_t_stride" + 
                str(args['t_stride']) + "_window_stride" + str(args['window_stride']) + 
                "_predicted_vs_actual_" + str(index + 1).zfill(2)+ '_seed' + str(args['seed']) + ".jpg"), 
                dpi=1200, bbox_inches='tight') #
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
            inputs_list, class_labels, reg_labels = data
            #print(len(inputs_list), inputs_list[0].shape)
            #sys.exit()
            
            #print('Class Labels:', class_labels)
            
            class_labels = class_labels.to(device)
            
            predicted_list = []
            for inputs in inputs_list:
                inputs = inputs.to(device)
                output = model(inputs)
            
                #predicted_list is a list of tensors
                # get the index of the max log-probability
                #Need to convert to double to apply torch.mean()
                predicted_list.append(output.argmax(dim=1, keepdim=True).double()) #
                
            #Mean Prediction rounded to closest integer
            #Need to convert to double to calculate correct
            #print("predicted_list", len(predicted_list), predicted_list[0].shape) #predicted_list, 
            #print(predicted_list[0])
            #print(class_labels)
            #temp = torch.stack(predicted_list)
            #print("temp", temp.shape)
            #sys.exit()
            if args['p_type'] == "mean":
                predicted = torch.round(torch.mean(torch.stack(predicted_list), dim=0)).long()
            elif args['p_type'] == "mode":
                #mode returns 2 tensors: mode value and frequency of that value
                predicted = torch.mode(torch.stack(predicted_list), dim=0)[0].long()
            else:
                print("prediction_type can only be mean or mode")
                print("sys.exit")
                sys.exit()
            #print(len(predicted), predicted) #[0] , predicted
            #sys.exit()
            
            #Mode Prediction
            #freqs = itertools.groupby(Counter(predicted_list).most_common(), lambda x:x[1])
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
    min_labels_list = []
    middle_labels_list = []
    max_labels_list = []
    prediction_list = []
    tmax_list = []
    tmin_list = []
    simulation_batch_list = []

    with torch.no_grad():
        for batch_idx, data in enumerate(test_data_loader):
            #print("I'm here" )
            inputs_super_list, min_reg_tensor, middle_reg_tensor, max_reg_tensor, meta_data = data
            #inputs_super_list, middle_reg_tensor, meta_data = data
            #print(meta_data[0], type(meta_data[2]))
            #Regression super tensor is returned in default mode for the batch
            #Here, all the outputs from different batches are appended sequentially
            #So, it needs to be transposed to make the shapes correct
            min_reg_tensor = torch.t(min_reg_tensor)
            middle_reg_tensor = torch.t(middle_reg_tensor)
            max_reg_tensor = torch.t(max_reg_tensor)
            #print(len(inputs_super_list), reg_labels)
            #print(len(inputs_super_list), len(inputs_super_list[0]), inputs_super_list[0][0].shape)
            #print(middle_reg_tensor.shape) #middle_reg_tensor
            #print(max_reg_tensor.shape) 
            
            #for each diffusion coefficient in the list
            #with torch.no_grad():
            for input_idx, inputs_list in enumerate(inputs_super_list): #[2:]
            #for inputs_list, reg_labels in zip(inputs_super_list, middle_reg_tensor):
                min_labels = min_reg_tensor[input_idx]
                middle_labels = middle_reg_tensor[input_idx]
                max_labels = max_reg_tensor[input_idx]
                
                #print(len(inputs_list), inputs_list[0].shape)
                
                #print(middle_labels.tolist())
                min_labels_list.append([round(item, 4) for item in min_labels.tolist()])
                middle_labels_list.append([round(item, 4) for item in middle_labels.tolist()])
                max_labels_list.append([round(item, 4) for item in max_labels.tolist()])
                #print(len(inputs_list), inputs_list[0].shape)
                tmax_list.append([round(item, 2) for item in meta_data[0].tolist()])
                tmin_list.append([round(item, 2) for item in meta_data[1].tolist()])
                simulation_batch_list.append(list(meta_data[2]))
                
                #print(tmax_list, tmin_list, simulation_batch_list)
                #print('Middle Labels:', middle_labels)
                #print('Max Labels:', max_labels)
                
                #sys.exit()
                
                #No actual need of sending middle_labels to device
                #Done to replicate bare bones of training and validation loop (loss calculation)
                middle_labels = middle_labels.to(device)
                #max_labels = max_labels.to(device)
                
                predicted_list = []
                for inputs in inputs_list:
                    #print(inputs.shape)
                    inputs = inputs.to(device)
                    output = model(inputs)
                    output = output.view(output.shape[0],)
                    predicted_list.append(output) #Prediction per patch
                    
                #print(len(predicted_list), predicted_list[0].shape, predicted_list[0])
                #temp = torch.mean(torch.stack(predicted_list), dim=0)
                #print(temp)
                #print(temp.tolist(), temp.tolist()[0])
                #sys.exit()
                
                #if input_idx == 2:
                #print(len(predicted_list), predicted_list)
                
                if args['p_type'] == "mean":
                    #prediction = 
                    prediction_list.append([round(item, 4) for item in 
                                            torch.mean(torch.stack(predicted_list), dim=0).tolist()])
                                            #torch.round()* 10^4/10^4#.long()
                    #print('aa', [round(item, 4) for item in 
                    #torch.mean(torch.stack(predicted_list), dim=0).tolist()])
                    #print(prediction_list)
                    #sys.exit()
                else:
                    print("Only mean regression implemented")
                    print("sys.exit")
                    sys.exit()
                #print(prediction_list) #[:4])
                #print(middle_labels_list) #[:4])
                #print(len(prediction_list), [item for sublist in prediction_list for item in sublist][:20]) #[0] , predicted
                #print(len(middle_labels_list), [item for sublist in middle_labels_list for item in sublist][:20]) #[0] , predicted
                #print(len(max_labels_list), max_labels_list) #[0] , predicted
                #if input_idx == 3:
                    #sys.exit()
                
            #logger.info("Is this false: {}".format(model.training))
            if batch_idx%2 == 0: #in args['test_log_interval']:
                logger.info("{}/{} Inference batches done\tSample regresion label = {}, single crop prediction = {}".format(
                        batch_idx, len(test_data_loader), round(middle_labels[0].item(), 4), 
                        round(output[0].item(), 4)))
                    
    #Flattening the lists
    min_labels_list = [item for sublist in min_labels_list for item in sublist]
    middle_labels_list = [item for sublist in middle_labels_list for item in sublist]
    max_labels_list = [item for sublist in max_labels_list for item in sublist]
    prediction_list = [item for sublist in prediction_list for item in sublist]
    tmax_list = [item for sublist in tmax_list for item in sublist]
    tmin_list = [item for sublist in tmin_list for item in sublist]
    simulation_batch_list = [item for sublist in simulation_batch_list for item in sublist]
    
    df_result = pd.DataFrame(list(zip(simulation_batch_list, tmin_list, tmax_list, 
                            min_labels_list, middle_labels_list, max_labels_list, 
                            prediction_list)),
                            columns=['Trial', 't_min', 't_max', 'True Min', 'True Middle', 
                            'True Max', 'Predicted'])
    #print(df_result[:10])
    df_result.to_excel('df_result.xlsx')
    #df_temp = df_temp.groupby(groupby)
    #df_temp = df_result[["Trial", "True Middle", "Predicted"]]#"True Min", "True Middle", "True Max"
    
    #sys.exit()
    middle_r_sq = r_squared(actual=middle_labels_list, predicted=prediction_list)
    #max_r_sq = r_squared(actual=max_labels_list, predicted=prediction_list)
    logger.info("Middle r_squared = {}".format(middle_r_sq))
    #logger.info("Max r_squared = {}".format(max_r_sq))
    
    plot_predicted_vs_actual(args = args, df_result = df_result, middle_r_squared = middle_r_sq, 
                            index = index, models_path = models_path) #max_r_squared = max_r_sq, 

    return middle_r_sq #, max_r_sq

def copy_loss_plots(models_path:str="", trials_path:str="", trials_used = []):
    for i, trial in enumerate(trials_used):
        shutil.copy2(os.path.join(trials_path, trial, "train_val_loss.png"),
                    os.path.join(models_path, "train_val_loss_"+str(i + 1).zfill(2)+".png"))

def main(args):
    seeding(seed=args['seed'])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    #with open(args['jsonRoot']) as json_file:
    #    input_json = json.load(json_file) #Filenames: list(input_json.keys())[i]
    df_input = pd.read_excel(args['pandasRoot'])
    #print(df_input.columns)
    #sys.exit()
    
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
    middle_r_sq_list = []
    #max_r_sq_list = []
    for i, item in enumerate(saved_models):
        #Read hyperparameter file
        with open(os.path.join(trials_path, trials_used[i],'parameter.cfg')) as json_file:
            hyperparameter = json.load(json_file)['parameters'] #Filenames: list(input_json.keys())[i]
        #print(hyperparameter)
        
        #Loading additional parameters
        with open(os.path.join(trials_path, trials_used[i],'additional_parameters.json')) as json_file:
            additional_parameters = json.load(json_file) #Filenames: list(input_json.keys())[i]
        #Adding important to hyperparameters
        hyperparameter['segments'] = additional_parameters['segments'] #16 #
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
        
        test_dataset = Loader_V1(transform = transform, args = args, loop = "test", df = df_input)
        test_data_loader = torch.utils.data.DataLoader(dataset = test_dataset, batch_size = args['batch_size'],
                                                      shuffle = True, num_workers = args['num_workers']) #0) #
        #print(np.array_split(range(len(test_data_loader)), args['log_frequency']))
        args['test_log_interval'] = [len(item) for item in np.array_split(
                        range(len(test_data_loader)), args['log_frequency'])
                        if len(item) > 0]
        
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
            log_list.append(test_classification(args, model, device, test_data_loader, i, models_path))
        elif args['task'] == 'regression':
            middle_r_sq = test_regression(args, model, device, test_data_loader, i, models_path) #, max_r_sq
            middle_r_sq_list.append(middle_r_sq)
            #max_r_sq_list.append(max_r_sq)
            #log_list.append()
        
        logger.info('Models done: {}/{}\n'.format(i+1, len(saved_models)))
        #sys.exit()
        
    df['Middle r_squared'] = middle_r_sq_list
    #df['Max r_squared'] = max_r_sq_list
    with pd.ExcelWriter(os.path.join(models_path, str(args['test_set']) + args['task'] + 
                        '_segments'+ str(args['segments']) + "_" + args['p_type'] + 
                        "_temperature_dataset_temporal_locations" + str(args['t_locations']) +
                        "_t_stride" + str(args['t_stride']) + "_window_stride" + 
                        str(args['window_stride']) + '_seed' + str(args['seed']) + 
                        '.xlsx')) as writer:
        df.to_excel(writer, sheet_name=args['metric'])
                    
def get_params(): #Yha: The parameters & their default values are defined here directly                
    # Training settings
    parser = argparse.ArgumentParser(description='HW5 ResNet PD nni try')
    
    #Experiment to analyse
    experiment = "veci2y8m" #"4hbeo6g2" #'vzcm4d2n' (missing additional parameter json) #
    task = 'regression' #Choices: classification, regression
    prediction_type = "mean" #Choices: mean, mode
    temporal_locations = 5 #5
    temporal_stride = 2
    window_stride = 128 #How many pixels to skip while moving vertically (diffusion changes vertically)
    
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
    parser.add_argument('--window_stride', type=int, default=window_stride, metavar='WS',
                        help='how many frames to skip when moving to next temporal location')
    parser.add_argument('--test_set', default=["s1", "s2", "s3"],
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
    parser.add_argument('--pandasRoot', type=str, 
                        default="Batch_files/Temperature Dataset S1_S5.xlsx", #Temperature Dataset temp.xlsx", #
                        help='excel contaning the data folder names and folder metadata')
    
    dataRoot = "/depot/wereley/data/Brownian_Motion_Images/" #Brownian_Motion_Images_zz/" #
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
