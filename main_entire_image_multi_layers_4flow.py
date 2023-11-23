"""
A deep MNIST classifier using convolutional layers.

This file is a modification of the official pytorch mnist example:
https://github.com/pytorch/examples/blob/master/mnist/main.py
"""

import os
import re
import math
import json
import shutil
import argparse
import logging
import nni
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
from nni.utils import merge_parameter
import torchvision.transforms as tvt

import GPUtil

from dataloaders.single_crop_dataloader_pandas import *
import dataloaders.entire_image_dataloader_pandas as stable_dataloader

#from config import get_params

#from architectures.HW5_ResNet import *
#from architectures.mnistNet import *
from architectures.ResNet_cifar import *

logger = logging.getLogger('nni_2D_CNN')

#Removing anomaly detection to avoid 'CudnnBatchNormBackward0' returned nan values in its 0th output.
torch.autograd.set_detect_anomaly(False)

def seeding(seed:int = 0):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    #torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmarks = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    #random.seed(seed)
    return None

def best_losses(current_loss, args = None, model = None, device = None, 
                stable_val_data_loader = None):
    #Wouldn't work with standalone mode where .py is called directly
    #Not a directory: '/scratch/.../nni_Brownian_Motion_Characterization/STANDALONE/top_validation_loss.txt'
    experiment_path = os.path.join(args['nniSaveRoot'], nni.get_experiment_id())
    logger.debug('Content of experiment_path = {}'.format(os.listdir(experiment_path)))
    if 'top_validation_loss.txt' not in os.listdir(experiment_path):
        logger.debug('Loss file not found. Copying file')
        shutil.copy2('top_validation_loss.txt', experiment_path)

    logger.debug('Opening file: {}'.format(os.path.join(experiment_path, 'top_validation_loss.txt')))

    with open(os.path.join(experiment_path, 'top_validation_loss.txt')) as f:
        best_loss = f.read()[1:-1].split(",")
        best_loss = [float(item) for item in best_loss]
        logger.debug('Top losses are: {}'.format(best_loss))
        
        #Using current loss as a noisy evaluator
        #Noisy is the cost one has to pay if one want's to keep the computation cost lower
        #One can avoid computing the entire image in validation pass everytime if this is used
        #Downside: Some checkpoints might be good, but will not be well evaluated because of noisy
        if current_loss < max(best_loss):
            if args['task'] == 'classification':
                current_loss = stable_val_classification(args, model, device, stable_val_data_loader)
            elif args['task'] == 'regression':
                current_loss = stable_val_regression(args, model, device, stable_val_data_loader)
            #current_loss = stable_loss
            logger.debug('New global minumum stable loss is {}'.format(current_loss)) #stable_loss
            best_loss.append(current_loss) #Append stable loss
            best_loss = (sorted(best_loss))[:args['models_to_save']] #Sorting to check if stable loss is in the top n
            logger.debug('Updated top losses are {}'.format(best_loss))
            
            #Global top n losses and checkpoints
            if current_loss in best_loss: #stable_loss
                loss_rank = best_loss.index(current_loss)+1 #stable_loss
                logger.debug('Best Model Found. Saving at rank {}'.format(loss_rank))
                save_model(args, model, loss_rank)
                update_best_losses(best_loss, args = args)

def update_best_losses(best_loss, args = None):
    experiment_path = os.path.join(args['nniSaveRoot'], nni.get_experiment_id())
    
    with open(os.path.join(experiment_path, 'top_validation_loss.txt'),'w+') as f:
        #old_loss = f.read()[1:-1].split(",")
        #old_loss = [int(item) for item in best_loss]
        
        #logger.info('Writing file: {}'.format(os.path.join(experiment_path, 'top_validation_loss.txt')))
        f.write(str(best_loss))

    with open(os.path.join(experiment_path, 'top_validation_loss.txt')) as f:
        logger.debug('Reading the saved file. Top losses are {}\n'.format(f.read()))

def update_trials_used(args = None, path='', index=0):
    logger.debug('Models path is: {}'.format(path))
    with open(os.path.join(path, 'trial_used.txt'), 'r') as f:
        trials_used = [str(item) for item in re.findall(r"[A-Za-z0-9\-\']+", f.read())]
        logger.debug('Trials used are: {}'.format(trials_used))
        
    #trials_used[index] = nni.get_trial_id()
    trials_used.insert(index, nni.get_trial_id())
    trials_used = trials_used[:args['models_to_save']]
    logger.debug('Updated trials are: {}'.format(trials_used))
        
    with open(os.path.join(path, 'trial_used.txt'), 'w') as f:
        f.write(json.dumps(trials_used))

def save_model(args, model, loss_rank: int = 0):
    experiment_path = os.path.join(args['nniSaveRoot'], nni.get_experiment_id())
    models_path = os.path.join(experiment_path, 'models')
    
    if 'models' not in os.listdir(experiment_path):
        os.mkdir(models_path)
    
    if 'trial_used.txt' not in os.listdir(models_path):
        logger.info('Trials used file not found. Copying file')
        shutil.copy2('trial_used.txt', models_path)    
    
    current_checkpoints = [_ for _ in os.listdir(models_path) if _.endswith(".pth")]
    current_checkpoints = [item for item in reversed(sorted(current_checkpoints))]
    
    new_checkpoint = 'model_'+str(loss_rank).zfill(2)+'.pth'
    #new_chkpt_num = int(re.findall(r'\d+', new_checkpoint)[0]) #+ 1
    #print("new_chkpt_num", new_chkpt_num)
    
    #Renaming previous checkpoints
    if new_checkpoint in current_checkpoints:
        for item in current_checkpoints: #Item is the current file
            #print(item)
            checkpoint_number = int(re.findall(r'\d+', item)[0])
            #print(checkpoint_number)
            if loss_rank <= checkpoint_number:
                new_file = re.split(r'\d+', item)
                new_file = new_file[0] + str(checkpoint_number + 1).zfill(2) + new_file[1]
                new_file = os.path.join(models_path, new_file)
                old_file = os.path.join(models_path, item)
                logger.debug("{} chekpoint exists. Renaming it to {}".format(item, new_file))
                os.rename(old_file, new_file)
    
    #Saving current checkpoint
    torch.save(model.state_dict(), os.path.join(models_path, new_checkpoint))
    #Saving current checkpoint: Entire model
    #torch.save(model, os.path.join(models_path, new_checkpoint))
    update_trials_used(args=args, path=models_path, index=(loss_rank-1))
    
    
    #Removing more than n checkpoints
    current_checkpoints = sorted([_ for _ in os.listdir(models_path) if _.endswith(".pth")])
    current_nums = sorted([int(re.findall(r'\d+', _)[0]) for _ in current_checkpoints])
    logger.debug("Current checkpoints {}".format(current_checkpoints))
    logger.debug("Current nums {}".format(current_nums))
    
    #current_nums = current_nums[5:]
    #if len(current_nums) > 0:
    #    for num in current_nums:
    #        os.remove(os.path.join(models_path, current_checkpoints[current_nums.index(num)]))
    for num in current_nums:
        if num > args['models_to_save']:
            if current_checkpoints[current_nums.index(num)] in os.listdir(models_path):
                os.remove(os.path.join(models_path, current_checkpoints[current_nums.index(num)]))

def plot_loss_graph(args = None, tr_loss = [], val_loss = []): #self,
    '''
    Plotting training loss
    '''
    fontsize = 14
    
    #Normalizing loss
    tr_loss = [loss/max(tr_loss) for loss in tr_loss]
    val_loss = [loss/max(val_loss) for loss in val_loss]
    
    #Plotting
    loss_graph = plt.figure(figsize=(10,5))
    plt.title("Normalized Loss vs. Iterations", fontsize=18)
    
    #Plot arrays
    plt.plot(tr_loss, label='Normalized Training loss', color='firebrick')
    plt.plot(val_loss, label='Normalized Validation loss', color='seagreen')
    
    #Add Least validation loss location, text, and arrow
    plt.scatter(x = val_loss.index(min(val_loss)), y = min(val_loss), s=250, marker='*', 
                color='seagreen')
    plt.text(val_loss.index(min(val_loss)) - 0.2, min(val_loss) + 0.05, 'Least Val Loss', 
                fontsize=fontsize)
    plt.arrow(val_loss.index(min(val_loss)) + 0.2, min(val_loss) + 0.05, -0.2, -0.05, 
              head_width=0, color='black')
    
    #Label Plot
    plt.xticks(fontsize=fontsize)
    plt.yticks(fontsize=fontsize)
    plt.xlabel("Iterations", fontsize=fontsize)
    plt.ylabel("Normalized Loss", fontsize=fontsize)
    plt.legend(loc="upper right", fontsize=fontsize)
    plt.tight_layout()
    save_path = os.path.join(args['nniSaveRoot'], nni.get_experiment_id(), "trials", 
                nni.get_trial_id(), "train_val_loss.png")
    plt.savefig(save_path, dpi=300)
    #plt.show()

    loss_graph.clear()
    plt.close(loss_graph)

def train_classification(args, model, device, train_data_loader, optimizer, epoch, tr_loss_plot_array): #
    model.train()
    correct = 0
    total = 0
    
    criterion = nn.CrossEntropyLoss()
    for batch_idx, data in enumerate(train_data_loader):
        #model.train()
        #if batch_idx > 0: #Debugging: Only 1 iteration in training
        #    break
        #logger.info('epoch = {}, batch = {}'.format(epoch, batch_idx))
        inputs, class_labels, _ = data
        #logger.info('epoch = {}, batch = {}, labels = {}'.format(epoch, batch_idx, class_labels))
        #continue
        inputs, class_labels = inputs.to(device), class_labels.to(device)
        optimizer.zero_grad()
        output = model(inputs)
        #loss = F.nll_loss(output, class_labels)
        #if batch_idx == 0: (print labels and outputs)
        loss = criterion(output, class_labels)
        if torch.isnan(loss): #Avoiding: 'LogSoftmaxBackward0' returned nan values in its 0th output
            total += 1 #Avoiding dividing by 0
            logger.info('loss == nan... Hyperparameters are ')
            logger.info(args)
            logger.info('Breaking the loop')
            break
        
        loss.backward()
           
        #continue
        #Don't uncomment below. Clipping gradient is the right way, not clipping loss
        #loss = loss.clamp(min= (-1 * 1e-4)) 
        optimizer.step()
        
        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(class_labels.view_as(pred)).sum().item()
        total += class_labels.size(0)
        
        #if batch_idx % args['tr_log_interval'] == 0: #args['log_interval'] == 0:
        if batch_idx in args['tr_log_interval']:
            loss = loss.item()
            logger.info('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                    epoch, batch_idx, len(train_data_loader), #batch_idx* len(inputs)
                    100. * batch_idx / len(train_data_loader), loss))
            tr_loss_plot_array.append(round(loss, 4))
    
    accuracy = 100. * correct / total #len(train_data_loader)
    logger.info('Epoch done. Training Accuracy: {}/{} ({:.0f}%)'.format(
        correct, total, accuracy))
    return accuracy, tr_loss_plot_array #0, []#

def val_classification(args, model, device, val_data_loader, val_loss_plot_array): #
    model.eval()
    val_loss = 0
    correct = 0
    total = 0
    
    criterion = torch.nn.CrossEntropyLoss()
    with torch.no_grad():
        for batch_idx, data in enumerate(val_data_loader):
            inputs, class_labels, _ = data
            inputs, class_labels = inputs.to(device), class_labels.to(device)
            output = model(inputs)
            # sum up batch loss
            loss = criterion(output, class_labels).item() #, reduction='sum'
            val_loss += loss
            # get the index of the max log-probability
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(class_labels.view_as(pred)).sum().item()
            total += class_labels.size(0)
            
            #if batch_idx % args['tr_log_interval'] == 0: #args['log_interval'] == 0:
            if batch_idx in args['val_log_interval']:
                val_loss_plot_array.append(round(loss, 4))

    val_loss /= len(val_data_loader)

    accuracy = 100. * correct / total #len(val_data_loader)

    logger.info('Validataion set: Average loss: {:.4f}, Accuracy: {}/{} ({:.0f}%)\n'.format(
        val_loss, correct, total, accuracy)) #len(val_data_loader)

    return accuracy, val_loss, val_loss_plot_array

def stable_val_classification(args, model, device, stable_val_data_loader): #
    #Variables for confusion matrix
    model.eval()
    
    criterion = torch.nn.CrossEntropyLoss()
    with torch.no_grad():
        loss_array = []
        for batch_idx, data in enumerate(stable_val_data_loader):
            inputs_array, class_labels, _ = data
            #print(len(inputs_array), inputs_array[0].shape)
            #sys.exit()
            
            class_labels = class_labels.to(device)
            
            for inputs in inputs_array:
                inputs = inputs.to(device)
                output = model(inputs)
                
                #loss_array is a list of tensors
                #Need to convert to double to apply torch.mean()
                loss_array.append(criterion(output, class_labels).double()) #
                
    stable_loss = round(torch.mean(torch.stack(loss_array)).item(), 2)
    #print("loss_array", loss_array)
    #print("stable_loss", stable_loss)
    #sys.exit()
        
    logger.info("Stable Validation Loss = {}\n".format(stable_loss))
    
    return stable_loss

def classification_main(args = None, device = None, model = None, optimizer = None, 
                        train_data_loader = None, val_data_loader = None,
                        stable_val_data_loader = None):
    #Arrays for plotting the learning curves
    tr_loss_plot_array = []
    val_loss_plot_array = []
    
    #Array to find minimum validation loss of an individual trial
    val_loss_array = []
    val_accuracy_array = [] #Task of the outer loop is to maximize validation accuracy
    
    #Early stopper
    best_val_loss = 100
    early_stopper = []
    
    #Best epoch
    best_epoch = float('nan')
    
    for epoch in range(1, args['epochs'] + 1): #Yha: epochs start from 1 (NOT 0)
        if epoch % 5 == 0: #Print GPU utilization after every 5 epochs
            GPUtil.showUtilization() #all=True
        
        tr_acc, tr_loss_plot_array = train_classification(args, model, device, train_data_loader, 
                                                    optimizer, epoch, tr_loss_plot_array)
        
        #continue
        #print('main: 1 epoch training part done... sys.exit()')
        #sys.exit()
        logger.debug('{}, {}, {}, {}'.format(len(tr_loss_plot_array), 
                len(args['tr_log_interval']), len(val_loss_plot_array), 
                len(args['val_log_interval'])))
        
        val_acc, val_loss, val_loss_plot_array = val_classification(args, model, device,
                                                val_data_loader, val_loss_plot_array)
        val_loss = round(val_loss, 2)
        
        
        #print('best_val_acc', best_val_acc)
        # report intermediate result: After every epoch
        nni.report_intermediate_result(val_acc) #({'default': val_acc, 'tr_acc': xxx})
        logger.debug('validation accuracy %g', val_acc)
        logger.debug('Pipe send intermediate result done.')
        #print('main: 1 epoch done... sys.exit()')
        #sys.exit()
        
        #Early stopper
        if val_loss < best_val_loss:
            best_epoch = epoch
            early_stopper = []
            best_val_loss = val_loss
        #Stop if loss doesn't decrease from the last n-times
        else:
            early_stopper.append(val_loss)
            if len(early_stopper) >= args['early_stopper']:
                logger.info("Stopping training... The validation loss hasn't decreased for the last {} times".format(args['early_stopper']))
                logger.info('Early stop epoch = {}'.format(epoch))
                logger.debug("Minimum validation loss =", best_val_loss)
                logger.debug("Validation loss for the last {} times = {}".format(
                                                args['early_stopper'], early_stopper))
                break
        
        #When running nni expeiments (not standalones ones)
        if nni.get_experiment_id() != 'STANDALONE':
            #For the current run
            val_accuracy_array.append(val_acc)
            val_loss_array.append(val_loss)
            
            #Update global losses and save model
            best_losses(current_loss = val_loss, args = args, model = model, device = device,
                            stable_val_data_loader = stable_val_data_loader)
    
    if nni.get_experiment_id() != 'STANDALONE':
        best_val_acc = val_accuracy_array[val_loss_array.index(min(val_loss_array))]
        # report final result
        nni.report_final_result(best_val_acc) #val_acc) #
        logger.info("Best validation loss epoch = {}".format(best_epoch))
        logger.info('Best validation accuracy is {}'.format(round(best_val_acc, 2)))
        logger.debug('Send final result done.')
    
    #Plotting training and validation loss to check the quality of the saved best models
    #The best model will be used for testing & plotting confusion matrix (not in training)
    plot_loss_graph(args = args, tr_loss = tr_loss_plot_array, val_loss = val_loss_plot_array)
    

def r_squared(actual=[], predicted=[]):
    #print("r_squared", actual[:5], predicted[:5])
    correlation_matrix = np.corrcoef(actual, predicted)
    correlation_xy = correlation_matrix[0,1]
    r_squared = correlation_xy**2
    return round(r_squared, 3)

def train_regression(args, model, device, train_data_loader, optimizer, epoch, tr_loss_plot_array): #
    model.train()
    #print("I am in train_regression")
    #sys.exit()
    
    criterion = nn.MSELoss()
    for batch_idx, data in enumerate(train_data_loader):
        #continue #Uncomment to skip training
        #logger.info('epoch = {}, batch = {}'.format(epoch, batch_idx))
        inputs, reg_labels = data
        #logger.info('epoch = {}, batch = {}, labels = {}'.format(epoch, batch_idx, reg_labels))
        #sys.exit()
        #continue
        inputs, reg_labels = inputs.to(device), reg_labels.to(device)
        optimizer.zero_grad()
        output = model(inputs)
        #sys.exit()
        #print("output shape:", output.shape)
        output = output.view(output.shape[0],)
        #print(output[0], reg_labels[0])
        #sys.exit()
        
        loss = criterion(output, reg_labels)
        loss.backward()
           
        #continue
        optimizer.step()
        
        #if batch_idx % args['tr_log_interval'] == 0: #args['log_interval'] == 0:
        if batch_idx in args['tr_log_interval']:
            loss = loss.item()
            logger.info('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}\tSample labels = {:.4f}, Prediction = {:.4f}'.format(
            epoch, batch_idx, len(train_data_loader), 100. * batch_idx / len(train_data_loader), 
            loss, reg_labels[0], output[0]))
            tr_loss_plot_array.append(round(loss, 4))
    
    return tr_loss_plot_array #[] #

def val_regression(args, model, device, val_data_loader, val_loss_plot_array): #
    model.eval()
    val_loss = 0
    
    #Variables for r_squared
    reg_labels_array = []
    prediction_array = []

    criterion = nn.MSELoss()
    with torch.no_grad():
        for batch_idx, data in enumerate(val_data_loader):
            inputs, reg_labels = data
            #.tolist introduces precesion error... round(,4) can correct that
            reg_labels_array.append([round(item, 4) for item in reg_labels.tolist()])
            
            inputs, reg_labels = inputs.to(device), reg_labels.to(device)
            output = model(inputs)
            output = output.view(output.shape[0],)
            prediction_array.append([round(item, 4) for item in output.tolist()])
            
            # sum up batch loss
            loss = criterion(output, reg_labels).item() #, reduction='sum'
            val_loss += loss
            
            #if batch_idx % args['tr_log_interval'] == 0: #args['log_interval'] == 0:
            if batch_idx in args['val_log_interval']:
                val_loss_plot_array.append(round(loss, 4))

    val_loss /= len(val_data_loader)


    #Flattening reg_labels_array and prediction_array
    reg_labels_array = [item for sublist in reg_labels_array for item in sublist]
    prediction_array = [item for sublist in prediction_array for item in sublist]
    
    #print(len(reg_labels_array), )
    
    #print(type(prediction_array), len(prediction_array), prediction_array)
    #print(type(prediction_array[0]), prediction_array[0])
    
    val_r_square = r_squared(reg_labels_array, prediction_array)

    logger.info('Validataion set: Average loss: {:.4f}, r_squared: {:.3f}\n'.format(
        val_loss, val_r_square)) #len(val_data_loader)

    return val_r_square, val_loss, val_loss_plot_array

def stable_val_regression(args, model, device, stable_val_data_loader): #
    model.eval()
    
    criterion = torch.nn.MSELoss()
    with torch.no_grad():
        loss_array = []
        for batch_idx, data in enumerate(stable_val_data_loader):
            inputs_array, reg_labels = data
            #print(len(inputs_array), inputs_array[0].shape)
            #sys.exit()
            
            reg_labels = reg_labels.to(device)
            
            for inputs in inputs_array:
                inputs = inputs.to(device)
                output = model(inputs)
                output = output.view(output.shape[0],)
                
                #loss_array is a list of tensors
                #Need to convert to double to apply torch.mean()
                loss_array.append(criterion(output, reg_labels).double()) #
                
    stable_loss = round(torch.mean(torch.stack(loss_array)).item(), 2)
    #print("loss_array", loss_array)
    #print("stable_loss", stable_loss)
    #sys.exit()
        
    logger.info("Stable Validation Loss = {}\n".format(stable_loss))
    
    return stable_loss

def regression_main(args = None, device = None, model = None, optimizer = None, 
                    train_data_loader = None, val_data_loader = None,
                    stable_val_data_loader = None):
    #Arrays for plotting the learning curves
    tr_loss_plot_array = []
    val_loss_plot_array = []
    
    #Array to find minimum validation loss of an individual trial
    val_loss_array = []
    val_r_square_array = [] #Task of the outer loop is to maximize validation r-square
    
    #Early stopper
    best_val_loss = 100
    early_stopper = []
    
    #Best epoch
    best_epoch = float('nan')
    
    for epoch in range(1, args['epochs'] + 1): #Yha: epochs start from 1 (NOT 0)
        if epoch % 5 == 0: #Print GPU utilization after every 5 epochs
            GPUtil.showUtilization() #all=True
        
        tr_loss_plot_array = train_regression(args, model, device, train_data_loader, 
                                                    optimizer, epoch, tr_loss_plot_array)
        
        #continue
        #print('main: 1 epoch training part done... sys.exit()')
        #sys.exit()
        logger.debug('{}, {}, {}, {}'.format(len(tr_loss_plot_array), 
                len(args['tr_log_interval']), len(val_loss_plot_array), 
                len(args['val_log_interval'])))
        
        val_r_square, val_loss, val_loss_plot_array = val_regression(args, model, device,
                                                val_data_loader, val_loss_plot_array)
        val_loss = round(val_loss, 2)
        
        
        #print('best_val_acc', best_val_acc)
        # report intermediate result: After every epoch
        nni.report_intermediate_result(val_r_square) #({'default': val_r_square, 'tr_acc': xxx})
        logger.debug('validation r_square is {}'.format(val_r_square))
        logger.debug('Pipe send intermediate result done.')
        #print('main: 1 epoch done... sys.exit()')
        #sys.exit()
        
        #Early stopper
        if val_loss < best_val_loss:
            best_epoch = epoch
            early_stopper = []
            best_val_loss = val_loss
        #Stop if loss doesn't decrease from the last n-times
        else:
            early_stopper.append(val_loss)
            if len(early_stopper) >= args['early_stopper']:
                logger.info("Stopping training... The validation loss hasn't decreased for the last {} times".format(args['early_stopper']))
                logger.info('Early stop epoch = {}'.format(epoch))
                logger.debug("Minimum validation loss =", best_val_loss)
                logger.debug("Validation loss for the last {} times = {}".format(
                                                args['early_stopper'], early_stopper))
                break
        
        #When running nni expeiments (not standalones ones)
        if nni.get_experiment_id() != 'STANDALONE':
            val_r_square_array.append(val_r_square)
            val_loss_array.append(val_loss)
            
            #Update global losses and save model
            best_losses(current_loss = val_loss, args = args, model = model, device = device, 
                            stable_val_data_loader = stable_val_data_loader)
            
    if nni.get_experiment_id() != 'STANDALONE':
        best_r_square = val_r_square_array[val_loss_array.index(min(val_loss_array))]
        # report final result
        nni.report_final_result(best_r_square) #val_acc) #
        logger.info("Best validation loss epoch = {}".format(best_epoch))
        logger.info('Best validation r_square is {}'.format(round(best_r_square, 3)))
        logger.debug('Send final result done.')
    
    #Plotting training and validation loss to check the quality of the saved best models
    #The best model will be used for testing & plotting confusion matrix (not in training)
    plot_loss_graph(args = args, tr_loss = tr_loss_plot_array, val_loss = val_loss_plot_array)

def load_dataset(args = None):

    df_input = pd.read_excel(args['pandasRoot'])
    #print(df_input.head)
    #sys.exit(df_input['Split'].unique())
    
    #train_df = df_input.copy()
    #val_df = df_input.copy()
    
    #train_df = train_df[train_df['Split']=='Train']
    #val_df = val_df[val_df['Split']=='Valid']
    
    #print(len(train_df), len(val_df))
    #print(train_df.head)
    #print(val_df.head)
    #sys.exit()

    transform = tvt.Compose([tvt.RandomHorizontalFlip(), tvt.RandomVerticalFlip(),
                            tvt.RandomRotation(degrees=(-180, 180)), 
                            tvt.ToTensor(), tvt.Normalize((0.5), (0.5))]) #0.5
    #Removing RandomRotation for relatively less stochastic transform
    stable_transform = tvt.Compose([tvt.RandomHorizontalFlip(), tvt.RandomVerticalFlip(),
                            tvt.ToTensor(), tvt.Normalize((0.5), (0.5))]) #0.5

    train_dataset = Loader_V1(transform = transform, args = args, loop = "train", df = df_input)
    val_dataset = Loader_V1(transform = transform, args = args, loop = "validation", df = df_input) #Loader_V1
    #Entire image validation_dataloder
    stable_val_dataset = stable_dataloader.Loader_V1(transform = stable_transform, args = args,
                                loop = "validation", df = df_input)
    
    #print('Datasets look good... sys.exit()')
    #sys.exit()
    
    #shuffle=True, **kwargs
    train_data_loader = torch.utils.data.DataLoader(dataset = train_dataset, batch_size = args['batch_size'],
                                                            shuffle = True, num_workers = args['num_workers']) #0) #
    val_data_loader = torch.utils.data.DataLoader(dataset = val_dataset, batch_size = args['batch_size'], #1000
                                                      shuffle = True, num_workers = args['num_workers']) #0
    stable_val_data_loader = torch.utils.data.DataLoader(dataset = stable_val_dataset,
                                batch_size = args['batch_size'], shuffle = True,
                                num_workers = args['num_workers']) #0

    logger.debug('Datasets {}, {}'.format(len(train_dataset), len(val_dataset)))
    #print('Single op from loader V1', train_dataset[0][0].shape, train_dataset[0][1], train_dataset[0][2])
    logger.debug('Loaders', len(train_data_loader), len(val_data_loader))
    #print('Gere')
    #sys.exit()

    #Iterations to use for log
    args['tr_log_interval'] = [max(item) for item in np.array_split(
                        range(len(train_data_loader)), args['log_frequency'])]
    if len(val_data_loader) < args['log_frequency']:
        args['val_log_interval'] = [item for item in range(len(val_data_loader))]
    else:
        args['val_log_interval'] = [max(item) for item in np.array_split(
                        range(len(val_data_loader)), args['log_frequency'])]

    #args['tr_log_interval'] = len(train_data_loader)//args['log_frequency']
    #args['val_log_interval'] = len(val_data_loader)//args['log_frequency']

    return train_data_loader, val_data_loader, stable_val_data_loader

def copy_code(args = None):
    experiment_path = os.path.join(args['nniSaveRoot'], nni.get_experiment_id())
    code_path = os.path.join(experiment_path, 'code')
    
    if 'code' not in os.listdir(experiment_path):
            os.mkdir(code_path)
    
    #Copy code
    if os.path.basename(__file__) not in os.listdir(code_path):
        shutil.copy2(os.path.basename(__file__), code_path)
    if 'single_crop_dataloader.py' not in os.listdir(code_path):
        shutil.copy2(os.path.join('dataloaders', 'single_crop_dataloader.py'), code_path)
    #if 'ResNet_cifar.py' not in os.listdir(code_path):
    #    shutil.copy2(os.path.join('architectures', 'ResNet_cifar.py'), code_path)
    
def save_additional_parameters(args = None):
    #Saving hyperparameters to a dictionary for easy inference
    json_save_path = os.path.join(args['nniSaveRoot'], nni.get_experiment_id(), "trials", 
                nni.get_trial_id(), "additional_parameters.json")
    # Serializing json  
    with open(json_save_path, "w") as outfile:
        json.dump(args, outfile)

def main(args):
    seeding(seed=args['seed'])
    #print(args['train_set'])
    #print(args['validation_set'])
    #print(args['total_frames'])
    #sys.exit()
    
    #Copy code #Done after training so that each concurrent run doesn't ovelap while making this folder
    if nni.get_experiment_id() != 'STANDALONE':
        save_additional_parameters(args = args)

    logger.info('Current experiment directory: {}'.format(os.path.join(args['nniSaveRoot'], nni.get_experiment_id())))
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    train_data_loader, val_data_loader, stable_val_data_loader = load_dataset(args = args)
  
    #model = Net.Resnet(args = args, skip_connections = True, numLayers2Skip = 2).to(device) #Net
    model = ResNet(args, ResidualBlock, [args['ResNet_layers'], args['ResNet_layers'], 
                    args['ResNet_layers']]).to(device)
    optimizer = optim.SGD(model.parameters(), lr=args['lr'], momentum=args['momentum'])
    #optimizer = optim.AdamW(model.parameters(), lr=args['lr'])
    
    model_layers_list = list(dict(model.named_modules()).keys())
    #print("Total layers", len(model_layers_list))
    conv_layers_list = [item for item in model_layers_list if 'conv' in item]
    print(f'This architecture has {len(conv_layers_list)} convolution layers')
    print(f'Hence, {(len(conv_layers_list)-1)//2} residual blocks')
    
    #print("Came back from ResNet... sys.exit()")
    #sys.exit()
    
    if args['task'] == 'classification':
        print("Classification doesn't make sense... The rest of the code is outdated... sys.exit()")
        sys.exit()
        classification_main(args = args,  device = device, model = model, optimizer = optimizer, 
                        train_data_loader = train_data_loader, val_data_loader = val_data_loader,
                        stable_val_data_loader = stable_val_data_loader)
    elif args['task'] == 'regression':
        regression_main(args = args,  device = device, model = model, optimizer = optimizer, 
                        train_data_loader = train_data_loader, val_data_loader = val_data_loader,
                        stable_val_data_loader = stable_val_data_loader)
    #print("Came back from regression_main... sys.exit()")
    #sys.exit()
    
    
    #Copy code #Done after training so that each concurrent run doesn't ovelap while making this folder
    if nni.get_experiment_id() != 'STANDALONE':
        copy_code(args = args)
    
def get_params(): #Yha: The parameters & their default values are defined here directly                
    # Training settings
    parser = argparse.ArgumentParser(description='HW5 ResNet PD nni try')
    
	#Task
    task = 'regression' #Choices: classification, regression
    flows = ["No_Flow", "Couette_Flow", "Poiseuille_Flow", "Uniform_Flow"] #["S", "S_S", "DS_S", "L_S"] #["No_Flow_3D"] #
    
    segments=4
    win_size=1024
    
    train_set = [1] #, 2]
    val_set = [2] #3
    
    if task == 'classification':
        class_bins = 10
    else:
        class_bins = 0 
    
    parser.add_argument('--task', type=str, default=task, metavar='T',
                        help='Choices: classification, regression') 
    parser.add_argument('--class_bins', type=int, default=class_bins, metavar='CB',
                        help='How many classes in classification?')
    
    #Yha: metavar is an optional argument in help messages
    parser.add_argument('--batch_size', type=int, default=8, metavar='N', #32
                        help='input batch size for training (default: 32)')
    parser.add_argument('--lr', type=float, default=0.0001, metavar='LR',
                        help='learning rate (default: 0.0001)')
    #parser.add_argument('--drop_out', type=float, default=0.5, metavar='do',
    #                    help='drop out (default: 0.5)')
    parser.add_argument('--first_conv', type=int, default=5, metavar='fc',
                        help='first_conv (default: 5)')
    parser.add_argument('--ResNet_layers', type=int, default=2, metavar='rl',
                        help='ResNet_layers (default: 2)')
    
    #Fix these according to the experiment: The following would not be tuned
    parser.add_argument('--epochs', type=int, default=40, metavar='N', #20
                        help='number of epochs to train (default: 20)')
    parser.add_argument('--win_size', type=int, default=win_size, metavar='WS', #256
                        help='size of crop to take from the image')
    parser.add_argument('--segments', type=int, default=segments, metavar='SEG',
                        help='number of images to use from a video')
    parser.add_argument('--momentum', type=float, default=0.9, metavar='M',
                        help='SGD momentum (default: 0.5)')
    parser.add_argument('--num_workers', type=int, default=12, metavar='NW', #1 #4
                        help='number of workers')
    parser.add_argument('--early_stopper', type=int, default=5, metavar='ES',
                        help="Early stop a trial if validation loss doesn't decrease")
    parser.add_argument('--models_to_save', type=int, default=10, metavar='MS',  # 1 #4
                        help='models_to_save')
    
    #Dataset to use
    parser.add_argument('--train_set', default=['{}_{}'.format(item, item2) for item in
                        flows for item2 in train_set], help='train dataset')
    parser.add_argument('--validation_set', default=['{}_{}'.format(item, item2) for item in
                        flows for item2 in val_set], help='validation dataset') #["S4"] 

    #No need to change these arguments
    parser.add_argument('--seed', type=int, default=0, metavar='S',
                        help='random seed (default: 1)')
    parser.add_argument('--no_cuda', action='store_true', default=False,
                        help='disables CUDA training')
    parser.add_argument('--log_frequency', type=int, default=5, metavar='N',
                        help='how many times should train and validation loss should be logged per epoch')
    
    #Task and data paths: Change these if needed
    parser.add_argument('--pandasRoot', type=str, 
                        default="Batch_files/train_val_4flow.xlsx", #Temperature Dataset temp.xlsx", #
                        help='excel contaning the data folder names and folder metadata')
                        
    #Task and data paths: Change these if needed
    nniSaveRoot = "/scratch/gilbreth/psardana/nni_Brownian_Motion_Characterization/"
    parser.add_argument("--nniSaveRoot", type=str, default=nniSaveRoot, help="nni data save directory") 
    
    dataRoot = "/scratch/gilbreth/psardana/data/Brownian_Motion_Images" #/
    #dataRoot = "/depot/wereley/data/Brownian_Motion_Images" #/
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
        # get parameters form tuner
        tuner_params = nni.get_next_parameter()
        logger.debug(tuner_params)
        params = vars(merge_parameter(get_params(), tuner_params))
        #logger.info("params = {}".format(params))
        #nni.get_experiment_id(), nni.get_trial_id()
        #print(params)
        main(params) #Yha: params passed as args
    except Exception as exception:
        logger.exception(exception)
        raise
