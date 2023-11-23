import os
import math
import random
import itertools
import numpy as np
import pandas as pd
from PIL import Image
from numpy.random import randint

import torch
from torch.utils.data import DataLoader, Dataset

import sys
import time

#Set pandas display options
pd.options.mode.chained_assignment = None 
#pd.set_option('display.max_columns', None)

def seeding(seed:int = 0):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmarks = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    random.seed(seed)
    return None


class Loader_V1(Dataset):
    """
        Creates the dataloader

        functions:
            __init__ : Creates a dataframe containing frame folder paths, regression label and classification label
            _sample_indices : Produces training indices
            _get_test_infer_indices : Produces test or inference indices
            average_image : Returns the average image with a random crop
            __getitem__ : Returns the image, it's classification and regression label
            
        Returns:
            The image
            It's classification label
            It's regression label
    """
        
    def __init__(self, transform=None, args=None, loop="", df=None, start_frame = 0):
        """
            Args:
                transform : The augmentations that needs to be applied on the image
                args : All the args from the sh file are passed for less bulky implementation
                loop (str) : Select between train/validation/test
                df_input : The loaded input df
        """
        
        if args['task'] != "regression":
            print('Temperature dataloader is set for regression only... sys.exit()')
            sys.exit()
            #class_bins = args['class_bins']
        
        seeding(seed=args['seed'])
        
        self.transform = transform
        
        """print("printing args")
        for key, value in args.items():
            print(key, value)
        print()
        for item in (args['split']):
            print(int(item))
        prargs['split'][0]
        print("dataloader: Args printed... sys.exit()")"""
        #print(args['dataRoot'])
        #print(args.dataRoot)
        #sys.exit()
        
        #folder_name_list = list(input_json.keys()) #Extracting folder names

        #print(df['Folder Name'][0])
        #sys.exit()
        #print(len(df))
        
        #Filtering df based on simulation trials required
        if loop == "train":
            df = df[df['Trial'].isin(args['train_set'])]
            
        elif loop == "validation":
            df = df[df['Trial'].isin(args['validation_set'])]
            
        elif loop == "test":
            df = df[df['Trial'].isin(args['test_set'])]
            
            
        df['Folder Name'] = [os.path.join(args['dataRoot'], 'Temperature Dataset S1_S5', item) 
                                for item in df['Folder Name']]
        
        #print(len(df))
        #sys.exit()
        df = df.sample(frac=1, random_state=args['seed']).reset_index(drop=True) #Random shuffling
        #print("-------Determinism missing in dataloader init (Maybe in get_item as well: Need to think about it)--------")
        
        #print(df[:3])
        #print(df[-3:])
        #time.sleep(60000)
        #print(df.iloc[0]['filepath'], os.listdir(df.iloc[0]['filepath'])[0])
        #sys.exit()
        self.w, self.h = Image.open(os.path.join(df['Folder Name'][0], os.listdir(df['Folder Name'][0])[0])).convert('L').size
        #print(self.w, self.h)
        #sys.exit()
        #Converting useful variables to self
        self.df = df
        self.args = args
        self.loop = loop
        self.start_frame = start_frame
        #print("dataloader: Init done... sys.exit()")
        #sys.exit()

    def __len__(self):
        return len(self.df)

    def _sample_indices(self, offsets):
        """
        Produces training indices
        Selects n-frames in either temporal direction with a probability of 0.5
        """
        p = random.random()
        #print("# frames = {}, # Segments = {}, Max offset = {}".format(self.args['total_frames'], self.args['segments'], offsets))
        #print("Varifying randomness and reproducibility: Rand_1 = {}, Rand_2 = {}".format(randint(0, offsets), randint(0, offsets)))
        #sys.exit()
        #initial = 
        if p < 0.5: #Sample temporally forward
            return offsets + np.arange(0, self.args['segments'])
        else: #Sample temporally backwards
            return offsets + np.arange(0, self.args['segments'])[ : :-1]

    def _get_test_infer_indices(self, start_frame=0):
        """
        Produces test or inference indices
        Selects "n" temporally forward frames direction starting from a frame i
        """
        return np.arange(start_frame, (self.args['segments'] + start_frame)) #+ self.adder

    def four_parameter_dynamic_viscosity(self, t=273.15): #Document: Temperature_dependence_of_viscosity
        a = 1.856*(10**-11) #Units: mPa·s
        b = 4209 #Units: K
        c = 0.04527 #Units: K^-1
        d = -3.376*(10**-5) #Units: K^-2
        
        visc = a*math.exp((b/t)+c*t+d*(t**2)) #Units: mPa.S
        
        return visc

    def diffusion_coefficient(self, t=273.15, p_dia=400*(10**-9), visc=1.726):
        kb = 1.38064852*(10**-16)*(10**-4) #Boltzmann Constant, Units (almost cgs): m^2.g.s^-2.K^-1
        diff = kb*t/(3*math.pi*p_dia*visc)
        return diff
    
    def average_image(self, index):
        """
            Args:
                index (int): Used to identify the filepath from the pandas dataframe
            Returns:
                Average image with a random crop (crop -> average -> normalize to 255)
        """
        out_array = []
        #Cropping left locations without overlap
        left_crop_locations = [i*self.args['win_size'] for i in range(self.w//self.args['win_size'])]
        
        #Vertical crop locations based on window stride (it defines diffusion value)
        #Number of vertical steps = ((image height - window size)/window_stride) + 1 (for location = 0)
        top_crop_locations = [i*self.args['window_stride'] for i in range(((self.h-self.args['win_size'])//self.args['window_stride'])+1)]
        top_crop_locations = sorted(top_crop_locations)
        #The temperature value at any crop is defined by the temperature value at the middle of the crop
        middle_temperature_location = [item + self.args['win_size']//2 for item in top_crop_locations]
        max_temperature_location = [item + self.args['win_size'] for item in top_crop_locations]
        #print(middle_temperature_location)
        #print(max_temperature_location)
        #time.sleep(60000)
        
        temp_diff = self.df['t_max'][index] - self.df['t_min'][index]
        min_temperature = [self.df['t_min'][index] + temp_diff*item/self.h
                        for item in top_crop_locations]
        middle_temperature = [self.df['t_min'][index] + temp_diff*item/self.h
                        for item in middle_temperature_location]
        max_temperature = [self.df['t_min'][index] + temp_diff*item/self.h
                        for item in max_temperature_location]
        #print(middle_temperature)
        #print(max_temperature)
        #print(self.df['t_max'][index])
        #time.sleep(60000)
        
        min_viscosity = [self.four_parameter_dynamic_viscosity(t=item) for item in min_temperature]
        middle_viscosity = [self.four_parameter_dynamic_viscosity(t=item) for item in middle_temperature]
        max_viscosity = [self.four_parameter_dynamic_viscosity(t=item) for item in max_temperature]
        #print(middle_viscosity)
        #print(max_viscosity)
        #time.sleep(60000)
        
        min_diff_value = [self.diffusion_coefficient(t=item[0], p_dia=400*(10**-9), visc=item[1]) 
                        for item in zip(min_temperature, min_viscosity)]
        middle_diff_value = [self.diffusion_coefficient(t=item[0], p_dia=400*(10**-9), visc=item[1]) 
                        for item in zip(middle_temperature, middle_viscosity)]
        max_diff_value = [self.diffusion_coefficient(t=item[0], p_dia=400*(10**-9), visc=item[1]) 
                        for item in zip(max_temperature, max_viscosity)]
        #print(middle_diff_value)
        #print(max_diff_value)
        
        #print(len(top_crop_locations), top_crop_locations)
        #print(self.df.iloc[index]['t_min'], self.df.iloc[index]['t_max'])
        #time.sleep(60000)
        
        #For each height, use all the time frames forizontal locations to get the crops
        for top in top_crop_locations:
            top_array = []
            for t_loc in range(self.args['t_locations']): #1
                #Define the segment_indices for the current t_loc
                if self.loop == "train" or self.loop == "validation":  # Can move both forwad and backward in time
                    if t_loc == 0: #Define 1 starting frame at random
                        offsets = self.args['total_frames'] - max(self.args['segments'],
                                                                  self.args['t_locations'] * self.args['t_stride'])
                        offsets = randint(0, offsets)
                        #print(offsets)
                    else: #Rest of the starting frames are just offsetted by self.args['t_stride']
                        offsets += self.args['t_stride']
                    self.segment_indices = self._sample_indices(offsets)
                elif self.loop == "test":  # Can only move forward in time
                    self.segment_indices = self._get_test_infer_indices(start_frame=t_loc*self.args['t_stride'])

                #print(t_loc, self.segment_indices)
                #time.sleep(60000)
                #continue
                
                #Part 1: Entire Image
                #Dimensions are flipped in flipped in numpy and pil domains
                av_im = np.zeros((self.args['win_size'], self.h), np.float) #self.w #An empty array to save the averaged image
                #print("av_im.shape", av_im.shape)
                #out=Image.fromarray(av_im,mode="RGB")
                seg_len = len(self.segment_indices)
                #clock_it = time.perf_counter() #Can clock how much time the worker unit takes
                
                for segment in self.segment_indices:
                    f_path = self.df.iloc[index]['Folder Name']
                    
                    #print(os.path.join(f_path, os.listdir(f_path)[segment]))
                    im_open = Image.open(os.path.join(f_path, 'img_'+str(segment).zfill(4)+'.jpg')).convert('L') #os.listdir(f_path)[segment]
                    
                    #Crop the slice of the image to make the compute requierment during average less
                    im_open = im_open.crop((0, top, self.w, top+self.args['win_size']))
                    #print("--------------------- time taken = {}s---------------------".format(round(time.perf_counter() - clock_it), 2))
                    #print("1:", im_open.size, im_open.mode)
                    
                    #To crop it later, it will converted back into a pil image
                    imarr=np.array(im_open,dtype=np.float)
                    #print(av_im.shape, imarr.shape)
                    #temp_imarr=Image.fromarray(imarr, mode="L")
                    #print("2:", temp_imarr.size)
                    
                    #time.sleep(60000)#In order to add the image, np_array is needed
                    #print("2:", imarr.shape)
                    #imarr = imarr.reshape((imarr.size, -1))
                    
                    av_im=av_im+imarr/seg_len
                    #print("3:", av_im.shape)
                    #sys.exit()
                
                if np.max(av_im) == 0.0: #Avoiding dividing by 0
                    av_im += 1
                
                # Normalize and Round values in array and cast as 8-bit integer
                #print("max", np.max(av_im))
                av_im=av_im*255/np.max(av_im) #Normalize max value in the image to be 255
                av_im=np.array(np.round(av_im),dtype=np.uint8) #Rounding all the element of the matrix to intigers so that it can be saved as images
                #av_im=av_im.reshape(2048, -1)
                #print(av_im.shape)
                #Generate and save the entire image
                #out_full=Image.fromarray(av_im, mode="L")
                #out_full.save(os.path.join("Average_output_images", 'tmin'+str(str(self.df['t_min'][index]))
                #            +'_tmax'+str(str(self.df['t_max'][index]))+"_Segments"
                #            +str(self.args['segments'])+"_Start"+str(self.segment_indices[0].item())
                #            +"_top"+str(top)+"_t_loc"+str(t_loc)+".png"))#"""
                #time.sleep(60000)
                #continue
                
                #Part 2: Crops of the image
                #Converting the np_array back into a pil image
                av_im = Image.fromarray(av_im, mode='L')
                #print("\n"*5,"2:", av_im.size, av_im.mode)
                #av_im.save(os.path.join("Average_output_images", "0DiffCoef"+str(self.df.iloc[index]['diff_coef'])
                #            +"_Segments"+str(self.args['segments'])+"_Start"+str(self.segment_indices[0].item())+".png"))
            
                #Define the top left corner of the random crop
                #Some portion on the bottom and right can be left out of crop if image_width/window_size is not an intiger
                #Make crops keeping the height same
                for left in left_crop_locations:
                #print("First frame = {}, Left = {}".format(t_loc*self.args['t_stride'], left))
                #for left, top in itertools.product(left_crop_locations, top_crop_locations):
                    #print(left, top, left+self.args['win_size'], top+self.args['win_size'])
                    #print(left, top)
                    '''Be quite careful here
                    Crop in pil domain
                    pil and numpy have flipped axis'''
                    #crop_im = av_im.crop((left, top, left+self.args['win_size'], top+self.args['win_size'])) #Crop
                    crop_im = av_im.crop((left, 0, left+self.args['win_size'], self.args['win_size'])) #Crop
                    #Converting the pil image back into a np_array so that it can be converted to tensor easily
                    #It is easy because it requires minimum change in the __getitem__
                    crop_im = np.array(crop_im, dtype=np.uint8)
                    
                    # Generate and save the cropped images
                    #crop=Image.fromarray(crop_im, mode="L")
                    #crop.save(os.path.join("Average_output_images", 'tmin'+str(str(self.df['t_min'][index]))
                    #            +'_tmax'+str(str(self.df['t_max'][index]))+"_Segments"
                    #            +str(self.args['segments'])+"_Start"+str(self.segment_indices[0].item())
                    #            +"_left"+str(left)+"_top"+str(top)+".png"))
                    
                    #Apply transform to the crop and append to the list
                    crop_im = self.transform(crop_im)
                    top_array.append(crop_im)
                #sys.exit()
            
            #time.sleep(60000)
            #print('Number of crops', len(out_array))
            #sys.exit()
            #print('len(top_array)', len(top_array))
            out_array.append(top_array)
        #print('len(out_array)', len(out_array), len(out_array[0]))
        #time.sleep(60000)
        return out_array, min_diff_value, middle_diff_value, max_diff_value
        

    def __getitem__(self, index):
        #Sample indices
        if (self.args['t_locations']*self.args['t_stride'])+self.args['segments'] > self.args['total_frames']:
            print('t_locations or t_stride are too high.')
            print('Lower it so that (t_locations*t_stride)+segments can be lower than total_frames')
            return NaN, NaN, NaN

        if self.loop != "test":
            print('Temporature dataloader is only made for test dataset')
            print('sys.exit()')
            sys.exit()
        
        #print(args['t_locations']*self.args['t_stride'])
        
        #Array of cropped images
        image, min_diff_value, middle_diff_value, max_diff_value = self.average_image(index)
        #Multiplying by e12 as the NN was trained on this
        min_diff_value = [item*(10**12) for item in min_diff_value]
        middle_diff_value = [item*(10**12) for item in middle_diff_value]
        max_diff_value = [item*(10**12) for item in max_diff_value]
        
        #Saving t_max, t_min, and Trial for the datapoint (Useful in plotting)
        meta_data = (self.df['t_max'][index], self.df['t_min'][index], self.df['Trial'][index])
        #print(meta_data)
        
        #Applying transforms to each crop
        #image = [self.transform(crop) for crop in image] # Converted to CxHxW
        #print(len(image), len(image[0]), len(diff_value))
        #print(torch.tensor(diff_value)[0])
        #time.sleep(60000)
        #Returning both regression and classification labels
        #return image, torch.tensor(middle_diff_value), meta_data
        return image, torch.tensor(min_diff_value), torch.tensor(middle_diff_value), torch.tensor(max_diff_value), meta_data
