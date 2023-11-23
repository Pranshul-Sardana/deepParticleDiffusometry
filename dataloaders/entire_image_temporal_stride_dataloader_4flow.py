import os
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
        
    def __init__(self, transform=None, args=None, loop="", input_json=None, start_frame = 0):
        """
            Args:
                transform : The augmentations that needs to be applied on the image
                args : All the args from the sh file are passed for less bulky implementation
                loop (str) : Select between train/validation/test
                input_json : The loaded input json
        """
        
        seeding(seed=args['seed'])
        
        self.transform = transform
        filepath = []
        diff_coef_array = []
        flow_type = []
        
        """print("printing args")
        for key, value in args.items():
            print(key, value)
        print()
        for item in (args['split']):
            print(int(item))
        prargs['split'][0]
        print("dataloader: Args printed... sys.exit()")"""
        #print(len(input_json))
        #print(list(input_json)[0])
        #sys.exit()
        
        folder_name_list = list(input_json.keys()) #Extracting folder names

        for item in folder_name_list: #Using folder names to get Diff_Coef
            if loop == "train":
                if input_json[item]['Trial'] in args['train_set']:
                    filepath.append(os.path.join(args['dataRoot'], input_json[item]['Trial'], item))
                    diff_coef_array.append(float(input_json[item]['Diff_Coef']))
                    flow_type.append(input_json[item]['Trial'])

            elif loop == "validation":
                if input_json[item]['Trial'] in args['validation_set']: #Only defined in inference
                    filepath.append(os.path.join(args['dataRoot'], input_json[item]['Trial'], item))
                    diff_coef_array.append(float(input_json[item]['Diff_Coef']))
                    flow_type.append(input_json[item]['Trial'])

            elif loop == "test":
                if input_json[item]['Trial'] in args['test_set']: #Only defined in inference
                    #print(item, input_json[item]['Trial'])
                    filepath.append(os.path.join(args['dataRoot'], input_json[item]['Trial'], item))
                    diff_coef_array.append(float(input_json[item]['Diff_Coef']))
                    flow_type.append(input_json[item]['Trial'])
                    
        #print(len(flow_type))
        #print(filepath[:3])
        #print(diff_coef_array[:3])
        #print(flow_type[:3])
        #sys.exit()
        df = pd.DataFrame(data={'diff_coef': diff_coef_array, 'filepath': filepath,  
                        'flow_type': flow_type},)
        df = df.sort_values(by=['diff_coef']).reset_index(drop=True)

        if args['task'] == "classification":
            class_bins = args['class_bins']
        elif args['task'] == "regression":
            class_bins = 1
            
        #Creating classification labels
        labels_per_class = len(df)//class_bins
        #labels = torch.zeros(0, dtype=torch.uint8)
        labels = []
        temp = labels_per_class
        diff_coef_thresh = df.iloc[labels_per_class-1]['diff_coef'] #Defining the thresold regression to particular class point
        val = 0
        for i in range(len(df)):
            if df.iloc[i]['diff_coef'] > diff_coef_thresh:
                temp += labels_per_class
                diff_coef_thresh = df.iloc[temp]['diff_coef'] #Updating the threshold value
                #print(val, temp)
                #print("Increasing val at", i, df.iloc[i]['diff_coef'], diff_coef_thresh)
                val += 1 #label = label + 1
                
            #labels = torch.cat((labels, val*torch.ones([1,], dtype=torch.int8)), 0)
            labels.append(val) #Appening the class label
        
        #print(labels)
        df['label'] = labels
        #print(df[:3])
        #print(df['filepath'].to_list()[:3])
        #sys.exit()
        #print(df[-3:])
        #print("\n\n")
        #df.to_excel('temp.xlsx')
        df = df.sample(frac=1, random_state=args['seed']).reset_index(drop=True) #Random shuffling
        #print("-------Determinism missing in dataloader init (Maybe in get_item as well: Need to think about it)--------")
        
        #print(df[:3])
        #df.to_excel('temp1.xlsx')
        #print(df[-3:])
        #print(df['filepath'].to_list()[:3])
        #print(df['flow_type'].to_list()[:3])
        #print(df.iloc[0]['filepath'], os.listdir(df.iloc[0]['filepath'])[0])
        #sys.exit()
        self.w, self.h = Image.open(os.path.join(df.iloc[0]['filepath'], os.listdir(df.iloc[0]['filepath'])[0])).convert('L').size
        #print(self.w, self.h)
        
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


    def average_image(self, index):
        """
            Args:
                index (int): Used to identify the filepath from the pandas dataframe
            Returns:
                Average image with a random crop (crop -> average -> normalize to 255)
        """
        out_array = []
        for t_loc in range(self.args['t_locations']):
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
            av_im = np.zeros((self.w, self.h), np.float) #An empty array to save the averaged image
            #print("av_im.shape", av_im.shape)
            #out=Image.fromarray(av_im,mode="RGB")
            seg_len = len(self.segment_indices)
            clock_it = time.perf_counter() #Can clock how much time the worker unit takes
        
            for segment in self.segment_indices:
                f_path = self.df.iloc[index]['filepath']
                
                #print(os.path.join(f_path, os.listdir(f_path)[segment]))
                im_open = Image.open(os.path.join(f_path, 'img_'+str(segment).zfill(4)+'.jpg')).convert('L') #os.listdir(f_path)[segment]
                
                #print("--------------------- time taken = {}s---------------------".format(round(time.perf_counter() - clock_it), 2))
                #print("1:", im_open.size, im_open.mode)
                
                #In order to add the image, np_array is needed
                #To crop it later, it will converted back into a pil image
                imarr=np.array(im_open,dtype=np.float)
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
            
            #Generate and save the entire image
            #out_full=Image.fromarray(av_im, mode="L")
            """out_full.save(os.path.join("Average_output_images", "DiffCoef"+str(self.df.iloc[index]['diff_coef'])
                        +"_Segments"+str(self.args['segments'])+"_Start"+str(self.segment_indices[0].item())
                        +"_t_loc"+str(t_loc)+".png"))"""
            
            #Part 2: Crops of the image
            #Converting the np_array back into a pil image
            av_im = Image.fromarray(av_im, mode='L')
            #print("\n"*5,"2:", av_im.size, av_im.mode)
            #av_im.save(os.path.join("Average_output_images", "0DiffCoef"+str(self.df.iloc[index]['diff_coef'])
            #            +"_Segments"+str(self.args['segments'])+"_Start"+str(self.segment_indices[0].item())+".png"))
        
            #Define the top left corner of the random crop
            #Some portion on the bottom and right can be left out of crop if image_width/window_size is not an intiger
            left_crop_locations = [i*self.args['win_size'] for i in range(self.w//self.args['win_size'])]
            top_crop_locations = [i*self.args['win_size'] for i in range(self.h//self.args['win_size'])]
            for left, top in itertools.product(left_crop_locations, top_crop_locations):
                #print(left, top, left+self.args['win_size'], top+self.args['win_size'])
                #print(left, top)
                crop_im = av_im.crop((left, top, left+self.args['win_size'], top+self.args['win_size'])) #Crop
                #Converting the pil image back into a np_array so that it can be converted to tensor easily
                #It is easy because it requires minimum change in the __getitem__
                crop_im = np.array(crop_im, dtype=np.uint8)
                out_array.append(crop_im)
                
                # Generate and save the cropped images
                #crop=Image.fromarray(crop_im, mode="L")
                #crop.save(os.path.join("Average_output_images", "DiffCoef"+str(self.df.iloc[index]['diff_coef'])+"_Segments"
                #        +str(self.args['segments'])+"_Start"+str(self.segment_indices[0].item())+"_left"+str(left)+"_top"+str(top)+".png"))
                #sys.exit()
        
        #time.sleep(60000)
        #print('Number of crops', len(out_array))
        #sys.exit()
        return out_array
        

    def __getitem__(self, index):
        #Sample indices
        if (self.args['t_locations']*self.args['t_stride'])+self.args['segments'] > self.args['total_frames']:
            print('t_locations or t_stride are too high.')
            print('Lower it so that (t_locations*t_stride)+segments can be lower than total_frames')
            return NaN, NaN, NaN

        #if self.loop != "test":
        #    print('Temporal dataloader is only made for test dataset')
        #    print('sys.exit()')
        #    sys.exit()
        
        #Array of cropped images
        image = self.average_image(index)
        #print(len(image))
        #print(torch.tensor(self.df.iloc[index]['diff_coef'], dtype=torch.float32), self.df.iloc[index]['flow_type'])
        #time.sleep(60000)
        #Applying transforms to each crop
        image = [self.transform(crop) for crop in image]  # Converted to CxHxW
        
        #Returning both regression and classification labels
        return (image, torch.tensor(self.df.iloc[index]['label']), torch.tensor(self.df.iloc[index]['diff_coef'], dtype=torch.float32), 
                self.df.iloc[index]['flow_type'])
