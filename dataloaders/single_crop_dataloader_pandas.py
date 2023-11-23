import os
import random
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
        
    def __init__(self, transform=None, args=None, loop="", df=None, start_frame=0):
        """
            Args:
                transform : The augmentations that needs to be applied on the image
                args : All the args from the sh file are passed for less bulky implementation
                loop (str) : Select between train/validation/test
                input_json : The loaded input json
        """
        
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
        #print(df.head)
        #sys.exit()
        
        #folder_name_list = list(input_json.keys()) #Extracting folder names

        #Filtering df based on simulation trials required
        if loop == "train":
            df = df[df['Trial'].isin(args['train_set'])].reset_index(drop=True)
        elif loop == "validation":
            df = df[df['Trial'].isin(args['validation_set'])].reset_index(drop=True)
        elif loop == "test":
            df = df[df['Trial'].isin(args['test_set'])].reset_index(drop=True)
        else:
            print("Please select the loop as train, validation, or test... sys.exit()")
            sys.exit()

        #print(args['dataRoot'], df.iloc[6]['Trial'], df.iloc[6]['Folder'])

        df['filepath'] = [os.path.join(args['dataRoot'], df.iloc[item]['Trial'], df.iloc[item]['Folder']) #Folder Name
                                for item in df.index]
        #print(df.iloc[6]['Folder'])
        #print(args['train_set'])
        #print(len(df))
        #print(df.head)
        #print('sys.exit() in dataloader')
        #sys.exit()

        df = df.sample(frac=1, random_state=args['seed']).reset_index(drop=True) #Random shuffling
        #print("-------Determinism missing in dataloader init (Maybe in get_item as well: Need to think about it)--------")

        #print(df.head)
        #print('sys.exit() in dataloader')
        #sys.exit()

        #print(df[:3])
        #print(df[-3:])
        
        #print(df.iloc[0]['filepath']) #, os.listdir(df.iloc[0]['filepath'])[0])
        #print(os.listdir(df.iloc[0]['filepath'])[0])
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

    def _sample_indices(self):
        """
        Produces training indices
        Selects n-frames in either temporal direction with a probability of 0.5
        """
        p = random.random()
        offsets = self.args['total_frames'] - self.args['segments']
        #print("# frames = {}, # Segments = {}, Max offset = {}".format(self.args['total_frames'], self.args['segments'], offsets))
        #print("Varifying randomness and reproducibility: Rand_1 = {}, Rand_2 = {}".format(randint(0, offsets), randint(0, offsets)))
        #sys.exit()
        #initial = 
        if p < 0.5: #Sample temporally forward
            return randint(0, offsets) + np.arange(0, self.args['segments'])
        else: #Sample temporally backwards
            return randint(0, offsets) + np.arange(0, self.args['segments'])[::-1]

    def _get_test_infer_indices(self, start_frame=0):
        """
        Produces test or inference indices
        Selects "n" temporally forward frames direction starting from a frame i
        """
        return np.arange(start_frame, self.args['segments']+start_frame) #+ self.adder


    def average_image(self, index):
        """
            Args:
                index (int): Used to identify the filepath from the pandas dataframe
            Returns:
                Average image with a random crop (crop -> average -> normalize to 255)
        """
        av_im = np.zeros((self.args['win_size'], self.args['win_size']), np.float) #An empty array to save the averaged image
        #print("av_im.shape", av_im.shape)
        #out=Image.fromarray(av_im,mode="RGB")
        seg_len = len(self.segment_indices)
        clock_it = time.perf_counter() #Can clock how much time the worker unit takes
        #Define the top left corner of the random crop
        left = random.randint(0,self.w-self.args['win_size'])
        top = random.randint(0,self.h-self.args['win_size'])
        
        for segment in self.segment_indices:
            f_path = self.df.iloc[index]['filepath']
            #print("--------------------- time taken = {}s---------------------".format(round(time.perf_counter() - clock_it), 2))
            #print(left, top, left+self.args['win_size'], top+self.args['win_size'])
            #print(os.path.join(self.df.iloc[index]['filepath'], os.listdir(self.df.iloc[index]['filepath'])[segment]))
            im_open = Image.open(os.path.join(f_path, 'img_'+str(segment).zfill(4)+'.jpg')).convert('L') #os.listdir(f_path)[segment]
            im_open = im_open.crop((left, top, left+self.args['win_size'], top+self.args['win_size'])) #Crop
            #print("1:", im_open.size, im_open.mode)
            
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
        
        # Generate, save and preview final image
        out=Image.fromarray(av_im, mode="L")
        #out.save(os.path.join("Average_output_images", "DiffCoef"+str(self.df.iloc[index]['Diff_Coef'])+"_Segments"
        #        +str(self.args['segments'])+"_Start"+str(self.segment_indices[0].item())+"_left"+str(left)+"_top"+str(top)+".png"))
        #sys.exit()
        
        return out
        

    def __getitem__(self, index):
        #Sample indices
        if self.loop == "train" or self.loop == "validation": #Can move both forwad and backward in time
            self.segment_indices = self._sample_indices()
        elif self.loop == "test": #Can only move forward in time
            self.segment_indices = self._get_test_infer_indices(start_frame=self.start_frame)
        #print("Index = {}, indices = {}".format(index, self.segment_indices))
        #sys.exit()
        
        #Create average image
        image = self.average_image(index)
        image = self.transform(image)  # Converted to CxHxW
        
        #Returning regression labels
        return image, torch.tensor(self.df.iloc[index]['Diff_Coef'], dtype=torch.float32)
