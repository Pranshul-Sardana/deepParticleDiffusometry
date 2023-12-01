import warnings
warnings.filterwarnings("ignore")
#with warnings.catch_warnings():
#    warnings.simplefilter(action='ignore', category=FutureWarning)

import os
import sys
import math
import itertools
import numpy as np
import pandas as pd

import trackpy as tp
from openpiv import tools, pyprocess

from scipy.signal import correlate #, correlate2d

import matplotlib.pyplot as plt

tp.quiet(suppress=True)


def OslenAdrianDataFrameParfor(imageRoot="", flow="", flowPar=0, diffusionFolder="", frames2use=101, 
                        winsize=32, featureSize=5, magnification=40, framesPerSecond=15,
                        micronsPerPixel=0.3):
    
    imagePairs = frames2use - 1
    dt = 1/framesPerSecond
    
    imageNameList = [item for item in os.listdir(os.path.join(imageRoot, flow, diffusionFolder))
                    if item.endswith(".jpg")]
    imageNameList = sorted(imageNameList)
    
    dfCrop = pd.DataFrame()
    fistFrameList = []
    leftLocationList = []
    topLocationList = []
    cropDiffusionList = []
    particleCountList = []
    folderList = []
    trialList = []
    flowParList = []
    for index in range(imagePairs):
        #print("Pairs done = {}".format(index))
        im1 = tools.imread(os.path.join(imageRoot, flow, diffusionFolder, 
                                        imageNameList[index])) #index
        im2 = tools.imread(os.path.join(imageRoot, flow, diffusionFolder, 
                                        imageNameList[index+1])) #index+1
        
        width, height = im1.shape
        #print(width, height)
        left_crop_locations = [i*winsize for i in range(width//winsize)]
        top_crop_locations = [i*winsize for i in range(height//winsize)]


        #os.environ['MKL_NUM_THREADS'] = '1'
        
        for left, top in itertools.product(left_crop_locations, top_crop_locations):
            #print(left, top)
            im1_crop = im1[left:left+winsize, top:top+winsize]
            im2_crop = im2[left:left+winsize, top:top+winsize]
            #print("im1_crop.shape", im1_crop.shape)
            #print("im2_crop.shape", im2_crop.shape)
            
            #auto correlation
            #autoCorr = pyprocess.correlate_windows(im1_crop, im1_crop)
            autoCorr = correlate(im1_crop - im1_crop.mean(), im1_crop - im1_crop.mean(), 
                                  mode='same', method="fft")
            #print("autoCorr.shape", autoCorr.shape)
            
            #cross correlation
            #crossCorr = pyprocess.correlate_windows(im1_crop, im2_crop)
            crossCorr = correlate(im1_crop - im1_crop.mean(), im2_crop - im2_crop.mean(), 
                                  mode='same', method="fft")
            #print("crossCorr.shape", crossCorr.shape)
            
            return (left, top)
            
            """autoCorrPeak = pyprocess.find_first_peak(autoCorr)
            crossCorrPeak = pyprocess.find_first_peak(crossCorr)

            #Heat maps
            #plt.imshow(autoCorr, cmap='hot', interpolation='nearest')
            #plt.show()
            #plt.imshow(crossCorr, cmap='hot', interpolation='nearest')
            #plt.show()
            
            #3D mesh plots
            #print("autoCorr")
            #wireMeshCorrelation(autoCorr)
            #print("crossCorr")
            #wireMeshCorrelation(crossCorr)
            #bbb
            
            if autoCorrPeak[1] != 0 and crossCorrPeak[1] != 0: #If correlation plots are not flat
                autoCorrwidth = findWidth(autoCorr, autoCorrPeak) #, multiplier=5, debug=True
                crossCorrwidth = findWidth(crossCorr, crossCorrPeak) #, multiplier=1
                #print("ac width = {}, cc width = {}".format(autoCorrwidth, crossCorrwidth))
                #bbbb
                
                if autoCorrwidth < crossCorrwidth: #Only apply if crossCorrwidth is more

                    OslenAdrin_D = (crossCorrwidth**2 - autoCorrwidth**2
                                              )/(16*(magnification**2)*dt)
                    
                    im1Particles = tp.batch(im1_crop, featureSize, processes=0, invert=False)
                    
                    #Appending the values
                    cropDiffusionList.append(OslenAdrin_D)
                    folderList.append(diffusionFolder)
                    trialList.append(flow)
                    flowParList.append(flowPar)
                    fistFrameList.append(index)
                    leftLocationList.append(left)
                    topLocationList.append(top)
                    particleCountList.append(len(im1Particles))"""

        #print(diffusionCoefficientList)
        #print(sum(diffusionCoefficientList)/len(diffusionCoefficientList))
    dfCrop["Trial"] = trialList
    dfCrop["Flow_par"] = flowParList
    dfCrop["Folder"] = folderList
    dfCrop["True Diffusion Coefficient"] = [float(item.split("_")[2][1:]) 
                                            for item in dfCrop["Folder"]]
    dfCrop["First Frame Number"] = fistFrameList
    dfCrop["Left Pixels"] = leftLocationList
    dfCrop["Top Pixels"] = topLocationList
    dfCrop["Particles Detected"] = particleCountList
    #In pixels^2/second
    #dfCrop["Predicted Diffusion Coefficient"] = cropDiffusionList
    #In microns^2/second
    dfCrop["Predicted Diffusion Coefficient"] = [item*framesPerSecond/(micronsPerPixel**2)
                                                for item in cropDiffusionList]
    
    #with pd.option_context('display.max_rows', None, 'display.max_columns', None):
    #    display(dfCrop[:20])
    #a
    return dfCrop
    #return sum(cropDiffusionList)/len(cropDiffusionList)


def OslenAdrianDataFrame(imageRoot="", flow="", flowPar=0, diffusionFolder="", frames2use=101, 
                        winsize=32, featureSize=5, magnification=40, framesPerSecond=15,
                        micronsPerPixel=0.3):
    
    imagePairs = frames2use - 1
    dt = 1/framesPerSecond
    
    imageNameList = sorted(os.listdir(os.path.join(imageRoot, flow, diffusionFolder)))
    
    dfCrop = pd.DataFrame()
    fistFrameList = []
    leftLocationList = []
    topLocationList = []
    cropDiffusionList = []
    particleCountList = []
    folderList = []
    trialList = []
    flowParList = []
    for index in range(imagePairs):
        #print("Pairs done = {}".format(index))
        im1 = tools.imread(os.path.join(imageRoot, flow, diffusionFolder, 
                                        imageNameList[index])) #index
        im2 = tools.imread(os.path.join(imageRoot, flow, diffusionFolder, 
                                        imageNameList[index+1])) #index+1
        
        width, height = im1.shape
        #print(width, height)
        left_crop_locations = [i*winsize for i in range(width//winsize)]
        top_crop_locations = [i*winsize for i in range(height//winsize)]
        for left, top in itertools.product(left_crop_locations, top_crop_locations):
            #print(left, top)
            im1_crop = im1[left:left+winsize, top:top+winsize]
            im2_crop = im2[left:left+winsize, top:top+winsize]
            #print("im1_crop.shape", im1_crop.shape)
            #print("im2_crop.shape", im2_crop.shape)
            
            #auto correlation
            #autoCorr = pyprocess.correlate_windows(im1_crop, im1_crop)
            autoCorr = correlate(im1_crop - im1_crop.mean(), im1_crop - im1_crop.mean(), 
                                  mode='same', method="fft")
            #print("autoCorr.shape", autoCorr.shape)
            
            #cross correlation
            #crossCorr = pyprocess.correlate_windows(im1_crop, im2_crop)
            crossCorr = correlate(im1_crop - im1_crop.mean(), im2_crop - im2_crop.mean(), 
                                  mode='same', method="fft")
            #print("crossCorr.shape", crossCorr.shape)
            
            autoCorrPeak = pyprocess.find_first_peak(autoCorr)
            crossCorrPeak = pyprocess.find_first_peak(crossCorr)

            #Heat maps
            #plt.imshow(autoCorr, cmap='hot', interpolation='nearest')
            #plt.show()
            #plt.imshow(crossCorr, cmap='hot', interpolation='nearest')
            #plt.show()
            
            #3D mesh plots
            #print("autoCorr")
            #wireMeshCorrelation(autoCorr)
            #print("crossCorr")
            #wireMeshCorrelation(crossCorr)
            #bbb
            
            if autoCorrPeak[1] != 0 and crossCorrPeak[1] != 0: #If correlation plots are not flat
                autoCorrwidth = findWidth(autoCorr, autoCorrPeak) #, multiplier=5, debug=True
                crossCorrwidth = findWidth(crossCorr, crossCorrPeak) #, multiplier=1
                #print("ac width = {}, cc width = {}".format(autoCorrwidth, crossCorrwidth))
                #bbbb
                
                if autoCorrwidth < crossCorrwidth: #Only apply if crossCorrwidth is more

                    OslenAdrin_D = (crossCorrwidth**2 - autoCorrwidth**2
                                              )/(16*(magnification**2)*dt)
                    
                    im1Particles = tp.locate(im1_crop, featureSize, invert=False)
                    
                    #Appending the values
                    cropDiffusionList.append(OslenAdrin_D)
                    folderList.append(diffusionFolder)
                    trialList.append(flow)
                    flowParList.append(flowPar)
                    fistFrameList.append(index)
                    leftLocationList.append(left)
                    topLocationList.append(top)
                    particleCountList.append(len(im1Particles))

        #print(diffusionCoefficientList)
        #print(sum(diffusionCoefficientList)/len(diffusionCoefficientList))
    dfCrop["Trial"] = trialList
    dfCrop["Flow_par"] = flowParList
    dfCrop["Folder"] = folderList
    dfCrop["True Diffusion Coefficient"] = [float(item.split("_")[2][1:]) 
                                            for item in dfCrop["Folder"]]
    dfCrop["First Frame Number"] = fistFrameList
    dfCrop["Left Pixels"] = leftLocationList
    dfCrop["Top Pixels"] = topLocationList
    dfCrop["Particles Detected"] = particleCountList
    #In pixels^2/second
    #dfCrop["Predicted Diffusion Coefficient"] = cropDiffusionList
    #In microns^2/second
    dfCrop["Predicted Diffusion Coefficient"] = [item*framesPerSecond/(micronsPerPixel**2)
                                                for item in cropDiffusionList]
    
    #with pd.option_context('display.max_rows', None, 'display.max_columns', None):
    #    display(dfCrop[:20])
    #a
    return dfCrop
    #return sum(cropDiffusionList)/len(cropDiffusionList)

def findWidth(corr=None, peak=None, multiplier=1000, debug=False):
    #print("peak", peak)
    #print("peak2", peak[0][0], peak[0][1])
    Corr1 = corr[peak[0][0], :]#
    #print(Corr1.shape)
    
    #print(len(Corr1))
    Corr1Width = extrapolateAndWidth(Corr1, multiplier) #multiplier, debug=True
    if debug:
        print(Corr1Width)
        plt.plot(Corr1)
        plt.show()
    
    Corr2 = corr[:, peak[0][1]]#
    Corr2Width = extrapolateAndWidth(Corr2, multiplier)
    if debug:
        print(Corr2Width)
        plt.plot(Corr2)
        plt.show()
    
    average_width = (Corr1Width+Corr2Width)/2
    #print(average_width, Corr1Width, Corr2Width)
    #abc

    return round(average_width, int(math.log10(multiplier)))
    
def extrapolateAndWidth(array=None, multiplier=1000, widthThreshold=math.e, debug=False):
    #Piecewise linear interpolation: https://docs.scipy.org/doc/scipy/tutorial/interpolate/1D.html
    #new length = ((previous length - 1)*multiplier)+1 
    #print("array", len(array))
    
    xnew = np.linspace(0, len(array)-1, num=((len(array)-1)*multiplier)+1)
    if debug:
        print("Current function extrapolateAndWidth")
        print("xnew", len(xnew), min(xnew), max(xnew), xnew[:5])
    xprev = np.linspace(0, len(array)-1, num=len(array))
    if debug:
        print("xprev", len(xprev), xprev)
        print(len(array))
    ynew = np.interp(xnew, xprev, array)
    #print(ynew.shape, ynew.max(), ynew.min())
    #print(array.shape, array.max(), array.min(), array[1])
    #aaaaaa
    
    #temp = np.where(ynew>array[1]/widthThreshold) #, autoCorr1D
    temp = np.where(ynew>array.max()/widthThreshold) #, autoCorr1D
    #print("temp[0]", temp[0])
    #print("multiplier", multiplier)
    temp = [item/multiplier for item in temp][0]
    #print("temp[0] 2", temp)
    
    if debug:
        print("temp", temp)
    
    #print("1", width, max(temp), min(temp))
    width = max(temp) - min(temp)
    #print("width = {}, max(temp)  = {}, min(temp)  = {} ".format(width, max(temp), min(temp)))
      
    return width #round(width, int(math.log10(multiplier)))

def wireMeshCorrelation(corr = None):
    ax1 = np.arange(corr.shape[0])
    ax2 = np.arange(corr.shape[1])
    ax1, ax2 = np.meshgrid(ax1, ax2)
    
    fig = plt.figure(figsize=(8,8))
    ax = fig.add_subplot(111, projection='3d')
    plt.title("Wire mesh Correlation") 
    ax.plot_surface(ax1, ax2, corr)
    plt.show()
    
    return None

def peakChecking(corr, peaks1_i, peaks1_j):
    # peak checking
    mask_width = 1
    invalid = list(np.where(peaks1_i < mask_width)[0])
    invalid += list(np.where(peaks1_i > corr.shape[1] - mask_width - 1)[0])
    invalid += list(np.where(peaks1_j < mask_width - 0)[0])
    invalid += list(np.where(peaks1_j > corr.shape[2] - mask_width - 1)[0])
    peaks1_i[invalid] = corr.shape[1] // 2 # temp. so no errors would be produced
    peaks1_j[invalid] = corr.shape[2] // 2
    
    #print(f"Found {len(invalid)} bad peak(s)")
    if len(invalid) == corr.shape[0]: # in case something goes horribly wrong 
        return np.zeros((np.size(corr, 0), 2))*np.nan
    
    return peaks1_i, peaks1_j

def r_squared(actual=[], predicted=[]):
    #print("r_squared", actual[:5], predicted[:5])
    correlation_matrix = np.corrcoef(actual, predicted)
    correlation_xy = correlation_matrix[0,1]
    r_squared = correlation_xy**2
    
    return round(r_squared, 3)


def meanSquareError(actual=[], predicted=[]):
    return np.square(np.subtract(actual, predicted)).mean()


