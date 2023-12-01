import warnings
warnings.filterwarnings("ignore")
#with warnings.catch_warnings():
#    warnings.simplefilter(action='ignore', category=FutureWarning)

    
import os
import sys
import numpy as np
import pandas as pd
pd.reset_option('all')

import pims
import trackpy as tp

tp.quiet(suppress=True)



#Do it only if the input image is RGB
@pims.pipeline
def gray(image):
    return image[:, :, 1]


def detection(frames=None, dfTrue=None, featureSize=3, pixelAccuracy = 2, displayPd=False):
    if featureSize%2 == 0: #if remainder is 0, then it is an even number
        print("Feature size = {} is not an odd number... sys.exit()".format(featureSize))
        sys.exit()
    
    dfLabel = dfTrue.copy()
    totalParticles = len(dfLabel)
    
    #Step 1: Locate Features
    #invert=False if the background is black
    #There is no good reason for 11... Maybe temporal information will help here
    dfPredicted = tp.locate(frames[0], featureSize, invert=False)
    #dfPredicted['Total particles'] = [len(dfLabel)]*len(dfPredicted)
    #print('Total particles = {}'.format(len(dfPredicted)))

    #Find total particles, true positive (accuracy), and false positive
    accurate = []
    yTrue = dfLabel['yTrue']
    xTrue = dfLabel['xTrue']
    for i in range(len(dfPredicted)):
        if min(abs(yTrue-dfPredicted.iloc[i]['y'])) < pixelAccuracy:
            if min(abs(xTrue-dfPredicted.iloc[i]['x'])) < pixelAccuracy:
                accurate.append(1) #Particle correctly detected
            else:
                accurate.append(0) #Particle wrongly detected
        else:
            accurate.append(0) #Particle wrongly detected
            
    dfPredicted['accurate'] = accurate

    if displayPd:
        # display DataFrame
        with pd.option_context('display.max_rows', None, 'display.max_columns', None):
            display(dfPredicted[:10])


    #Step 2: Detection Performance
    #print('Total particles detected = {}'.format(len(dfPredicted)))
    totalDetected = len(dfPredicted)

    #Terminology for False positive and True positive
    #https://medium.com/swlh/how-to-remember-all-these-classification-concepts-forever-761c065be33

    #True positive/Accuracy
    df_temp = dfPredicted.copy()
    df_temp = df_temp[df_temp['accurate'] == 1]
    #print('True positive = {}'.format(len(df_temp)/len(dfPredicted)))
    percentDetected = len(df_temp)/len(dfLabel)
    truePositive = len(df_temp)/len(dfPredicted)
    particlesMissed = totalParticles - len(df_temp) #Equivalent to total negatives
    falseNegative = particlesMissed/totalParticles

    #False positive
    df_temp = dfPredicted.copy()
    df_temp = df_temp[df_temp['accurate'] == 0]
    #print('False positive = {}'.format(len(df_temp)/len(dfPredicted)))
    falsePositive = len(df_temp)/len(dfPredicted)
    
    #with pd.option_context('display.max_rows', None, 'display.max_columns', None):
    #    display(df_temp[:10])
    
    return (totalParticles, totalDetected, percentDetected, truePositive , falseNegative, 
            falsePositive)


def TureDataFrame(textDir="", displayPd=False):    
    #Import text files as pandas
    dfTrue = pd.read_csv(textDir, sep="\t", 
                          names = ['yTrue', 'xTrue'], header=None)
    #print("Total Particles = ", len(dfTrue))

    #Matlab starts with 1 but python starts from 0
    #Subract 1 from both x and y axis
    dfTrue = dfTrue - 1

    #Sort by y values
    dfTrue = dfTrue.sort_values(by='yTrue').reset_index(drop=True)
            
    return dfTrue


def FramePerformance(flow="NoFlow", folder="N00_s0_D0.30_F0.00", frameNumber=0, featureSizeList = [],
                    pixelAccuracy = 2, displayPd=False):
    #Define folder name and frame number
    imName = 'img_{}.jpg'.format(str(frameNumber).zfill(4))
    imDir = 'data/{}/{}/img_{}.jpg'.format(flow, folder, str(frameNumber).zfill(4))
    textDir = "dataText/{}/{}/img_{}.txt".format(flow, folder, str(frameNumber).zfill(4))
    
    #print(imDir)    
    #print(textDir)
    
    dfTrue = TureDataFrame(textDir=textDir)
    frames = pims.open(imDir)
    #frames = pims.open('data/N00_s0_D0.30_F0.00/*.jpg')
    #For RGB image, conver it to gray
    #frames = gray(pims.open('data/N00_s0_D0.30_F0.00/*.jpg'))
    #print(frames)
    
    #Create df with folder name, image name and feature size
    df_temp2 = pd.DataFrame(list(zip([folder]*len(featureSizeList), [imName]*len(featureSizeList), 
                       featureSizeList)), 
                      columns=['Folder', 'Image', 'Feature Size'])
    
    #Detect particles and find performance metrics
    detectionList = []
    for i in df_temp2.index:
        #if i%5 == 0:
        #    print("Current row = {}, feature size = {}".format(
        #        i, df_temp2.iloc[i]['Feature Size']))
        detectionList.append(detection(frames=frames, dfTrue=dfTrue, pixelAccuracy = pixelAccuracy, 
                               featureSize=df_temp2.iloc[i]['Feature Size']))

    #Adding performance Columns
    df_temp2['Total Particles'] = [item[0] for item in detectionList]
    df_temp2['Particles Detected'] = [item[1] for item in detectionList]
    df_temp2['Percent Detected'] = [item[2]*100 for item in detectionList]
    df_temp2['True Positive'] = [item[3] for item in detectionList]
    df_temp2['False Negative'] = [item[4] for item in detectionList]
    df_temp2['False Positive'] = [item[5] for item in detectionList]
            
    return df_temp2


def percentDetectedStats(dfUse=None, displayPd=False):
    dfReturn = pd.DataFrame(columns=['Feature Size', 'Min Percent Detected', 
                                      'Mean Percent Detected', 'Max Percent Detected'])
    
    dfReturn['Feature Size'] = dfUse['Feature Size'].unique()
    minDetected = []
    meanDetected = []
    maxDetected = []
    
    for i in dfReturn.index:
        df_temp4 = dfUse.copy()
        df_temp4 = df_temp4[df_temp4['Feature Size'] == dfReturn.iloc[i]['Feature Size']]
        
        minDetected.append(df_temp4['Percent Detected'].min())
        meanDetected.append(df_temp4['Percent Detected'].mean())
        maxDetected.append(df_temp4['Percent Detected'].max())

    dfReturn['Min Percent Detected'] = minDetected
    dfReturn['Mean Percent Detected'] = meanDetected
    dfReturn['Max Percent Detected'] = maxDetected
            
    return dfReturn


def diffusionCoefficient(imageRoot="data", flow="NoFlow", folder="N00_s0_D0.30_F0.00", 
                         featureSize=5, searchRange=5, linkMemory=3, micronsPerPixel=0.3,
				 framesPerSecond=24, framesForEMSD=101, displayPd=False):
    imDir = os.path.join(imageRoot, flow, folder, "*.jpg")
    #print(imDir)
    frames = pims.open(imDir)
    if len(frames[0][0][0]) == 3:
        frames = gray(frames)
    
    #If framesForEMSD > number of images in the folder, 
    #change framesForEMSD to the number of images in the folder
    numImagesinFoder = len(os.listdir(os.path.join(imageRoot, flow, folder)))
    if framesForEMSD>numImagesinFoder:
        print("framesForEMSD > number for frames in the folder")
        print("Changing framesForEMSD to number for frames in the folder")
        framesForEMSD = numImagesinFoder
    
    dfParticles = tp.batch(frames, featureSize, invert=False) #, minmass=20

    #print(dfParticles[:4])
    #sys.exit()

    #Link and filter
    dfLink = tp.link(dfParticles, search_range=searchRange, memory=linkMemory)
             #No benefit of adaptive search: adaptive_stop=2.0, adaptive_step=0.95,
    dfLink = tp.filter_stubs(dfLink, threshold=3) #25
        
    dfDiffusionEnsemble = tp.emsd(dfLink, mpp=micronsPerPixel, fps=framesPerSecond, max_lagtime=framesForEMSD) #dfNoDrift
    dfMSD = tp.utils.fit_powerlaw(dfDiffusionEnsemble, plot=False)  # performs linear best fit in log space, plots

    
    D = dfMSD.loc["msd", "A"]/4
    #print("Diffusion coefficient =", round(D, 4))

    return D


def diffusionCoefficientParfor(imageRoot="data", flow="NoFlow", folder="N00_s0_D0.30_F0.00", 
                         featureSize=5, searchRange=5, linkMemory=3, micronsPerPixel=0.3,
				 framesPerSecond=24, framesForEMSD=101, displayPd=False):
    imDir = os.path.join(imageRoot, flow, folder, "*.jpg")
    #print(imDir)
    frames = pims.open(imDir)
    if len(frames[0][0]) == 3:
        frames = gray(frames)
    
    #If framesForEMSD > number of images in the folder, 
    #change framesForEMSD to the number of images in the folder
    numImagesinFoder = len(os.listdir(os.path.join(imageRoot, flow, folder)))
    if framesForEMSD>numImagesinFoder:
        print("framesForEMSD > number for frames in the folder")
        print("Changing framesForEMSD to number for frames in the folder")
        framesForEMSD = numImagesinFoder
    
    #Running tp.batch without multiprocessing as parfor is already using all the cores
    dfParticles = tp.batch(frames, featureSize, processes=0, invert=False) #, minmass=20

    #print(dfParticles[:4])
    #sys.exit()

    #Link and filter
    dfLink = tp.link(dfParticles, search_range=searchRange, memory=linkMemory)
             #No benefit of adaptive search: adaptive_stop=2.0, adaptive_step=0.95,
    dfLink = tp.filter_stubs(dfLink, threshold=3) #25
        
    dfDiffusionEnsemble = tp.emsd(dfLink, mpp=micronsPerPixel, fps=framesPerSecond, max_lagtime=framesForEMSD) #dfNoDrift
    dfMSD = tp.utils.fit_powerlaw(dfDiffusionEnsemble, plot=False)  # performs linear best fit in log space, plots

    
    D = dfMSD.loc["msd", "A"]/4
    #print("Diffusion coefficient =", round(D, 4))

    return D


def r_squared(actual=[], predicted=[]):
    #print("r_squared", actual[:5], predicted[:5])
    correlation_matrix = np.corrcoef(actual, predicted)
    correlation_xy = correlation_matrix[0,1]
    r_squared = correlation_xy**2
    
    return round(r_squared, 3)


def meanSquareError(actual=[], predicted=[]):
    return np.square(np.subtract(actual, predicted)).mean()