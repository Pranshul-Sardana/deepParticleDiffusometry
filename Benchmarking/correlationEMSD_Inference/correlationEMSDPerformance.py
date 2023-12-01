import warnings
warnings.filterwarnings("ignore")
#with warnings.catch_warnings():
#    warnings.simplefilter(action='ignore', category=FutureWarning)

import os
import sys
import numpy as np
import pandas as pd

import trackpy as tp
from openpiv import tools, pyprocess

tp.quiet(suppress=True)


def correlationEMSDDiffusionCoefficient(imageRoot="data", flow="NoFlow", folder="N00_s0_D0.30_F0.00", 
                               winsize=32, frames2use=101, micronsPerPixel=0.3026, 
                               framesPerSecond=15, displayPd=False):
    
    imagePairs = frames2use - 1
    imageNameList = sorted(os.listdir(os.path.join(imageRoot, flow, folder)))
    imageNameList = [item for item in imageNameList if item.endswith(".jpg")]#
    
    #Finding particle displacements using correlations
    #Defining initial locations
    locations = 1024//winsize
    initialx = [winsize/2 + winsize*i for i in range(locations)]
    #print(initialx)
    initialy = [([winsize/2 + winsize*i])*len(initialx) for i in range(locations)]
    initialx = [initialx for _ in range(len(initialx))]
    #print(len(initialx))
    #print(initialx)
    #print(initialy)

    locationsX = [item for sublist in initialx for item in sublist]
    locationsY = [item for sublist in initialy for item in sublist]
    #print(len(locationsX))
    #print(len(locationsY))
    #print(locationsX)
    #print(locationsY)

    tempDict = {'y': locationsY, "x": locationsX, "particle": list(range(len(locationsX))),
               'displacementX': [0]*len(locationsX), 'displacementY': [0]*len(locationsX)}
    dfLink = pd.DataFrame(tempDict)
    dfLink['frame'] = [0]*len(dfLink)

    #print(imagePairs)
    for index in range(imagePairs):
        #print("Current Frames = {} and {}".format(imageNameList[index], imageNameList[index+1]))
        im1 = tools.imread(os.path.join(imageRoot, flow, folder, imageNameList[index]))
        im2 = tools.imread(os.path.join(imageRoot, flow, folder, imageNameList[index+1]))

        Ux, Uy, sig2noise = pyprocess.extended_search_area_piv(im1.astype(np.int32), 
                                   im2.astype(np.int32), window_size=winsize, dt=1/framesPerSecond, #dt
                                   #overlap=overlap, #search_area_size=searchsize, 
                                    sig2noise_method='peak2peak')
        
        #Converting velocity to displacement
        dx = Ux/framesPerSecond #Ux*dt
        dy = Uy/framesPerSecond
        #print(dx.shape)
        #Flattening displacements before appending to dataframe
        dxFlat = [dx[i][j] for i in range(dx.shape[0]) for j in range(dx.shape[1])]
        dyFlat = [dy[i][j] for i in range(dy.shape[0]) for j in range(dy.shape[1])]
        #print(dxFlat)
        #print(len(dxFlat))
        #print(len(dyFlat))

        locationsX = [sum(x) for x in zip(locationsX, dxFlat)]
        locationsY = [sum(x) for x in zip(locationsY, dyFlat)]
        #print(len(locationsX))
        #print(len(locationsY))

        #Create displacements dataframe
        #empDict = {'y': dyFlat, "x": dxFlat, "particle": list(range(len(dxFlat)))}
        tempDict = {'y': locationsY, "x": locationsX, "particle": list(range(len(locationsX))),
               'displacementX': dxFlat, 'displacementY': dyFlat}
        dfTemp1 = pd.DataFrame(tempDict)
        dfTemp1['frame'] = index+1

        #merging dataframes
        dfLink = pd.concat([dfLink, dfTemp1])

    #s
    dfLink = dfLink.set_index('frame')
    dfLink['frame'] = dfLink.index

    #print(len(dfLink), max(dfLink.index))
    
    dfDiffusionEnsemble = tp.emsd(dfLink, mpp=micronsPerPixel, fps=framesPerSecond, max_lagtime=frames2use) #dfNoDrift
    
    #print(len(dfDiffusionEnsemble))
    #print(dfDiffusionEnsemble)
    #print(dfDiffusionEnsemble.unique()[0])
    #print(np.isnan(dfDiffusionEnsemble.unique())) #.values
    #with pd.option_context('display.max_rows', None, 'display.max_columns', None):
    #    display(dfDiffusionEnsemble)
    
    if np.isnan(dfDiffusionEnsemble.unique()[0]):
        print("winsize is too small for current particle concentration. Returning 0")
        #"nan" is causing errors with mean square error... So, returning error
        return 0
    else:
        dfMSD = tp.utils.fit_powerlaw(dfDiffusionEnsemble, plot=False)  # performs linear best fit in log space, plots
        #print(len(dfMSD))
        #print(dfMSD)

        if displayPd:
            with pd.option_context('display.max_rows', None, 'display.max_columns', None):
                display(dfMSD)
            print("\nOrder of D is 10^-12")

        D = dfMSD.loc["msd", "A"]/4

        #print(D)
        #sys.exit()
        return D


def r_squared(actual=[], predicted=[]):
    #print("r_squared", actual[:5], predicted[:5])
    correlation_matrix = np.corrcoef(actual, predicted)
    correlation_xy = correlation_matrix[0,1]
    r_squared = correlation_xy**2
    
    return round(r_squared, 3)


def meanSquareError(actual=[], predicted=[]):
    return np.square(np.subtract(actual, predicted)).mean()


