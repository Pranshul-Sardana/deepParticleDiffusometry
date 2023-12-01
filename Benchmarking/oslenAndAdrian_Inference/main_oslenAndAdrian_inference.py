"""
This code can handel any type of flow condition.
This is becuase there is only a single code to find diffusion.
"""

import os
import sys
import time
import logging
import argparse
import pandas as pd

import trackpy as tp

from OslenAdrianPerformance import *

logging.basicConfig(level=logging.INFO) #DEBUG
logger = logging.getLogger('correlationEMSD_inference')
#logger.setLevel(logging.DEBUG)

def main(args):
    logger.debug(args)

    t = time.time()
    #elapsedPrevious = 0

    dfBatch = pd.read_excel(args['batchDir']) #, sheet_name='Search Space'

    dfBatch = dfBatch[dfBatch["Trial"].isin(args["test_set"])].reset_index(drop=True)
    logger.debug(dfBatch["Trial"].unique())
    logger.debug(len(dfBatch["Diff_Coef"]))

    #dfBatch = dfBatch[::100]

    #Finding diffusion coefficients for inidividual crops
    dfDiffusionCrop = pd.DataFrame()
    #for folder in diffusionFolderList:
    for loc in dfBatch.index:
        if loc%2 == 0:
            print("Folders done {}/{}".format(loc, len(dfBatch)))
        #print("Current folder = ", folder)
        dfTemp = OslenAdrianDataFrame(imageRoot=args['dataRoot'], flow=dfBatch.loc[loc, "Trial"], 
                    flowPar=dfBatch.loc[loc, "Flow_par"],
                    diffusionFolder=dfBatch.loc[loc, "Folder"], frames2use=args['frames2use'], 
                    winsize=args['winsize'], featureSize=args['featureSize'], magnification=args['magnification'], 
                    framesPerSecond=args['framesPerSecond'], micronsPerPixel=args['micronsPerPixel']) #print()

        dfDiffusionCrop = pd.concat([dfDiffusionCrop, dfTemp])
        #print(dfDiffusionCrop.head())

    #print(len(dfDiffusionCrop))
    #print(dfDiffusionCrop.head())    
    #print(dfDiffusionCrop['Folder'].unique())
    

    #Diffusion Coefficient each folder
    dfDiffusion = dfDiffusionCrop.groupby(['Trial', 'Folder', 'Flow_par', 'True Diffusion Coefficient']
                                     ).size().reset_index().drop(columns=0)
    for index, item in enumerate(dfDiffusionCrop['Folder'].unique()):
        #print(item)
        dfTemp = dfDiffusionCrop.copy()

        dfTemp = dfTemp[dfTemp['Folder'] == item].reset_index(drop=True)
        #with pd.option_context('display.max_rows', None, 'display.max_columns', None):
        #    display(dfTemp)

        #Filtering dataFrame based on min and max particles
        #This can lead to dropping of all elements
        #So, we need to make sure that dfTemp has rows remaining before appending
        if args['minParticles'] != None:
            dfTemp = dfTemp[dfTemp['Particles Detected'] >= args['minParticles']].reset_index(drop=True)
        if args['maxParticles'] != None:
            dfTemp = dfTemp[dfTemp['Particles Detected'] <= args['maxParticles']].reset_index(drop=True)
        
        if len(dfTemp) > 0:
            dfDiffusion.loc[index,"Predicted Diffusion Coefficient"] = dfTemp[
                                                        'Predicted Diffusion Coefficient'].mean()

    #print(dfDiffusion['Folder'].unique())
    #print(len(dfDiffusion))
    #print(dfDiffusion.head())
    #sys.exit()
    
    #Adding additional paramters and performance info
    parameters = ["winsize", "frames2use", "MeanSquareError", "RSquared"]
    values = [args['winsize'], args['frames2use'], 
              meanSquareError(dfDiffusion["True Diffusion Coefficient"], 
                          dfDiffusion["Predicted Diffusion Coefficient"]),
          r_squared(dfDiffusion["True Diffusion Coefficient"], 
                    dfDiffusion["Predicted Diffusion Coefficient"])]
    tempDict = {"Parameter": parameters, "Value": values}
    dfRSquared = pd.DataFrame(tempDict)

        
    with pd.ExcelWriter(os.path.join(args['saveDir'], 
        'oslanAdrianDiffusion_{}_winsize{}_frames{}_particlesMin{}_max{}.xlsx'.format(
         dfBatch["Trial"].unique(), args['winsize'], args['frames2use'], args['minParticles'], 
         args['maxParticles']))) as writer:
            dfDiffusion.to_excel(writer, sheet_name='Predicted Diffusion Coefficient', index=False)
            dfRSquared.to_excel(writer, sheet_name='RSquared', index=False)

        
def get_params(): #Yha: The parameters & their default values are defined here directly                
    # Training settings
    parser = argparse.ArgumentParser(description='oslenAdrian PD')
    
    #Experiment to analyse
    #experiment = "veci2y8m" #"4hbeo6g2" #
    winsize = 256
    featureSize = 5
    frames2use = 101 #3 #
    minParticles = None #8 #
    maxParticles = None #10

    flows = ["No_Flow"] #["No_Flow", "Uniform_Flow", "Couette_Flow", "Poiseuille_Flow"] #["No_Flow_3D"] #
    test_set = [3] #3
    
    batchFile = "test_4flow.xlsx" #3DPD_S1_S3 #test_4flow
    batchRoot = "/../../Batch_files/"
    batchDir = os.path.join(batchRoot, batchFile)

    dataRoot = "/depot/wereley/data/Brownian_Motion_Images/"
    #nniSaveRoot = "/scratch/gilbreth/psardana/nni_Brownian_Motion_Characterization/"
    #saveDir = os.path.join(nniSaveRoot, experiment, "models")
    saveDir = "diffusionOutput"

    #Camera/Simulation configurations
    calib = 1900
    magnification = 40
    micronsPerPixel = 10**6*(23e-3/(magnification*calib)) #pixel to micrometer conversion
    logger.debug("Microns Per Pixel =", round(micronsPerPixel, 4))
    dtV = 4
    dt = dtV/60
    framesPerSecond = 1/dt
    logger.debug("Frames Per Second =", framesPerSecond)

    #Task and data paths: Change these if needed
    parser.add_argument('--saveDir', type=str, default=saveDir,
                        help='Location where the results should be stored')    

    parser.add_argument('--frames2use', type=int, default=frames2use, metavar='TF',
                        help='total frames to use')
    parser.add_argument('--test_set', default=['{}_{}'.format(item, item2) for item in
                        flows for item2 in test_set], help='test dataset')

    parser.add_argument("--dataRoot", type=str, default=dataRoot, help="data directory") 
    parser.add_argument('--batchDir', type=str, default=batchDir,
                        help='excel file contaning the data folder names and folder metadata')
    
    parser.add_argument('--winsize', type=int, default=winsize, metavar='WS',
                        help='Window Size')
    parser.add_argument('--featureSize', type=int, default=featureSize, metavar='FS',
                        help='feature Size')
    parser.add_argument('--minParticles', type=int, default=minParticles, metavar='minP',
                        help='Minimum number of particles in the crop')
    parser.add_argument('--maxParticles', type=int, default=maxParticles, metavar='maxP',
                        help='Maximum number of particles in the crop')
    

    parser.add_argument('--magnification', type=int, default=magnification, metavar='MAG',
                        help='Magnification')
    parser.add_argument('--micronsPerPixel', type=int, default=micronsPerPixel, metavar='MPP',
                        help='Microns Per Pixel')
    parser.add_argument('--framesPerSecond', type=int, default=framesPerSecond, metavar='FPS',
                        help='Frames Per Second')
    
    #Probably: No need to change these too
    parser.add_argument('--log_frequency', type=int, default=1, metavar='N', #5
                        help='how many times should train and validation loss should be logged per epoch')
    
    
    args, _ = parser.parse_known_args()
    return args


if __name__ == '__main__':
    try:
        params = vars(get_params())
        main(params) #Yha: params passed as args
    except Exception as exception:
        logger.exception(exception)
        raise
