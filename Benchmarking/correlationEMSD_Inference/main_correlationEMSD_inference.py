"""
This trackPy code can handel any type of flow condition.
This is becuase there is only a single trackPy code to find diffusion.
"""

import os
import time
import logging
import argparse
import pandas as pd

import trackpy as tp

from correlationEMSDPerformance import *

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

    #Finding diffusion coefficients
    predictedD = []
    for loc in dfBatch.index:
        if loc%args['log_frequency'] == 0: #and loc != min(dfBatch.index)
            #t = time.time() - t #- elapsedPrevious
            elapsed = time.time() - t #- elapsedPrevious
            #elapsedPrevious = elapsed
            #Update time remaining depending on the last args['log_frequency'] items
            #timeRemaining = (max(dfBatch.index) - loc)*(elapsed/args['log_frequency'])
            #timeRemainingMins = round(timeRemaining/60, 2)
            logger.info("Folders done = {}/{},  Time taken (s) = {}".format( #,  Expected remaining time (mins) = {}
                loc, len(dfBatch), round(elapsed, 1))) #timeRemainingMins
            
        logger.info("Current folder = {}".format(dfBatch.loc[loc, "Folder"]))
        predictedD.append(correlationEMSDDiffusionCoefficient(
        imageRoot=args['dataRoot'], flow=dfBatch.loc[loc, "Trial"], folder=dfBatch.loc[loc, "Folder"], 
        winsize=args['winsize'], frames2use=args['frames2use'], micronsPerPixel=args['micronsPerPixel'], 
        framesPerSecond=args['framesPerSecond']))

    dfBatch['correlationEMSDDiffusionCoefficient'] = predictedD
    
    #Finding R-Squared and MSE ater dropping NaNs
    #nanCount = 
    #dfNoNan = 

    #Adding additional paramters and performance info
    parameters = ["winsize", "frames2use", "MeanSquareError", "RSquared"]
    values = [args['winsize'], args['frames2use'], meanSquareError(dfBatch["Diff_Coef"], 
            dfBatch["correlationEMSDDiffusionCoefficient"]), r_squared(dfBatch["Diff_Coef"], 
            dfBatch["correlationEMSDDiffusionCoefficient"])]
    tempDict = {"Parameter": parameters, "Value": values}
    dfRSquared = pd.DataFrame(tempDict)
    
    with pd.ExcelWriter(os.path.join(args['saveDir'], 
     'correlationEMSD_{}_winsize{}_frames{}.xlsx'.format(
         dfBatch["Trial"].unique(), args['winsize'], args['frames2use']))) as writer:
        dfBatch.to_excel(writer, sheet_name='Predicted Diffusion Coefficient', index=False)
        dfRSquared.to_excel(writer, sheet_name='RSquared', index=False)

        
def get_params(): #Yha: The parameters & their default values are defined here directly                
    # Training settings
    parser = argparse.ArgumentParser(description='correlation-EMSD PD')
    
    #Experiment to analyse
    #experiment = "veci2y8m" #"4hbeo6g2" #
    winsize = 64
    frames2use = 2 #101

    flows = ["No_Flow_3D"] #["No_Flow", "Uniform_Flow", "Couette_Flow", "Poiseuille_Flow"] #No_Flow_3D #"No_Flow"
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
