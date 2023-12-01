"""
This trackPy code can handel any type of flow condition.
This is becuase there is only a single trackPy code to find diffusion.
"""
import warnings
warnings.filterwarnings("ignore")

import os
import time
import logging
import argparse
import pandas as pd

import pims
import trackpy as tp
import trackpy.diag

from detectionPerformance import *


import sys
from parfor import parfor


logging.basicConfig(level=logging.INFO) #DEBUG
logger = logging.getLogger('trackPy_inference')
#logger.setLevel(logging.DEBUG)

def main(args):
    logger.debug(args)

    logger.info("The code is currently running of {} CPU cores".format(len(os.sched_getaffinity(0)))) #os.cpu_count()
    logger.info("Execution time can be reduced with a higher number of CPUs")

    dfBatch = pd.read_excel(args['batchDir']) #, sheet_name='Search Space'

    dfBatch = dfBatch[dfBatch["Trial"].isin(args["test_set"])].reset_index(drop=True)
    logger.debug(dfBatch["Trial"].unique())
    logger.debug(len(dfBatch["Diff_Coef"]))
    
    #logger.info([item for item in dfBatch.index])
    #sys.exit()
    
    #Finding diffusion coefficients
    dfBatchIndices = (loc for loc in dfBatch.index)
    @parfor(dfBatchIndices, length=len(dfBatch.index))
    def fun(loc):
        return (loc, 
        diffusionCoefficientParfor(imageRoot=args['dataRoot'], flow=dfBatch.loc[loc, "Trial"], 
        folder=dfBatch.loc[loc, "Folder"], featureSize=args['featureSize'], 
        searchRange=args['searchRange'], framesForEMSD=args['framesForEMSD'], 
        micronsPerPixel=args['micronsPerPixel'], framesPerSecond=args['framesPerSecond'])#"""
        ) #predictedD.append()

    tempDict = {"TrackPyDiffusionCoefficient": [item[1] for item in fun]} #"dfIndex": locations, 
    dfTemp = pd.DataFrame(tempDict, index=[item[0] for item in fun] )#.to_frame()
    dfTemp = dfTemp.sort_index()
    
    dfBatch = pd.concat([dfBatch, dfTemp], axis=1) #.to_frame()

    #Adding additional paramters and performance info
    parameters = ["featureSize", "searchRange", "framesForEMSD", "MeanSquareError", "RSquared"]
    values = [args['featureSize'], args['searchRange'], args['framesForEMSD'],
            meanSquareError(dfBatch["Diff_Coef"], dfBatch["TrackPyDiffusionCoefficient"]),
            r_squared(dfBatch["Diff_Coef"], dfBatch["TrackPyDiffusionCoefficient"])]
    tempDict = {"Parameter": parameters, "Value": values}
    dfRSquared = pd.DataFrame(tempDict)
    
    with pd.ExcelWriter(os.path.join(args['saveDir'], 
     'trackPy_{}_featureSize{}_searchRange{}_frames{}.xlsx'.format(
         dfBatch["Trial"].unique(), args['featureSize'], args['searchRange'], args['framesForEMSD']))) as writer:
        dfBatch.to_excel(writer, sheet_name='Predicted Diffusion Coefficient', index=False)
        dfRSquared.to_excel(writer, sheet_name='RSquared', index=False)

        
def get_params(): #Yha: The parameters & their default values are defined here directly                
    # Training settings
    parser = argparse.ArgumentParser(description='trackPy PD')
    
    #Experiment to analyse
    #experiment = "veci2y8m" #"4hbeo6g2" #
    framesForEMSD = 20

    flows = ["No_Flow_3D"] #["No_Flow"] #["No_Flow", "Uniform_Flow", "Couette_Flow", "Poiseuille_Flow"] #
    test_set = [3] #3
    featureSize = 5
    searchRange = 10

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

    parser.add_argument('--framesForEMSD', type=int, default=framesForEMSD, metavar='TF',
                        help='total frames to use')
    parser.add_argument('--test_set', default=['{}_{}'.format(item, item2) for item in
                        flows for item2 in test_set], help='test dataset')

    parser.add_argument("--dataRoot", type=str, default=dataRoot, help="data directory") 
    parser.add_argument('--batchDir', type=str, default=batchDir,
                        help='excel file contaning the data folder names and folder metadata')
    
    parser.add_argument('--featureSize', type=int, default=featureSize, metavar='FS',
                        help='Feature Size')
    parser.add_argument('--searchRange', type=int, default=searchRange, metavar='SR',
                        help='Search Range')

    parser.add_argument('--micronsPerPixel', type=int, default=micronsPerPixel, metavar='MPP',
                        help='Microns Per Pixel')
    parser.add_argument('--framesPerSecond', type=int, default=framesPerSecond, metavar='FPS',
                        help='Frames Per Second')
    
    #Probably: No need to change these too
    parser.add_argument('--log_frequency', type=int, default=10, metavar='N', #5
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
