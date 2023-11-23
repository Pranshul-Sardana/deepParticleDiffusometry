import random
from pathlib import Path
from nni.experiment import Experiment

search_space = {
    "batch_size": { "_type": "choice", "_value": [2, 4, 8, 16]}, #, 32, 64, 128
    #"drop_out": {"_type": "uniform", "_value": [0, 0.75]},
    #"momentum": {"_type": "uniform", "_value": [.5, .95]},
    "lr": {"_type": "loguniform", "_value": [1e-5, 1e-4]},
    "first_conv": {"_type": "choice", "_value": [2*i + 3 for i in range(3)]},
    "ResNet_layers": {"_type": "choice", "_value": [i for i in range(1,5)]} #[7-39]
    }


#Adding multiple architectures
#if vars(get_params())['architecutre']

experiment = Experiment('local')

experiment.config.experiment_name = 'ResNet_cifar_PD'

experiment.config.search_space = search_space

#trial_concurrency max recommended =4 (on A-100, HW5 resnet, 256x256 crop)
experiment.config.trial_concurrency = 4 #2 #
experiment.config.max_trial_number = 100 #3 #
experiment.config.max_experiment_duration = '24h' #30m #4h

experiment.config.experiment_working_directory = '/scratch/gilbreth/psardana/nni_Brownian_Motion_Characterization'
experiment.config.trial_command = 'python3 main_entire_image_multi_layers_4flow.py'
experiment.config.trial_code_directory = Path(__file__).parent

tuner = 'TPE' #'Random' #

experiment.config.tuner.name = tuner
if tuner != 'Random':
    experiment.config.tuner.class_args['optimize_mode'] = 'maximize'
experiment.config.training_service.use_active_gpu = True

experiment.run(random.randint(2000,7000))
