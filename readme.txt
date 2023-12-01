This is the code for the Deep Particle Diffusometry paper: [Add Link once published]

Sample datasets used in the study can be visualized here: https://engineering.purdue.edu/microfluidics/DPDWebsite.html
The datasets used in the study can be found here: https://osf.io/j2xwa/

Connect to Pranshul Sardana via LinkedIn: https://www.linkedin.com/in/pranshulsardana/
Pranshul Sardana's Google Scholar: https://tinyurl.com/psardanaPublications
Steve Wereley's Google Scholar: https://tinyurl.com/swereleyPublications

The general structure for the code has:
1. sbatch_ files
2. config_ files
3. main_entire_image files
4. main_inference_ files
5. main_realWorldInference_ files

Training:
The sbatch_ files are slurm scripts that define the resources required to run the code on Purdue's Gilbreth cluster. These file can be skipped/modified for a new system.

The config_ files defines the outer loop, i.e. contains the hyperparameter optimization settings. This file is needed when one wants to sweep the hyperparameter space. One can skip these files, but they would need to modify the main_entire_image files.

The main_entire_image files contain the training, validation loops, and the utils required to run the code as intended. The files use excel/JSON batch files, path to the image files, output save dir, etc as inputs. nni creates a random name for the training nni files. Make sure to keep a track of these. Once can use these files in desired operation mode with minimum changes. Mostly only get_params function needs to be changed.

Testing:
The testing scripts are named as inference to avoid confusion with any scripts that were intermediate and not used for final results. These files require the right save folder from the training main_entire_image file. These files produce output graphs and excel in the same folder as the nni save folder. Once can use these files in desired operation mode with minimum changes. Mostly only get_params function needs to be changed.

Benchmarking:
The Benchmarking folder contains all three benchmarking implementations done for the DPD paper
