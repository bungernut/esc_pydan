# esc_pydan

## To install all packages needed using conda:  
`conda install -c conda-forge jupyter numpy nptdms matplotlib scipy lmfit numdifftools ipywidgets iminuit tqdm`

### Issue with MAC-ARM
An issue installing on MAC, conda-forge apps do not seem to have the required lapack deps, see https://stackoverflow.com/questions/73479899/sklearn-cant-find-lapack-in-new-conda-environment 

## Usage in Jupyter-Notebook
Starting block to load the necessary and useful tools
```
from IPython.display import display, HTML
display(HTML("<style>.container { width:100% !important; }</style>"))
import numpy as np
import matplotlib.pyplot as plt
import datetime, pytz, sys
sys.path.append("/Users/bung/Documents/esc_pydan")
import pydan
```

### esc_run
This class handles reading in run-files from one (or more continued) folder.

This block prints the run-description file, loads the MCA files, prints the extent of the run data files, and plots the livetime normalized sum_spectrum.
```
with open('../../ESC_E5/221130E5/221130E5.txt') as f: print(f.read())
A = pydan.esc_run(run_path="../../ESC_E5/221130E5/")
print("%s to %s"%(A.istarttime[0],A.iendtime[-1]))
plt.figure(figsize=(10,4))
plt.plot(A.data[-1]/(sum(A.ilivetime)/3600./24))
```
Runs can be combined by passing a list of directory strings rather than just a string.

Useful data members:  
`data`[2d int] = counts per channel accumulated since start  
`idata`[2d int] = counts per channel in interval only  
`elapsed_time_sec`[1d sec] = seconds since start of run to start of interval  
`files`[class] = access to the readchn objects that this data originates from  
`iendtime`[1d datetime] = end time of each interval  
`ilivetime`[1d sec] = livetime reported by the instrument for the interval
`imidtime`[1d datetime] = the midpoint between istarttime and iendtime for plotting purposes  
`inum`int = number of intervals  
`irealtime`[1d sec] = time between istarttime and iendtime 
`istarttime`[1d datetime] = time the interval starts  
`nchan`int = number of energy channels the MCA or scope is binned into  
`realtime`[1d seconds] = seconds since start of run  
`sum_spec`[1d int] = integrated counts in idata or equivlently data[-1,:]  
`verbose`bool = turns on or off the debug and plots (needs refined)  

### esc_run_scope
This class handles reading in data collected with a scope, which is not readily an MCA object as in esc_run. These files are read in and converted to an MCA object. Within this class there are also binning functions that sort the data into a user-specified bin range.

### waveform_data
This class stores and processes the event waveform data. It includes functions that locate and fit the BiPo of each event as well as check whether or not an event has noise-like features such as a spike or curved peak that lead to a poor fit.

This block takes in an esc_run class object and plots each individual waveform.
```
num_evts = len(A.wf_data)-1
for i in range(1,num_evts):
  wf = pydan.wf_data.get(i) #event index i
  wf = wf.get_waveform()
  plt.plot(wf['x'],wf['y'])
```

### fit_peaks
This class determines/assigns which peaks are which in the spectrum and can fit the shapes to determine alpha counts per alpha in a U/Th spectrum.

This block takes in the esc_run class data object and tells the fitter which alphas are going to be analyzed. The last line provides peak positions in the sum_spec which is helpful for setting the initial calibration.
```
B = pydan.fit_peaks(A,verbose=False)
B.alpha_list=["Po210","Po218","Po214","Po216","Po212"]
B.initial_find_peaks(threshold=0.01)
```
This block sets the initial channel-energy calibration by assigning peaks to certain alphas, then attempts to fit all the peaks in alpha_list to the gauss-lorentzian model with a linear energy scale assumption and known branching for Po212/Bi212. The fit will recalibrate the energy scale as well. Finally makes alpha peak pdfs and then determine the alpha counts per alpha in alpha_list using the probabilistic assignment, so counts are not integers.
```
B.linear_energy_fit_multipeak([385, 437, 562],['Po210','Po218','Po214'])
B.lmfit_peaks()
B.make_lmfit_pdfs()
B.compute_alpha_counts()
```

Useful additional data-members:
`alpha_list`[1d str] = list of alphas in spectrum to include in analysis
`channel_energy`[1d MeV] = channel energy in MeV
`esc_calib`{'m','b'} = linear energy model for channel energy

### fit_chain
This class takes the calibrated data and fits the U/Th chains to it assuming free parameters for NRn222, NRa226, NTh232, eff84, eff62, the initial populations of the relevent long(ish) lived parents and the efficiencies between Po218-Po214 and Po216-Po212+Bi212. 
The fit is done over 2D energy-time, generating a model using the PDFs for the alpha peaks found in fit_peaks. 
Since Po212 peak is not well modeled, it is compressed to a single point per interval in the ROI from (8.25, 9.5) in the data and model for the fit, this ROI can be adjusted by overwriting the data member `self.Po212_ROI` before running the fit.

This block initializes the object, fits the model to the data, and prints the results of migrad.
```
C = pydan.fit_chain(B)
C.fit2D()
C.fit2D_out
```

#### Useage recommendations
For now I think the best nomenclature is to make the initial esc_run object some simple name like `GC` for "getter cold". 
The peak_fit object is the same name with `P` so `GCP`, and the fit_chain object adds `C` so `GCPC`.
