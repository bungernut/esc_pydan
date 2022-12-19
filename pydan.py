import os
import numpy
import datetime
import math
import scipy
import scipy.optimize
import scipy.signal
from matplotlib import pyplot as plt
from matplotlib import dates as dates
from matplotlib.colors import LogNorm
import lmfit
import iminuit


class esc_run:
    """
    This handles a set of ESC files associeated with an ESC run
    It opens all files associeated with the run if you give it a zip file or directory
    It reads them in and populated this.data and this.idata fields
    TODO: combine runs, rebin data, add plots?
    """
    def __init__(self,run_path=None, verbose=False, mask_files=[]):
        self.verbose = False
        self.mask_files = mask_files
        #parse arguments
        if verbose == True:
            print("Setting Verbose = True")
            self.verbose = True
        # If a run_path was set at init then just start opening files (why wait)
        if type(run_path) == str:
            self.run_path = run_path
            if self.run_path[-1] == '/': self.run_path=self.run_path[:-1]
            self.open_runfiles(fp=self.run_path)
            #use the last spectrum as the sum spectra as a default
            self.sum_spec = self.data[-1]
        if type(run_path) == list:
            self.run_path = run_path
            # The assumption is a list of run paths that should be appended
            runs = []
            for i in range(len(self.run_path)):
                if self.run_path[i][-1] == '/': self.run_path[i] = self.run_path[i][:-1]
            self.combine_runs(runs=self.run_path)
            self.sum_spec = self.data[-1]
        else:
            print("No run files specified.")
    
    def combine_runs(self,runs):
        # TODO: if A+B=C. Somhow A.data[-1] is missing and B.idata[-1]
        # is also missing. 
        self.files = {}
        for run in runs:
            _nfiles = 0
            # Directory file Extraction
            if self.verbose: 
                print("Opening files in dir: %s"%(self.run_path))
            for f in os.listdir(run):
                if self.verbose:
                    print(f)
                if f.split('.')[-1] in ['chn','CHN','mca','MCA'] or f.split('.')[-1].isdigit():
                    # mca is from the AmpTek MCAs
                    # CHN or .000 format is from various ORTEC MCAs
                    self.files[f] = readchn(file=run +'/'+ f)
                    _nfiles+=1
            print("run:%s NumFiles:%d"%(run,_nfiles))
        nchans = []
        for f in self.files.keys():
            nchans.append(self.files[f].nchan)
        # Check all the runs in the series has the same nchan
        if numpy.unique(nchans).size != 1: 
            raise UnexpectedShit('The runs dont have the same nchan')
        self.nchan = nchans[0]
        self.inum = len(self.files)
        self.data = numpy.zeros((self.inum,self.nchan))
        self.idata = numpy.zeros((self.inum,self.nchan))
        self.livetime = numpy.zeros(self.inum)
        self.ilivetime = numpy.zeros(self.inum)
        self.realtime = numpy.zeros(self.inum)
        self.irealtime = numpy.zeros(self.inum)
        self.elapsed_time_sec = numpy.zeros(self.inum) #should probably be time to start of files?
        self.istarttime = []
        self.iendtime = []
        self.imidtime = []
        # Get the data for the run files, this sort puts them in order of acquisition (hopefully)!!!
        for i,k in enumerate(sorted(self.files.keys())):
            if self.verbose: print(i,k)
            self.livetime[i] = self.files[k].livetime
            self.realtime[i] = self.files[k].realtime
            self.istarttime.append(self.files[k].datetime)
            self.elapsed_time_sec[i] = (self.files[k].datetime - self.istarttime[0]).total_seconds()
            if i == 0:
                self.data[0,:] = self.files[k].data
                self.idata[0,:] = self.files[k].data
                self.ilivetime[0] = self.files[k].livetime
                self.irealtime[0] = self.files[k].realtime
                self.imidtime.append(self.files[k].datetime + datetime.timedelta(seconds=self.irealtime[i]/2.))
                self.iendtime.append(self.files[k].datetime + datetime.timedelta(seconds=self.irealtime[i]))
            else:
                if self.files[k].ftype=="AmpTek":
                    # AMPTEK data is not cumulitive so have to handle it differently from ORTEC
                    self.data[i,:] = self.files[k].data + numpy.sum(self.idata,0)
                    self.idata[i,:] = self.files[k].data
                    self.ilivetime[i] = self.files[k].livetime
                    self.irealtime[i] = self.files[k].realtime
                    self.iendtime.append(self.files[k].datetime + datetime.timedelta(seconds=self.files[k].realtime))
                    self.imidtime.append(self.files[k].datetime + datetime.timedelta(seconds=self.files[k].realtime/2.))
                elif self.files[k].ftype=="Ortec":  
                    print("Do not use this for ortec files!")
                    # TODO: This has not been tested! And WRONG! idata should not subtract from prev run
                    self.data[i,:] = self.files[k].data
                    self.idata[i,:] = self.data[i,:] - self.data[i-1,:]
                    self.ilivetime[i] = self.files[k].livetime - self.livetime[i-1]
                    self.irealtime[i] = self.files[k].realtime - self.realtime[i-1]
                    # TODO: Check realtime>=livetime
                    self.iendtime.append(self.files[k].runstartdatetime + datetime.timedelta(seconds=self.realtime[i]))
                    self.imidtime.append(self.istarttime[i] + datetime.timedelta(seconds=self.irealtime[i]/2.))
        

    def open_runfiles(self, fp):
        """
        Opens files by grabbing all the run_file binary data streams and 
        passes them to the readchn class, which returns the parsed data. 
        WIPP runs have YYMMDDE5_###.chn file names.
        SNOLab runs have YYMMDDE?.### file names.
        """
        if self.run_path != fp:
            self.run_path = fp
        if self.verbose: 
            print("open_runfiles: RUN_PATH=",self.run_path)
        self.files = {}
        # Directory file Extraction
        if self.verbose: 
            print("Opening files in dir: %s"%(self.run_path))
        for f in os.listdir(self.run_path):
            if f in self.mask_files:
                if self.verbose: 
                    print("Skipping File - in mask list")
                continue
            if self.verbose:
                print(f)
            if f.split('.')[-1] in ['chn','CHN','mca','MCA'] or f.split('.')[-1].isdigit():
                # mca is from the AmpTek MCAs
                # CHN or .000 format is from various ORTEC MCAs
                self.files[f] = readchn(file=self.run_path +'/'+ f)
            elif f.split('.')[-1].lower() == 'log':
                # The oldest ORTEC MCA produced a log file but we dont use it...
                self.run_log = open(self.run_path +'/'+ f).readlines()
        # This is just a quick check that all the files have the same initial character 
        # set, i.e. YYMMDDE# is all the same
        for f in self.files.keys():
            if f[0:8] != list(self.files.keys())[0][:8]:
                print(self.files.keys()[0][:8],' != ',f[0:8])
                raise UnexpectedShit("open_runfiles: Check your runfiles, found different runs mixed in")
        # Get MCA channel data so we know how big the count array needs to be
        self.nchan = self.files[list(self.files.keys())[0]].nchan
        # Number of intervals
        self.inum = len(self.files)
        # Make data arrays
        self.data = numpy.zeros((self.inum,self.nchan))
        self.idata = numpy.zeros((self.inum,self.nchan))
        # Make array for livetime and realtime data
        self.livetime = numpy.zeros(self.inum)
        self.ilivetime = numpy.zeros(self.inum)
        self.realtime = numpy.zeros(self.inum)
        self.irealtime = numpy.zeros(self.inum)
        self.elapsed_time_sec = numpy.zeros(self.inum) #should probably be time to start of files?
        self.istarttime = []
        self.iendtime = []
        self.imidtime = []
        self.ifilename = []
        # Get the data for the run files, this sort puts them in order of acquisition (hopefully)!!!
        for i,k in enumerate(sorted(self.files.keys())):
            self.ifilename.append(k)
            self.livetime[i] = self.files[k].livetime
            self.realtime[i] = self.files[k].realtime
            self.istarttime.append(self.files[k].datetime)
            self.elapsed_time_sec[i] = (self.files[k].datetime - self.istarttime[0]).total_seconds()
            if i == 0:
                self.data[0,:] = self.files[k].data
                self.idata[0,:] = self.files[k].data
                self.ilivetime[0] = self.files[k].livetime
                self.irealtime[0] = self.files[k].realtime
                self.imidtime.append(self.files[k].datetime + datetime.timedelta(seconds=self.irealtime[i]/2.))
                self.iendtime.append(self.files[k].datetime + datetime.timedelta(seconds=self.irealtime[i]))
            else:
                if self.files[k].ftype=="AmpTek":
                    # AMPTEK data is not cumulitive so have to handle it differently from ORTEC
                    self.data[i,:] = self.files[k].data + numpy.sum(self.idata,0)
                    self.idata[i,:] = self.files[k].data
                    self.ilivetime[i] = self.files[k].livetime
                    self.irealtime[i] = self.files[k].realtime
                    self.iendtime.append(self.files[k].datetime + datetime.timedelta(seconds=self.files[k].realtime))
                    self.imidtime.append(self.files[k].datetime + datetime.timedelta(seconds=self.files[k].realtime/2.))
                elif self.files[k].ftype=="Ortec":  
                    # TODO: This has not been tested!
                    self.data[i,:] = self.files[k].data
                    self.idata[i,:] = self.data[i,:] - self.data[i-1,:]
                    self.ilivetime[i] = self.files[k].livetime - self.livetime[i-1]
                    self.irealtime[i] = self.files[k].realtime - self.realtime[i-1]
                    # TODO: Check realtime>=livetime
                    self.iendtime.append(self.files[k].runstartdatetime + datetime.timedelta(seconds=self.realtime[i]))
                    self.imidtime.append(self.istarttime[i] + datetime.timedelta(seconds=self.irealtime[i]/2.))
        
        # After building data, do some checks    
        if self.idata.min() < 0:
            print("WARNING: Somehow got negative interval counts, this should not happen!!!")
        # END Checks
        print("Sucessfully loaded %d spectrum into self.data"%len(self.data))
        if self.verbose>1:
            s = "Each spectrum is indexed as a list object, starting from 0.\n"
            s+= "A.data[i] = sum counts\n"
            s+= "A.idata[i] = interval counts\n"
            s+= "A.livetime[i] and A.realtime[i]\n"
            s+= "A.header[i] has all the header information as a dictionary, keys are:"
            print(s)
            print(self.header[0].keys())

    def append(self,a_esc_run):
        if type(a_esc_run) is type(self):
            print('good')




class fit_peaks:
    """
    It can try to figure out the spectral peak assignments and determine the energy calibration
    It can fit the spectral shape of the final spectrum
    It can determine the number of counts in each peak as a function of time
    the output needs to be fitte
    """
    def __init__(self, rundata, verbose=False): 
        #lmfit = __import__('lmfit') #import minimize, Parameters
        self.verbose=False
        if verbose == True:
            print("Setting Verbose = True")
            self.verbose = True
        self.data = rundata.data
        self.idata = rundata.idata
        self.livetime = rundata.livetime
        self.ilivetime = rundata.ilivetime
        self.realtime = rundata.realtime
        self.irealtime = rundata.irealtime
        self.elapsed_time_sec = rundata.elapsed_time_sec
        self.istarttime = rundata.istarttime
        self.iendtime = rundata.iendtime
        self.imidtime = rundata.imidtime
        self.nchan = rundata.nchan
        self.inum = rundata.inum
        self.sum_spec = rundata.sum_spec
        self.alpha_list = [] #['Po210','Po214','Po218','Po216','Po212']
        self.esc_calib = None # Holds calibration parameters
        self.mask_cut = 0.01 #Cutoff for a PDF to result in a count


    def initial_find_peaks(self,min_width=1, max_width=55, threshold=0.05):
        """
        Finds peaks in sum_spec with the SciPy (version >0.11) builtin find_peaks_cwt() function. 
        USEAGE: initial_find_peaks(min_width=1, max_width=55, threshold=0.05)
        RESULT: prints channels of peaks found, useful if a plot of the sum_spec is available to assign
                alphas to these peaks.
                e.g. `initial_find_peaks: [317, 361, 464, 532]`
        This has an input parameter which should be tuned for the data, at WIPP use ~90
        threshold = fraction of max height to count, removes really small found peaks
        Use linear_energy_fit_multipeak([317,464,532],['Po210','Po214','Po212']) to assign a calibration
        """
        #Find biggest peaks in the range (trivial peaks)
        peaks = scipy.signal.find_peaks_cwt(self.sum_spec,numpy.arange(min_width,max_width))
        peaks.sort()
        self.initial_peaks = []
        for peak in peaks:
            if self.data[-1][peak] > threshold*max(self.data[-1]):
                self.initial_peaks.append(peak)
        print("initial_find_peaks:", self.initial_peaks)
        return 


    def linear_energy_fit_multipeak(self, peak_list, alpha_list):
        """
        Allowes the user to input peak positions and corresponding alphas
        to create a calibration for the detector.
        USEAGE: linear_energy_fit(peak_list=[], alpha_list=[])
        alpha_list is subset of ['Po210','Po214','Po218','Po216','Po212']
        """
        alpha_energy = []
        for alpha in alpha_list:
            alpha_energy.append(decay_data[alpha][0]['energy'])
        alpha_energy.sort()
        peak_list.sort()
        alpha_energy = numpy.array(alpha_energy)
        peak_list = numpy.array(peak_list)
        parms = numpy.polyfit(alpha_energy,peak_list,1)
        chi2pdf = numpy.sum((numpy.polyval(parms, alpha_energy) - peak_list) ** 2)/2.
        if self.verbose:
            print(alpha_energy,peak_list)
            plt.plot(alpha_energy,peak_list,'o')
            plt.plot(alpha_energy,numpy.polyval(parms,alpha_energy))
            plt.title('Linear Energy Fit y=%0.3fx+%0.3f'%(parms[0],parms[1]))
            plt.xlabel('Energy (MeV)')
            plt.ylabel('Channel #')
            plt.show() 
        self.esc_calib = {'m':parms[0],'b':parms[1]}
        self.channel_energy = (numpy.arange(self.nchan)-parms[1])/parms[0]
        print(parms, chi2pdf)
        #return parms,chi2pdf
    

    def fun_gaus_lornz(self, X, alpha_A, alpha_e, gw, lw):
        Y = numpy.zeros(self.sum_spec.size)
        for i,x in enumerate(X):
            if x>alpha_e:
                Y[i] = alpha_A * math.exp(-0.5*((x-alpha_e)/gw)**2.)
            else:
                Y[i] = alpha_A * (lw/2.)**2./((x-alpha_e)**2.+(lw/2.)**2.)
            if Y[i] < alpha_A*3.0e-5: Y[i] = 0
            if Y[i] < 1.0e-4: Y[i] = 0
        return Y


    def lmfit_multi_peak_fun(self, parms):
        # unpack parameters: extract .value attribute for each parameter
        parvals = parms.valuesdict()
        x = (numpy.arange(self.nchan)-parvals["x_b"])/parvals["x_m"]
        
        APo210 = parvals['APo210']
        APo218 = parvals['APo218']
        APo214 = parvals['APo214']
        APo216 = parvals['APo216']
        NPo212 = parvals['NPo212']
        NBi211 = parvals['NBi211']
        APo215 = parvals['APo215']
        GausW  = parvals['GausW']
        LornW  = parvals['LornW']

        yPo210 = self.fun_gaus_lornz(x,APo210,decay_data["Po210"][0]['energy'],GausW,LornW)
        yPo218 = self.fun_gaus_lornz(x,APo218,decay_data["Po218"][0]['energy'],GausW,LornW)
        yPo214 = self.fun_gaus_lornz(x,APo214,decay_data["Po214"][0]['energy'],GausW,LornW)
        yPo216 = self.fun_gaus_lornz(x,APo216,decay_data["Po216"][0]['energy'],GausW,LornW)
        
        # This is the integral of a alpha-peak with this resolution and a peak-height of 1
        # This is used to set the peak heights of the Bi212 peaks from NPo212
        int_alpha_pdf = numpy.sum(self.fun_gaus_lornz(x, 1.0, 5.5, GausW, LornW))
        ABi212_1 = NPo212/int_alpha_pdf * decay_data["Bi212"][1]['BR']
        ABi212_2 = NPo212/int_alpha_pdf * decay_data["Bi212"][2]['BR']
        ABi212_3 = NPo212/int_alpha_pdf * decay_data["Bi212"][3]['BR']
        yBi212_1 = self.fun_gaus_lornz(x,ABi212_1,decay_data["Bi212"][1]['energy'],GausW,LornW)
        yBi212_2 = self.fun_gaus_lornz(x,ABi212_2,decay_data["Bi212"][2]['energy'],GausW,LornW)
        yBi212_3 = self.fun_gaus_lornz(x,ABi212_3,decay_data["Bi212"][3]['energy'],GausW,LornW)
        
        # For the Actinium chain

        yPo215 = self.fun_gaus_lornz(x,APo215,decay_data["Po215"][0]['energy'],GausW,LornW)
        ABi211_1 = NBi211/int_alpha_pdf*decay_data['Bi211'][0]['BR']
        ABi211_2 = NBi211/int_alpha_pdf*decay_data['Bi211'][1]['BR']
        yBi211_1 = self.fun_gaus_lornz(x,ABi211_1,decay_data["Bi211"][0]['energy'],GausW,LornW)
        yBi211_2 = self.fun_gaus_lornz(x,ABi211_2,decay_data["Bi211"][1]['energy'],GausW,LornW)

        return (yPo210+yPo218+yPo214+yPo216+yBi212_1+yBi212_2+yBi212_3+yBi211_1+yBi211_2+yPo215)

    def residual(self, parms, data):
        data = data*numpy.where(self.channel_energy>3,1,0)*numpy.where(self.channel_energy<8,1,0)
        return self.lmfit_multi_peak_fun(parms) - data
    
    def lmfit_peaks(self, recalibrate=True):
        """
        Need to run multi_peak_fit() first to get initial conditions and also need a ESC calibration
        This is done with linear_energy_fit_multipoint()
        TODO: Add floating energy scale eventually and ways to toggle various parts of the fit
        TODO: FIX hardcoded Po212 ROI
        """
        p = lmfit.Parameters()
        # Energy Calibration Parameters
        p.add("x_m",value=self.esc_calib['m'],vary=True,min=0)
        p.add("x_b",value=self.esc_calib['b'],vary=True)
        # ESC Response
        p.add("GausW",value=0.03,min=0)
        p.add("LornW",value=0.08,min=0)
        #parms.add("Po212_bratio",value=Po212_bratio,vary=False)
        # Alpha Peak Heights
        for alpha in ['Po210','Po218','Po216','Po215','Po214']:
            if alpha in self.alpha_list:
                # if alpha in self.alpha_peak_fits.keys():
                #     p.add(alpha, value=self.alpha_peak_fits[alpha]['peak_fit']['Amplitude'], vary=True, min=0)
                # else:
                alpha_chn = decay_data[alpha][0]['energy']*self.esc_calib['m'] + self.esc_calib['b']
                p.add("A"+alpha, value=max(1,self.sum_spec[int(alpha_chn)]), vary=True, min=0)
            else:
                p.add("A"+alpha, value=0.0, vary=False)
        # Spceial ccase for Bi211 which has 2 peaks with a known BR
        if 'Bi211' in self.alpha_list:
            alpha_chn = decay_data["Bi211"][0]['energy']*self.esc_calib['m'] + self.esc_calib['b']
            p.add("NBi211", value=max(1,self.sum_spec[int(alpha_chn)]/0.83), vary=True, min=0)
        else:
            p.add("NBi211", value=0.0, vary=False)
        # if 'Po215' in self.alpha_list:
        #     alpha_chn = decay_data["Po215"][0]['energy']*self.esc_calib['m'] + self.esc_calib['b']
        #     p.add("APo215", value=max(1,self.sum_spec[int(alpha_chn)]), vary=True, min=0)
        # else:
        #     p.add("APo215", value=0.0, vary=False)
        # Special case for Po212, which we will set it's N by ROI method
        p.add("NPo212", value=sum(self.sum_spec[
            numpy.argmax(self.channel_energy>8):numpy.argmax(self.channel_energy>9.25)]), vary=False) 
        self.lmfit_out = lmfit.minimize(self.residual, p, args=(self.sum_spec,))
        if self.verbose:
            print(self.lmfit_out)
        if recalibrate:
            print("Recalibrated Energy Scale based on fit m=%.3f b=%.3f"%\
                (self.lmfit_out.params["x_m"].value, self.lmfit_out.params["x_b"].value))
            self.esc_calib = {'m':self.lmfit_out.params["x_m"].value,'b':self.lmfit_out.params["x_b"].value}
            self.channel_energy = (numpy.arange(self.nchan)-self.esc_calib['b'])/self.esc_calib['m']
    
    def make_lmfit_pdfs(self, verbose=False):
        """
        Makes PDFs of each alpha peak by fitting them to a gaus_lorenz model.
        Requires a rough energy calibration be done, i.e.
        self.esc_calib = {'m':parms[0],'b':parms[1]} be populated. This can be set or,
        use linear_energy_fit_multipeak() is one method to perform the calubration.
        USEAGE: make_lmfit_pdfs(verbose=False)
                if verbose==True, three plots are produced showing
                all-peaks Po218-Po212, Po218+Bi212 fits, and the PDF-masks
        RESULT: alpha_mask = {} and alpha_pdf = {} are available to count alphas in idata
        run next: compute_alpha_counts() to generate alpha counts
        """
        x = self.channel_energy
        GausW = self.lmfit_out.params["GausW"]
        LornW = self.lmfit_out.params["LornW"]
        Po210_pdf = self.fun_gaus_lornz(x, self.lmfit_out.params["APo210"], 
                        decay_data["Po210"][0]['energy'], GausW, LornW)
        Po214_pdf = self.fun_gaus_lornz(x, self.lmfit_out.params["APo214"], 
                        decay_data["Po214"][0]['energy'], GausW, LornW)
        Po215_pdf = self.fun_gaus_lornz(x, self.lmfit_out.params["APo215"], 
                        decay_data["Po215"][0]['energy'], GausW, LornW)
        Po216_pdf = self.fun_gaus_lornz(x, self.lmfit_out.params["APo216"], 
                        decay_data["Po216"][0]['energy'], GausW, LornW)
        Po218_pdf = self.fun_gaus_lornz(x, self.lmfit_out.params["APo218"], 
                        decay_data["Po218"][0]['energy'], GausW, LornW)
        # Po212_pdf = gaus_lornz(x, self.lmfit_out.params["NPo212"]*decays["Po212"][1], 
        #                     decays["Po212"][0], out.params["GausW"], out.params["LornW"])
        # This is the normalized integral of a gaus_lornez with an amplitude of 1 at the fit width
        # The alpha_e is 5.0 (arbritrary) because only interisted in the integral
        int_alpha_pdf = numpy.sum(self.fun_gaus_lornz(x, 1.0, 5.5, GausW, LornW))
        NPo212 = self.lmfit_out.params["NPo212"]
        ABi212_1 = NPo212/int_alpha_pdf * decay_data["Bi212"][1]['BR']
        ABi212_2 = NPo212/int_alpha_pdf * decay_data["Bi212"][2]['BR']
        ABi212_3 = NPo212/int_alpha_pdf * decay_data["Bi212"][3]['BR']
        Bi2121_pdf = self.fun_gaus_lornz(x, ABi212_1, 
                        decay_data["Bi212"][1]['energy'], GausW, LornW)
        Bi2122_pdf = self.fun_gaus_lornz(x, ABi212_2, 
                        decay_data["Bi212"][2]['energy'], GausW, LornW)
        Bi2123_pdf = self.fun_gaus_lornz(x, ABi212_3, 
                        decay_data["Bi212"][3]['energy'], GausW, LornW)
        NBi211 = self.lmfit_out.params["NBi211"]
        ABi211_1 = NBi211/int_alpha_pdf * decay_data["Bi211"][0]['BR']
        ABi211_2 = NBi211/int_alpha_pdf * decay_data["Bi211"][1]['BR']
        Bi2111_pdf = self.fun_gaus_lornz(x, ABi211_1, 
                        decay_data["Bi211"][0]['energy'], GausW, LornW)
        Bi2112_pdf = self.fun_gaus_lornz(x, ABi211_2, 
                        decay_data["Bi211"][1]['energy'], GausW, LornW)
        sum_pdf = Po210_pdf+Po218_pdf+Po216_pdf+Po215_pdf+Po214_pdf\
                  +Bi2121_pdf+Bi2122_pdf+Bi2123_pdf\
                  +Bi2111_pdf+Bi2112_pdf
        self.alpha_pdf = {"Po210":Po210_pdf, "Po214":Po214_pdf, "Po215":Po215_pdf, 
                          "Po216":Po216_pdf, "Po218":Po218_pdf, 
                          "Bi2121":Bi2121_pdf, "Bi2122":Bi2122_pdf, "Bi2123":Bi2123_pdf,
                          "Bi2111":Bi2111_pdf, "Bi2112":Bi2112_pdf,
                          'Bi212':Bi2121_pdf+Bi2122_pdf+Bi2123_pdf,
                          'Bi211':Bi2111_pdf+Bi2112_pdf
                          }
        Po212_mask = numpy.where(x>8,1,0)*numpy.where(x<10,1,0) # TODO: Fix Me
        Po210_mask = numpy.zeros(self.nchan)
        Po214_mask = numpy.zeros(self.nchan)
        Po215_mask = numpy.zeros(self.nchan)
        Po216_mask = numpy.zeros(self.nchan)
        Po218_mask = numpy.zeros(self.nchan)
        Bi2121_mask = numpy.zeros(self.nchan)
        Bi2122_mask = numpy.zeros(self.nchan)
        Bi2123_mask = numpy.zeros(self.nchan)
        Bi2111_mask = numpy.zeros(self.nchan)
        Bi2112_mask = numpy.zeros(self.nchan)
        for i,v in enumerate(sum_pdf):
            if v == 0:
                continue
            Po210_mask[i] = Po210_pdf[i]/v
            Po214_mask[i] = Po214_pdf[i]/v
            Po215_mask[i] = Po215_pdf[i]/v
            Po216_mask[i] = Po216_pdf[i]/v
            Po218_mask[i] = Po218_pdf[i]/v
            Bi2121_mask[i] = Bi2121_pdf[i]/v
            Bi2122_mask[i] = Bi2122_pdf[i]/v
            Bi2123_mask[i] = Bi2123_pdf[i]/v
            Bi2111_mask[i] = Bi2111_pdf[i]/v
            Bi2112_mask[i] = Bi2112_pdf[i]/v
        # Cutoff the PDFs where they tail off at the threshold mask_cut
        Po210_mask[Po210_pdf/max(Po210_pdf)<self.mask_cut] = 0
        Po214_mask[Po214_pdf/max(Po214_pdf)<self.mask_cut] = 0
        Po215_mask[Po215_pdf/max(Po215_pdf)<self.mask_cut] = 0
        Po216_mask[Po216_pdf/max(Po216_pdf)<self.mask_cut] = 0
        Po218_mask[Po218_pdf/max(Po218_pdf)<self.mask_cut] = 0
        Bi2121_mask[Bi2121_pdf/max(Bi2121_pdf)<self.mask_cut]=0
        Bi2122_mask[Bi2122_pdf/max(Bi2122_pdf)<self.mask_cut]=0
        Bi2123_mask[Bi2123_pdf/max(Bi2123_pdf)<self.mask_cut]=0
        Bi2111_mask[Bi2111_pdf/max(Bi2111_pdf)<self.mask_cut]=0
        Bi2112_mask[Bi2112_pdf/max(Bi2112_pdf)<self.mask_cut]=0
        self.alpha_mask = {"Po210":Po210_mask, "Po214":Po214_mask, "Po215":Po215_mask, "Po216":Po216_mask, "Po218":Po218_mask, 
                           "Po212":Po212_mask, "Bi2121":Bi2121_mask, "Bi2122":Bi2122_mask, "Bi2123":Bi2123_mask,
                           "All212":Po212_mask+Bi2121_mask+Bi2122_mask+Bi2123_mask,
                           "Bi2111":Bi2111_mask,"Bi2112":Bi2112_mask,"All211":Bi2111_mask+Bi2112_mask}
        
        if(verbose==True or self.verbose==True):
            plt.figure(figsize=(12,5))
            plt.plot(x, self.sum_spec,"k.",label='data')
            plt.plot(x, sum_pdf,'b',alpha=0.3,label="sum fit")
            plt.plot(x, Po218_pdf, label='Po218=%.1f'%numpy.sum(Po218_pdf))
            plt.plot(x, Po216_pdf, label='Po216=%.1f'%numpy.sum(Po216_pdf))
            plt.plot(x, Po215_pdf, label='Po215=%.1f'%numpy.sum(Po215_pdf))
            plt.plot(x, Po214_pdf, label='Po214=%.1f'%numpy.sum(Po214_pdf))
            #plt.plot(x, Po212_pdf, label='Po212=%.1f'%numpy.sum(Po212_pdf))
            plt.plot(x, Bi2121_pdf, label='Bi2121=%.1f'%numpy.sum(Bi2121_pdf))
            plt.plot(x, Bi2122_pdf, label='Bi2122=%.1f'%numpy.sum(Bi2122_pdf))
            plt.plot(x, Bi2123_pdf, label='Bi2123=%.1f'%numpy.sum(Bi2123_pdf))
            plt.plot(x, Bi2111_pdf, label='Bi2111=%.1f'%numpy.sum(Bi2111_pdf))
            plt.plot(x, Bi2112_pdf, label='Bi2112=%.1f'%numpy.sum(Bi2112_pdf))            
            plt.annotate("Po212 ROI\nN=%d"%(NPo212),xy=(9,10))
            plt.xlim(5.5,9.5)
            plt.ylim(0,1.1*max((max(Po218_pdf),max(Po216_pdf),max(Po214_pdf),max(Bi2111_pdf))))
            plt.legend()
            
            plt.figure(figsize=(12,5))
            plt.plot(x, self.sum_spec,"k.",alpha=0.5,label="Data")
            plt.plot(x, sum_pdf,"b",alpha=0.5,label="Sum")
            #plt.plot(x, Po210_pdf,"r",label="Po210")
            plt.plot(x, Po218_pdf,"r",label="Po218")
            plt.plot(x, Bi2121_pdf,"g",label="Bi212_1")
            plt.plot(x, Bi2122_pdf,"orange",label="Bi212_2")
            plt.plot(x, Bi2123_pdf,"m",label="Bi212_3")
            plt.plot(x, Bi2112_pdf, label='Bi2112=%.1f'%numpy.sum(Bi2112_pdf)) 
            plt.legend()
            plt.xlim(5.6,6.3)
            plt.ylim(-0.5,1.1*max(self.sum_spec*numpy.where(x>5.6,1,0)*numpy.where(x<6.3,1,0)))
            plt.title("Po218 and Bi212 alpha peaks fit")

            if('Bi211' in self.alpha_list):
                plt.figure(figsize=(12,5))
                plt.plot(x, self.sum_spec,"k.",alpha=0.5,label="Data")
                plt.plot(x, sum_pdf,"b",alpha=0.5,label="Sum")
                #plt.plot(x, Po210_pdf,"r",label="Po210")
                plt.plot(x, Po218_pdf,"r",label="Po218")
                plt.plot(x, Bi2121_pdf,"g",label="Bi212_1")
                plt.plot(x, Bi2122_pdf,"orange",label="Bi212_2")
                plt.plot(x, Bi2123_pdf,"m",label="Bi212_3")
                plt.plot(x, Bi2111_pdf, label='Bi2111=%.1f'%numpy.sum(Bi2111_pdf))
                plt.plot(x, Bi2112_pdf, label='Bi2112=%.1f'%numpy.sum(Bi2112_pdf))
                plt.plot(x, Po215_pdf, label='Po215=%.1f'%numpy.sum(Po215_pdf))
                plt.legend()
                plt.xlim(6.2,7.5)
                plt.ylim(-0.5,1.1*max(max(Bi2111_pdf),max(Bi2112_pdf),max(Po215_pdf)))
                plt.title("Po218 and Bi212 alpha peaks fit")

            plt.figure(figsize=(12,7))
            plt.plot(x, self.sum_spec/max(self.sum_spec),"k.",alpha=0.5,label="Data")
            plt.plot(x,sum_pdf/max(sum_pdf),'k',label="SUM")
            plt.plot(x,Po214_mask,label='Po214')
            plt.plot(x,Po216_mask,label='Po216')
            plt.plot(x,Po218_mask,label="Po218")
            plt.plot(x,Bi2121_mask,label="Bi212_1")
            plt.plot(x,Bi2122_mask,label="Bi212_2")
            plt.plot(x,Bi2123_mask,label="Bi212_3")
            plt.plot(x,Po212_mask,label='Po212')
            plt.plot(x,Po210_mask,label='Po210')
            plt.plot(x,Bi2111_mask,label="Bi211_1")
            plt.plot(x,Bi2112_mask,label="Bi211_2")
            plt.plot(x,Po215_mask,label="Po215")
            plt.xlim(4.5,9.3)
            plt.legend()
            plt.title("Probability Functions for Alpha Assignment")


    def compute_alpha_counts(self):
        """
        Get number of counts for each of the peaks for each time spectra.
        This uses the alpha-probability-densitiy-functions computed by the 
        make_lmfit_pdfs() method. 
        Alpha counts are then produced by multipling idata with each PDF.
        USEAGE: compute_alpha_counts()
        RESULT: alpha_counts{} and alpha_cph{} are populated per alpha in alpha_list
        """
        self.alpha_counts = {}
        self.alpha_cph = {}
        self.alpha_cps = {}
        
        for alpha in self.alpha_list:
            if alpha == "Po212":
                pdf = self.alpha_mask["All212"]
            elif alpha == 'Bi211':
                pdf = self.alpha_mask["All211"]
            else:
                pdf = self.alpha_mask[alpha]
            for i in numpy.arange(0,self.inum):
                if i==0: 
                    self.alpha_counts[alpha] = numpy.zeros(self.inum)
                    self.alpha_cph[alpha] = numpy.zeros(self.inum)
                    self.alpha_cps[alpha] = numpy.zeros(self.inum)
                self.alpha_counts[alpha][i] = numpy.sum(pdf * self.idata[i])
                self.alpha_cph[alpha][i] = self.alpha_counts[alpha][i] / self.ilivetime[i] *3600.0
                self.alpha_cps[alpha][i] = self.alpha_counts[alpha][i] / self.ilivetime[i] 
    
    def roi_count(self,chn_start,chn_stop):
        """
        I produce a list of the counts in each spectrum of the esc_run between two channels (inclusive).
        USEAGE: roi_counts(chanel_start, channel_stop)
        Functionally: [counts.append(numpy.sum(spec[chn_start:chn_stop+1])) for spec in idata]
        """
        counts = []
        for spec in self.idata:
            counts.append(numpy.sum(spec[chn_start:chn_stop+1]))
        return counts


class fit_chain:
    """
    This class takes alpha-counts vs time, and determines the best initial values for the Bateman equations
    """
    def __init__(self, peak_fits, verbose=False):
        self.verbose = verbose
        # if verbose == True:
        #     print("Setting Verbose = True")
        #     self.verbose = True
        #     self.data = peak_fits.data
        self.idata = peak_fits.idata
        self.livetime = peak_fits.livetime
        self.ilivetime = peak_fits.ilivetime
        self.realtime = peak_fits.realtime
        self.irealtime = peak_fits.irealtime
        self.elapsed_time_sec = peak_fits.elapsed_time_sec
        self.istarttime = peak_fits.istarttime
        self.iendtime = peak_fits.iendtime
        # These 2 are needed for fitting
        self.ts = [(i-self.istarttime[0]).total_seconds() for i in self.istarttime]
        self.te = [(i-self.istarttime[0]).total_seconds() for i in self.iendtime]
        self.imidtime = peak_fits.imidtime
        self.nchan = peak_fits.nchan
        self.inum = peak_fits.inum
        self.sum_spec = peak_fits.sum_spec
        self.alpha_list = peak_fits.alpha_list
        self.esc_calib = peak_fits.esc_calib
        self.channel_energy = peak_fits.channel_energy
        self.alpha_mask = peak_fits.alpha_mask
        self.alpha_pdf = peak_fits.alpha_pdf
        self.lmfit_out = peak_fits.lmfit_out
        self.alpha_counts = peak_fits.alpha_counts
        self.alpha_cph = peak_fits.alpha_cph
        self.alpha_cps = peak_fits.alpha_cps
        self.rebined = False
        self.Po212_ROI = (8.25, 9.5)
        # Run these methods to get the decay chain constants
        self.get_decay_chains()
        self.get_U_chain_matrix()
        self.get_Th_chain_matrix()
        self.generate_alpha_pdfs()
        self.bin_idata()


    def bin_idata(self):
        """
        This function cleans up the idata to fit to our model
        Removes stuff from Po210 and lower energy
        Bins together the Po212 ROI into one channel at the peak. 
        """
        ROI = numpy.where(numpy.logical_and(self.channel_energy > self.Po212_ROI[0], \
                                            self.channel_energy < self.Po212_ROI[1]))[0]
        _bin_idata = numpy.copy(self.idata)
        _bin_idata[:,ROI] = 0
        _Po212_ROI_loc = numpy.where(self.channel_energy > decay_data['Po212'][0]['energy'])[0][0]
        _bin_idata[:,_Po212_ROI_loc] = numpy.sum(self.idata[:,ROI], axis=1)
        _Po210_mask = numpy.logical_not(numpy.logical_and(\
            self.channel_energy > decay_data['Po210'][0]['energy'],\
            self.alpha_pdf['Po210'] < 1e-5))
        _bin_idata[:,_Po210_mask] = 0
        self.idata_binned = _bin_idata


    def fit2D(self, IC=[1e6, 1.0, 1e13, .8, .3]):
        fitter = iminuit.Minuit(self.ComputeNLL, IC, name=("NRa","NRn","NTh","eff84","eff62"))
        fitter.errordef = iminuit.Minuit.LIKELIHOOD # Because we're using a NLL
        fitter.limits = [(0,None), (0,None), (0,None), (0.,1.), (0.,1.)]
        fitter.migrad()
        self.fit2D_out = fitter


    def ComputeNLL(self, v):
        model = self.data_model(v[0], v[1], v[2], v[3], v[4])
        mask = numpy.where(model > 0.0)
        nll = numpy.sum( model[mask] - self.idata_binned[mask] * numpy.log(model[mask]) )
        return nll
    

    def decay_chain_model_U(self, NRa226, NRn222): 
        # The chain for Rn222 is often out of equilibrium as Rn222 is introduced into the loop when setting up the assay
        N0_U = [NRa226, NRn222, 0, 0, 0, 0]
        
        # Calculate populations at those times and the decays in those intervals
        Nts = self.U_chain_pop(self.ts, N0_U)
        Nte = self.U_chain_pop(self.te, N0_U)

        # The decays per interval = (average number of atoms in a state)*lambda*dt
        decays_U = (numpy.multiply(( Nte + Nts )/2.0, self.U_chain_lambdas.T).T * self.ilivetime).T
        
        return decays_U


    def decay_chain_model_Th(self, NTh232): 
        # For Rn220 the chain is basically in equilibrium as soon as the assay is started
        lamb = self.Th_chain_lambdas.T[0]
        N0_Th = [NTh232, NTh232*lamb[0]/lamb[1], NTh232*lamb[0]/lamb[2], NTh232*lamb[0]/lamb[3], NTh232*lamb[0]/lamb[4], 0, 0, 0, 0, 0]

        # Calculate populations at those times and the decays in those intervals
        Nts_Th = self.Th_chain_pop(self.ts, N0_Th)
        Nte_Th = self.Th_chain_pop(self.te, N0_Th)

        # The decays per interval = (average number of atoms in a state)*lambda*dt
        decays_Th = (numpy.multiply(( Nte_Th + Nts_Th )/2.0, self.Th_chain_lambdas.T).T * self.ilivetime).T
        return decays_Th


    def data_model(self, NRa226, NRn222, NTh232, eff84, eff62):
        decays_U = self.decay_chain_model_U( NRa226, NRn222 ) 
        decays_Th = self.decay_chain_model_Th( NTh232 )
        #The returned array is the sum of all the PDF*decay_rates
        A =  numpy.outer(decays_U[:,2], self.Po218pdf*eff84) +  numpy.outer(decays_U[:,4], self.Po214pdf) + \
             numpy.outer(decays_Th[:,6], self.Po216pdf*eff62) +  numpy.outer(decays_Th[:,8], self.Po212pdf_bin)
        return A


    def U_chain_pop(self, t, N0):
        """
        N0    - a vector of initial populations for [Ra226, Rn222, Po218, Pb214, Bi214, Po214].
        t_arr - a vector of time stamps to use for the course of the data
        Models the decay chain of Uranium. This returns the number of counts
        for each isotope in the chain for each interval. N(t)[iso,interal].
        General solution to the problem is:
            [dN/dt] = [A][N] describes the chains
            [N(t)] = [V][Lambda][V^-1][N0]
            [V] = eigenvectors matrix
            [Lambda] = matrix.diag(exp(eigenvalues))
            decays = lambda * integral(N(t),t0,tf)
        """
        # We use self.decay_chain_U to construct the matrix A, this is built in init with get_decay_chains
        Nt = lambda t_eval,n0: numpy.dot(
                            numpy.dot(
                                numpy.dot(
                                    self.U_chain_evector, 
                                    numpy.diag(numpy.exp(self.U_chain_evalue*t_eval))
                                    ), 
                                numpy.linalg.inv(self.U_chain_evector)
                                ),
                            n0)
        N = numpy.zeros((len(t),len(self.U_chain_evalue)))
        for i,j in enumerate(t):
            N[i,:] = Nt(j,N0)
        return N


    def Th_chain_pop(self, t, N0):
        """
        N0    - a vector of initial populations for [Th232, Ra228, Ac228, Th228, Ra224, Rn220, Po216, Pb212, Bi212, Po212].
                                                        0      1      2      3      4      5      6      7      8      9
        t_arr - a vector of time stamps to use for the course of the data
        Models the decay chain of Uranium. This returns the number of counts
        for each isotope in the chain for each interval. N(t)[iso,interal].
        General solution to the problem is:
            [dN/dt] = [A][N] describes the chains
            [N(t)] = [V][Lambda][V^-1][N0]
            [V] = eigenvectors matrix
            [Lambda] = matrix.diag(exp(eigenvalues))
            decays = lambda * integral(N(t),t0,tf)
        """
        # We use self.decay_chain_U to construct the matrix A, this is built in init with get_decay_chains
        Nt = lambda t_eval,n0: numpy.dot(
                            numpy.dot(
                                numpy.dot(
                                    self.Th_chain_evector, 
                                    numpy.diag(numpy.exp(self.Th_chain_evalue*t_eval))
                                    ), 
                                numpy.linalg.inv(self.Th_chain_evector)
                                ),
                            n0)
        N = numpy.zeros((len(t),len(self.Th_chain_evalue)))
        for i,j in enumerate(t):
            N[i,:] = Nt(j,N0)
        return N


    def generate_alpha_pdfs(self):
        x = self.channel_energy
        gw = self.lmfit_out.params["GausW"]
        lw = self.lmfit_out.params["LornW"]
        self.Po218pdf = self.fun_gaus_lornz(x, 1, decay_data['Po218'][0]['energy'], gw, lw)
        self.Po214pdf = self.fun_gaus_lornz(x, 1, decay_data['Po214'][0]['energy'], gw, lw)
        self.Po216pdf = self.fun_gaus_lornz(x, 1, decay_data['Po216'][0]['energy'], gw, lw)
        self.Po212pdf = self.fun_gaus_lornz(x, decay_data['Bi212'][0]['BR'],decay_data['Po212'][0]['energy'],gw,lw) \
                +self.fun_gaus_lornz(x, decay_data['Bi212'][1]['BR'],decay_data['Bi212'][1]['energy'],gw,lw) \
                +self.fun_gaus_lornz(x, decay_data['Bi212'][2]['BR'],decay_data['Bi212'][2]['energy'],gw,lw) \
                +self.fun_gaus_lornz(x, decay_data['Bi212'][3]['BR'],decay_data['Bi212'][3]['energy'],gw,lw)
        self.Po218pdf = self.Po218pdf/numpy.sum(self.Po218pdf) # dont forget eff
        self.Po214pdf = self.Po214pdf/numpy.sum(self.Po214pdf)
        self.Po216pdf = self.Po216pdf/numpy.sum(self.Po216pdf) # dont forget eff
        self.Po212pdf = self.Po212pdf/numpy.sum(self.Po212pdf)
        # Modify the Po212 model to be a single point at the Po212 ROI
        Po212pdf_bin = numpy.copy(self.Po212pdf)
        ROI = numpy.where(numpy.logical_and(self.channel_energy > self.Po212_ROI[0], \
                          self.channel_energy < self.Po212_ROI[1]))
        Po212pdf_bin[ROI] = 0
        Po212pdf_bin[numpy.where(self.channel_energy > decay_data['Po212'][0]['energy'])[0][0]] = numpy.sum(self.Po212pdf[ROI])
        self.Po212pdf_bin = Po212pdf_bin


    def fun_gaus_lornz(self, X, alpha_A, alpha_e, gw, lw):
        Y = numpy.zeros(X.size)
        mask_gaus = numpy.where(X > alpha_e)
        mask_lorn = numpy.where(X <= alpha_e)
        Y[mask_gaus] = alpha_A * numpy.exp(-0.5*((X[mask_gaus]-alpha_e)/gw)**2.0)
        Y[mask_lorn] = alpha_A * (lw/2.)**2. / ((X[mask_lorn]-alpha_e)**2. + (lw/2.)**2.)
        return Y


    def rebin_uniform(self,n,remainder='cut'):
        """
        Rebins by combining adjacent bins in a uniform way by 'n' spectrum.
        n = number of spec to bin together
        remainder = ['cut','add']
        'cut' removes the remainder of spec that do not fit
        'add' adds the remainder to the last interval
        """
        if self.rebined:
            print("Already rebinned, warning!")
        rem = self.inum % n
        _inum = self.inum//n
        _idata = numpy.zeros((_inum, self.nchan))
        _irealtime,_istarttime,_iendtime, _ilivetime = [],[],[],[]
        _alpha_counts = {}
        for i in range(_inum):
            _idata[i,:] = numpy.sum(self.idata[i*n:(i+1)*n,:],axis=0)
            _irealtime.append( sum(self.irealtime[i*n:(i+1)*n]) )
            _istarttime.append( self.istarttime[i*n] )
            _iendtime.append( self.iendtime[(i+1)*n] )
            _ilivetime.append( sum(self.ilivetime[i*n:(i+1)*n]) )
        for a in self.alpha_counts.keys():
            _alpha_counts[a] = []
            for i in range(_inum):
                _alpha_counts[a].append(sum(self.alpha_counts[a][i*n:(i+1)*n]))
        if remainder == 'add':
            _idata[-1,:] = _idata[-1,:] + numpy.sum(self.idata[-rem:,:],axis=0)
            _irealtime[-1] = _irealtime[-1] + sum(self.irealtime[-rem:])
            _iendtime[-1] = self.iendtime[-1]
            _ilivetime[-1] = _ilivetime[-1] + sum(self.ilivetime[-rem:])
            for a in self.alpha_counts.keys():
                _alpha_counts[a][-1] =_alpha_counts[a][-1] + sum(self.alpha_counts[a][-rem:])
        self.rebined = True
        self.inum = _inum
        self.idata = _idata
        self.irealtime = numpy.array(_irealtime)
        self.istarttime = _istarttime
        self.iendtime = _iendtime
        self.ilivetime = _ilivetime
        self.imidtime = [_istarttime[i]+(_iendtime[i]-_istarttime[i])/2. for i in range(_inum)]
        self.elapsed_time_sec = [(_istarttime[i]-_istarttime[0]).total_seconds() for i in range(_inum)]
        self.ts = [(i-self.istarttime[0]).total_seconds() for i in self.istarttime]
        self.te = [(i-self.istarttime[0]).total_seconds() for i in self.iendtime]
        self.alpha_counts = _alpha_counts
        self.bin_idata()


    def get_decay_chains(self):
        """
        This code just assembles the decay chain information needed by the fitting model.
        Since there are no dater dependencies, this can be run in _init_ (and is).
        After running this self.decay_chain_U and self.decay_chain_Th are available.
        These are lists of dictionary objects, describing the main decay path, T12, alpha_energy, etc...
        """
        # Uranium chain:
        chain_start = 'Ra226'
        chain_end   = 'Po214'
        U_chain = [decay_data[chain_start][0]]
        U_chain[-1]['decay'] = chain_start
        while True:
            U_chain.append(decay_data[U_chain[-1]['daughter']][0])
            U_chain[-1]['decay'] = U_chain[-2]['daughter']
            if U_chain[-1]['decay'] == chain_end:
                break
        # Thorium chain:
        chain_start = 'Th232'
        chain_end   = 'Po212'
        Th_chain = [decay_data[chain_start][0]]
        Th_chain[-1]['decay'] = chain_start
        while True:
            Th_chain.append(decay_data[Th_chain[-1]['daughter']][0])
            Th_chain[-1]['decay'] = Th_chain[-2]['daughter']
            if Th_chain[-1]['decay'] == chain_end:
                break
        if self.verbose:
            print('Uranium decay_chain=')
            for i in U_chain:
                print(i)
            print('Thorium decay_chain=')
            for i in Th_chain:
                print(i)
        self.decay_chain_U = U_chain
        self.decay_chain_Th = Th_chain    


    def get_U_chain_matrix(self):
        """
        This just grabs data from isotopes table about the U chain for the diff'e'qs
        Adds attribute used in modeling U chain. 
        Runs in __init__ since this is all constants.
        """
        A = numpy.zeros((len(self.decay_chain_U),len(self.decay_chain_U)))
        decay_chain_lambdas = numpy.zeros((len(self.decay_chain_U),1))
        for i in range(len(self.decay_chain_U)):
            A[i,i] = -1*ln2/self.decay_chain_U[i]['T12'] # 1/sec
            decay_chain_lambdas[i] = ln2/self.decay_chain_U[i]['T12']
            if i+1<len(self.decay_chain_U):
                A[i+1,i] = ln2/self.decay_chain_U[i]['T12']
        # Get eigenvalues and vectors
        self.U_chain_matrix = A
        evalue,evector = numpy.linalg.eig(A)
        self.U_chain_evector = evector
        self.U_chain_evalue  = evalue
        self.U_chain_lambdas = decay_chain_lambdas


    def get_Th_chain_matrix(self):
        """
        This just grabs data from isotopes table about the Th chain for the diff'e'qs
        Adds attribute used in modeling Th chain. 
        Runs in __init__ since this is all constants.
        """
        A = numpy.zeros((len(self.decay_chain_Th),len(self.decay_chain_Th)))
        decay_chain_lambdas = numpy.zeros((len(self.decay_chain_Th),1))
        for i in range(len(self.decay_chain_Th)):
            A[i,i] = -1*ln2/self.decay_chain_Th[i]['T12'] # 1/sec
            decay_chain_lambdas[i] = ln2/self.decay_chain_Th[i]['T12']
            if i+1<len(self.decay_chain_Th):
                A[i+1,i] = ln2/self.decay_chain_Th[i]['T12']
        # Get eigenvalues and vectors
        self.Th_chain_matrix = A
        evalue,evector = numpy.linalg.eig(A)
        self.Th_chain_evector = evector
        self.Th_chain_evalue  = evalue
        self.Th_chain_lambdas = decay_chain_lambdas



class sim_esc:
    """
    Creates simulated data for an ESC run

    pydan.eim_esc(N0_U = [1e7,0], N0_Th=[1e4,10,0], eff_drift = 0.80, dt=3600, inum=350, livetime_var = True, 
                 N0Po210=1e6, nchan=1024, esc_cal=[61.234, -10.123], t0 = datetime.datetime(2021,9,10,11,12,13)
    Initial conditions:
    N0_U = [Ra226, Rn222]
    N0_Th = [Th228, Ra224, Rn220]
    eff_drift = drift efficiency for ions
    dt = interval times per spectrum
    inum = number of intervals
    livetime_var = toggle if livetimes should be slightly random
    N0Po210 = diode Po210 accumulation
    nchan = number of channels in a spectra
    esc_cal = used to determine the energy of a channel in MeV
    t0 = calendar time for the simulated events

    """
    def __init__(self, N0_U = [1e7,0], N0_Th=[1e4,10,0], eff_drift = 0.80, dt=3600, inum=350, livetime_var = True, 
                 N0Po210=1e6, nchan=1024, esc_cal=[61.234, -10.123], t0 = datetime.datetime(2021,9,10,11,12,13)):
        self.inum = inum
        self.N0_U = N0_U
        self.N0_Th = N0_Th
        self.N0Po210 = int(N0Po210)
        self.eff_drift = eff_drift
        self.dt = dt
        self.nchan = nchan
        self.esc_cal = esc_cal
        self.chn_ene = numpy.arange(0,nchan)*esc_cal[0] + esc_cal[1]
        self.idata = numpy.zeros((inum, nchan))
        self.ilivetime = numpy.ones(inum)*dt - livetime_var*numpy.abs(numpy.random.normal(0,1,inum))
        self.irealtime = numpy.ones(inum)*dt
        self.realtime = (numpy.arange(inum)+1)*dt
        # self.livetime = peak_fits.livetime
        # self.ilivetime = peak_fits.ilivetime
        # self.realtime = peak_fits.realtime
        # self.irealtime = peak_fits.irealtime
        # self.elapsed_time_sec = peak_fits.elapsed_time_sec
        # self.istarttime = peak_fits.istarttime
        # self.iendtime = peak_fits.iendtime
        # self.imidtime = peak_fits.imidtime
        # self.nchan = peak_fits.nchan
        # self.inum = peak_fits.inum
        # self.sum_spec = peak_fits.sum_spec
        # self.alpha_list = peak_fits.alpha_list
        # self.esc_calib = peak_fits.esc_calib
        # self.alpha_mask = peak_fits.alpha_mask
        # self.alpha_pdf = peak_fits.alpha_pdf
        # self.alpha_counts = peak_fits.alpha_counts
        # self.alpha_cph = peak_fits.alpha_cph
        # self.alpha_cps = peak_fits.alpha_cps

    def approx_binomial(self, n, p, size=None):
        gaussian = numpy.random.normal(n*p, numpy.sqrt(n*p*(1-p)), size=size)
        # Add the continuity correction to sample at the midpoint of each integral bin.
        gaussian += 0.5
        if size is not None:
            binomial = gaussian.astype(numpy.int64)
        else:
            # scalar
            binomial = int(gaussian)
        return binomial

    def build_spectra(self,f=60):
        """
        f is a reduction factor for interval time dt.
        nominal value of 60 means a simulation is run once a min for a 1 hour dt. 
        """
        ed = self.eff_drift
        mca = numpy.zeros((self.inum,self.nchan))
        N0_U = numpy.array([self.N0_U[0], self.N0_U[1], 0,0,0,0, self.N0Po210], dtype=numpy.int64)
        self.U_chain = ['Ra226', 'Rn222', 'Po218', 'Pb214', 'Bi214', 'Po214', 'Po210']
        U_A = numpy.array([
              ln2/(decay_data['Ra226'][0]['T12']),
              ln2/(decay_data['Rn222'][0]['T12']),
              ln2/(decay_data['Po218'][0]['T12']),
              ln2/(decay_data['Pb214'][0]['T12']),
              ln2/(decay_data['Bi214'][0]['T12']),
              ln2/(decay_data['Po214'][0]['T12']),
              ln2/(decay_data['Po210'][0]['T12'])
              ])
        N0_Th = numpy.array([self.N0_Th[0], self.N0_Th[1], self.N0_Th[2], 0,0,0], dtype=numpy.int64)  
        self.Th_chain = ['Th228', 'Ra224', 'Rn220', 'Po216', 'Pb212', 'Bi212']
        Th_A = numpy.array([
               ln2/(decay_data['Th228'][0]['T12']),
               ln2/(decay_data['Ra224'][0]['T12']),
               ln2/(decay_data['Rn220'][0]['T12']),
               ln2/(decay_data['Po216'][0]['T12']),
               ln2/(decay_data['Pb212'][0]['T12']),
               ln2/(decay_data['Bi212'][0]['T12'])
               ])
        N_U = numpy.zeros((self.inum,7), dtype=numpy.int64)
        N_U[0,:] = N0_U
        iN_U = numpy.zeros((self.inum,7), dtype=numpy.int64)
        N_Th = numpy.zeros((self.inum,6), dtype=numpy.int64)
        N_Th[0,:] = N0_Th
        iN_Th = numpy.zeros((self.inum,6), dtype=numpy.int64)
        dN_U = numpy.zeros(7, dtype=numpy.int64)
        dN_Th = numpy.zeros(6, dtype=numpy.int64)
        for i in range(self.inum):
            for t in range(int(self.dt/f)):
                # Uranium
                dN_U[:] = 0
                for d in range(7):
                    if N_U[i,d] > int(1e9):
                        dN_U[d] = self.approx_binomial(N_U[i,d],min(U_A[d]*f,1))
                    else:
                        dN_U[d] = numpy.random.binomial(N_U[i,d],min(U_A[d]*f,1))
                N_U[i,:] -= dN_U
                iN_U[i,:] += dN_U
                dN_U[-1]=0
                N_U[i,:] += numpy.roll(dN_U,1)
                # Thorium
                dN_Th[:] = 0
                for d in range(6):
                    if N_Th[i,d] > int(1e9):
                        dN_Th[d] = self.approx_binomial(N_Th[i,d],min(Th_A[d]*f,1))
                    else:
                        dN_Th[d] = numpy.random.binomial(N_Th[i,d],min(Th_A[d]*f,1))
                N_Th[i,:] -= dN_Th
                iN_Th[i,:] += dN_Th
                dN_Th[-1]=0
                N_Th[i,:] += numpy.roll(dN_Th,1)
            if(i+1<self.inum):
                N_U[i+1,:] = N_U[i,:]
                N_Th[i+1,:] = N_Th[i,:]

        self.Nt_U = N_U
        self.dNt_U = iN_U
        self.Nt_Th = N_Th
        self.dNt_Th = iN_Th


    def diode_out(self, alpha_energy):
        # Diode properties
        h = 0.56 #um - dead layer thickness
        dEdX = 0.11  #MeV/um (energy loss per distance traveled in the diode)
        gauss_sigma = 0.009 # Energy resolution of the detector
        # Choose a random direction for the alpha particle in spherical coordinates
        theta = numpy.random.random() 
        if theta >= 0.5: # does the alpha go into the diode or away from it??
            return 0
        phi = numpy.acos(2.*numpy.random.random() - 1.)
        #The length the track is in the silicone
        L = alpha_energy/dEdX
        # the dead layer wont make detectable energy
        L_dead = h/math.sin(phi)
        #Energy remaining to deposit in active layer
        E_dep = (L-L_dead)*dEdX
        # Smear the energy deposit by gaussian energy resolution
        E_dep_smear = numpy.random.normal(E_dep,gauss_sigma,1)[0]
        return int(math.floor((E_dep_smear*self.esc_cal[0]-self.esc_cal[1])))
                


# --oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo--
#                                                            JUNK
# --oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo--

# --oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo--
#                                                            JUNK
# --oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo--

# --oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo--
#                                                            JUNK
# --oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo--
class junk:
    def __init__(self):
        pass
    
    def initial_conditions_input(self, N0_vec_U, N0_vec_Th=None):
        """
        N0_vec_U = numpy.array([1e7,0,0,0,0,0]) # Ra226, Rn222, Po218, Pb214, Bi214, Po214
        N0_vec_Th = numpy.array([1e4,10,0,0,0,0,0]) # Th228, Ra224, Rn220, Po216, Pb212, Bi212+Po212, Pb208
        """
        t = [(self.imidtime[i]-self.imidtime[0]).total_seconds() for i in range(self.inum)]
        Nt_U = lambda t,n0: numpy.dot(numpy.dot(numpy.dot(
                            self.U_chain_evector, numpy.diag(numpy.exp(self.U_chain_evalue*t))), 
                            numpy.linalg.inv(self.U_chain_evector)),
                            n0)
        N_U = numpy.array([Nt_U(i,N0_vec_U) for i in t])
        A_U = numpy.dot(N_U,numpy.flip(numpy.diag(-self.U_chain_evalue)))
        if N0_vec_Th != None:
            Nt_Th = lambda t,n0: numpy.dot(numpy.dot(numpy.dot(
                                self.Th_chain_evector, numpy.diag(numpy.exp(self.Th_chain_evalue*t))), 
                                numpy.linalg.inv(self.Th_chain_evector)),
                                n0)   
            N_Th = numpy.array([Nt_Th(i,N0_vec_Th) for i in t])
            A_Th = numpy.dot(N_Th,numpy.flip(numpy.diag(-self.Th_chain_evalue)))
        
        plt.subplots(2,2,figsize=(10,8))
        plt.subplot(2,2,1)
        plt.plot(t,self.alpha_cps['Po218'],'.')
        plt.plot(t,A_U[:,2],label='Po218')
        plt.title('Po218')
        plt.ylabel('Activity (cps)')
        plt.subplot(2,2,2)
        plt.plot(t,self.alpha_cps['Po214'],'.')
        plt.plot(t,A_U[:,5],label='Po214')
        plt.title('Po214')
        plt.subplot(2,2,3)
        plt.plot(t,self.alpha_cps['Po216'],'.')
        if N0_vec_Th != None: plt.plot(t,A_Th[:,3],label='Po216')
        plt.title('Po216')
        plt.ylabel('Activity (cps)')
        plt.xlabel('Interval')
        plt.subplot(2,2,4)
        plt.plot(t,self.alpha_cps['Po212'],'.')
        if N0_vec_Th != None: plt.plot(t,A_Th[:,5]*4.0,label='Bo212')
        plt.title('Po212+Bi212')
        plt.xlabel('Interval')
        plt.tight_layout()

    def fit_U_chain(self, custom_eff = None):
        """
        Fit on U chain, with floating parameters for Ra226, Rn222, Po218, Pb214, Bi214.
        If no optional arguments are given this fits the counts only.
        custom_eff = tuple of efficiencies to use for (drift, charge_fraction, diode)
        if you want to float any of these values then append boolians in same order, 
        so len(custom_eff) must be either 3 or 6. 
        """
        # Calculate the initial values from a simple model
        N0_initial = self.initial_conditions_estimate_U()
        # Initialize lmfit parameters
        parms = lmfit.Parameters()
        for i,a in enumerate(self.decay_chain_U):
            if a['decay'] in ['Po214','Pb210']:
                continue
                #parms.add(a['decay'], value=0, vary=False, min=0.)
            else:
                parms.add(a['decay'], value=N0_initial[i], vary=True, min=0.)
        if custom_eff != None:
            if len(custom_eff) == 3:
                parms.add('drift_eff', value = custom_eff[0], vary=False)
                parms.add('charge_eff', value = custom_eff[1], vary=False)
                parms.add('diode_eff', value = custom_eff[2], vary=False)
            elif len(custom_eff) == 6:
                parms.add('drift_eff', value = custom_eff[0], vary = custom_eff[3], min = .01)
                parms.add('charge_eff', value = custom_eff[1], vary = custom_eff[4], min = .01)
                parms.add('diode_eff', value = custom_eff[2], vary = custom_eff[5], min = .01)
            else:
                #print "unknown parameter: ", custom_eff
                pass
        result = lmfit.minimize(self.chi2_parms, parms, nan_policy='omit')
        #final = self.alpha_counts[alpha] + result.residual
        lmfit.report_fit(parms)


    def chi2_parms(self, parms):
        """
        This is used as a function to minimize, chi^2
        """
        N0 = []
        # Unpack values from parms
        for i,a in enumerate(self.decay_chain_U):
            if a['decay'] in parms.keys():
                N0.append(parms[a['decay']].value)
            else:
                N0.append(0)
        # Get # alphas from model and initial conditions guess
        model = self.U_chain_rate(N0)
        # Calculate chi2 for data (Uranium chain)
        chi2 = {}
        chi2_test = numpy.array([])
        chi2_tot = 0
        for alpha in ['Po214','Po218']:
            for i,a in enumerate(self.decay_chain_U):
                if self.decay_chain_U[i]['decay'] == alpha:
                    ialpha = i
                    break
            chi2[alpha] = (model[ialpha] - self.alpha_counts[alpha]) / (model[ialpha])**.5
            chi2_tot += numpy.sum((model[ialpha] - self.alpha_counts[alpha]) / (model[ialpha])**.5)
            chi2_test = numpy.append(chi2_test,(model[ialpha] - self.alpha_counts[alpha]) / (model[ialpha])**.5)
        #print(chi2)
        print(chi2_tot)
        return chi2_test

    def initial_conditions_estimate_U(self):
        """
        Guesses the initial concentrations of Rn222, Ra226 based on alpha counts without fitting.
        Alpha counting needs to be performed before this step!
        This uses a guess of count_eff_U to relate data to the number of actual atoms in the system.
        """
        # Fit a naive function of exponential decay and exponential growth p1*exp(-lt)+p2(1-exp(-lt))
        fun = lambda t,Rn0,Ra0: Rn0*numpy.exp(-t*ln2/decay_data['Rn222'][0]['T12']) + Ra0*(1-numpy.exp(-t*ln2/decay_data['Ra226'][0]['T12']))
        popt,pcov = scipy.optimize.curve_fit(fun, self.elapsed_time_sec, self.alpha_cps['Po218'])
        # Orginize the return into an array of inital values
        N0 = numpy.zeros(len(self.decay_chain_U))
        for i,alpha in enumerate(self.decay_chain_U):
            if alpha['decay'] == 'Rn222':
                if popt[0]>0:
                    N0[i] = popt[0]/(3600.*24.) / (ln2/alpha['T12'])
            if alpha['decay'] == 'Ra226':
                if popt[1]>0:
                    N0[i] = popt[1]/(3600.*24.) / (ln2/alpha['T12'])
        # Tons of verbose output !!!!!!
        if self.verbose:
            print("initial_conditions_estimate_U:")
            print(" Fit Rn0*exp(-t/tau)+Ra0*(1-exp(-t/tau) to Po218")
            print("  Rn0 = %.2e Bq"%popt[0])
            print("  Ra0 = %.2e Bq"%popt[1])
            print(" bin_width ~ %d sec"%self.irealtime[0])
            print(" CovMatrix = ", pcov)
            if min(popt)<0:
                print(" Setting negative fit values to zero")
            print(" Initial guess populations is (in atoms):")
            for i,alpha in enumerate(self.decay_chain_U):
                print("   %s: %d,%.2e dpd"%(alpha['decay'],N0[i],N0[i]*ln2/(decay_data[alpha['decay']][0]['T12']/3600./24.)))
            leg = []
            model = self.U_chain_rate(N0)
            chi2 = {}
            for alpha in self.alpha_counts.keys():
                if alpha in ['Po210','Po212','Po216']: continue
                for i,a in enumerate(self.decay_chain_U):
                    if a['decay'] == alpha:
                        ialpha = i
                        break
                #yerror = numpy.zeros((2,self.inum))
                #tmp = scipy.stats.poisson.interval(0.682,self.alpha_counts[alpha])
                #yerror[0,:] = numpy.array(self.alpha_counts[alpha]) - tmp[0]
                #yerror[1,:] = tmp[1] - numpy.array(self.alpha_counts[alpha])
                plt.plot(self.elapsed_time_sec, self.alpha_counts[alpha], 'o', label='%s data'%alpha)
                leg.append('%s data'%alpha)
                plt.plot(self.elapsed_time_sec, model[ialpha], label='%s model'%alpha)
                leg.append('%s fit'%alpha)
                chi2[alpha] = (self.alpha_counts[alpha] - model[ialpha])**2. / model[ialpha]
            leg = plt.legend(loc=1, borderaxespad=0.)
            leg.get_frame().set_alpha(0.5)
            plt.xlabel("Elapsed Time (sec)")
            plt.ylabel("Counts Per Day")
            plt.title('Initial estimate (U-chain) [A1*exp(-t/tau)+A2(1-exp(-t/tau))]')
            plt.show()
            print("Calculating Chi^2 of estimate:")
            for k in chi2.keys():
                print('  %s Chi2 = %.2f/(%d-1) = %.2f'%(k,numpy.sum(chi2[k]),len(chi2[k]), numpy.sum(chi2[k])/(len(chi2[k])-1)))
        return N0  



    def smart_guess_peaks(self, big_peak_thresh = 0.5, med_peak_thresh = 0.05):
        """
        Tries to guess peaks based on number of peaks, and linear energy scale
        smart guess starts by assuming U238 spectrum...
        """
        parms = None

        big_peak_h = big_peak_thresh * max(self.sum_spec)
        med_peak_h = med_peak_thresh * max(self.sum_spec)
        big_peaks, med_peaks = [], []
        peaks_ordered = []
        if self.verbose: 
            print("PeakPos\tHeight\tLorenzW\tGaussW")
        for p0 in self.initial_peaks:
            p0l,p0g = self.guess_sigmas(p0)
            if self.verbose:
                print("%d\t%d\t%s\t%s"%(p0,self.sum_spec[p0],p0l,p0g))
            if None in (p0l,p0g):
                continue
            # Sometimes the first peak in an uncropped spectrum is the betas.
            # This has a radically different shape than the other peaks
            if (p0g > 1.5*p0l and self.sum_spec[p0] > med_peak_h) or p0g > 8.:
                print("SMRT GUESS: Peak at %d likley beta! Skipping it"%p0)
                continue
            peaks_ordered.append((p0,self.sum_spec[p0]))
            if self.sum_spec[p0] >= big_peak_h:
                big_peaks.append(p0)
            if self.sum_spec[p0] >= med_peak_h and self.sum_spec[p0] < big_peak_h:
                med_peaks.append((p0,self.sum_spec[p0]))
        big_peaks.sort()
        med_peaks.sort()
        peaks_ordered.sort(key=lambda k: k[1], reverse=True)
        if self.verbose: print("Big Peaks = ", big_peaks)
        if self.verbose: print("Med Peaks",med_peaks)
        if self.verbose: print("Peaks Ordered",peaks_ordered)
        print(peaks_ordered[0][0])
        
        if len(big_peaks)+len(med_peaks) >= 3:
            # Lets try taking the biggest 3 peaks and assume the spectrum is U238
            parms,chi2pdf = self.linear_energy_fit([peaks_ordered[0][0],peaks_ordered[1][0],peaks_ordered[2][0]],
                                                   ['Po210','Po218','Po214'])
            if self.verbose: print(parms,chi2pdf)

        if len(big_peaks)+len(med_peaks) == 2:
            # Lets assume the peaks are Po214 and Po218 I guess
            parms,chi2pdf = self.linear_energy_fit([peaks_ordered[0][0],peaks_ordered[1][0]],['Po218','Po214'])
            if self.verbose: print(parms,chi2pdf)

        if parms == None:
            print("SMRT GUESS is not smart enough to figure this out, yet")

        print("Parms",parms)
        if parms != None: # and chi2pdf < 1:
            print("SMRT GUESS: going with this calibration")
            chns = numpy.arange(0,self.sum_spec.size)
            # This is just for makeing a plot
            if self.verbose:
                plt.subplot(2,1,1)
                plt.plot(self.sum_spec)
                plt.xlim(0,self.sum_spec.size)
                plt.xlabel('Channel #')
                plt.ylabel('Counts')

                plt.title('Linear Energy Fit y=%0.3fx+%0.3f'%(parms[0],parms[1]))
                plt.subplot(2,1,2)
                for i,alpha in enumerate(self.alpha_list):
                    x = decays[alpha][0]['energy']
                    y = max(self.sum_spec)
                    plt.text(x,y,alpha,rotation='vertical')
                    plt.vlines(x,0,max(self.sum_spec),colors='g',linestyles='dashed',label=alpha)
                x = (chns - parms[1])/parms[0]
                plt.plot(x,self.sum_spec)
                plt.xlim(4,10)
                plt.title('Smart Guess Peaks')
                plt.xlabel('Energy (MeV)')
                plt.ylabel('Counts')
                plt.show()
                
            # Save parameters and calibrated channel energy array to self
            self.energy_parms = parms
            self.chn_energy   = (chns - parms[1])/parms[0]
            self.energy_parms_chi2pfd = chi2pdf
            self.smart_peaks  = {}
            for alpha in self.alpha_list:
                #print alpha,decays[alpha][0]
                self.smart_peaks[alpha] = (int(numpy.polyval(self.energy_parms,decays[alpha][0]['energy'])))
    
    
    def smart_fit_peaks(self):
        """
        Rather than fit all the peaks which initial_find_peaks finds, use the smart_guess_peaks
        to fit the peaks that correspond to alphas
        """
        ## TODO: THE RESOLUTION IS PROBABLY NOT INDEPENDENT! Make methos w/ single resolution parm?
        alpha_peak_chns = []
        self.alpha_fit_parameters = {} # Try to orginize the fit into a list of dict objects
        for alpha in self.alpha_list:  #TODO: THIS FITS ALL ALPHAS?!?!
            print(decays[alpha][0])
            #alpha_peak_chns.append(int(numpy.polyval(self.energy_parms,decays[alpha][0]['energy'])))
            self.alpha_fit_parameters[alpha] = []
        #print "Chn peaks:",alpha_peak_chns
        self.smart_parameters  = []
        self.smart_param_bounds = []
        #for i,p in enumerate(alpha_peak_chns):
        for alpha in self.alpha_list:
            peak_chn = self.smart_peaks[alpha]
            lw,gw = self.guess_sigmas(peak_chn)
            amplitude = self.sum_spec[peak_chn]
            self.smart_parameters += [amplitude, peak_chn, gw, lw]
            #self.sum_spec
            self.smart_param_bounds += [(amplitude*0.5,amplitude*1.25), (peak_chn-1.,peak_chn+1.), (gw*0.5,gw*2.),(lw*0.5,lw*2.0)]
        print('Initials:', self.smart_parameters)
    
        # SCIPY Method
        self.smart_fit_result = scipy.optimize.minimize(self.multi_peak_nll,self.smart_parameters,method='L-BFGS-B',
                bounds=self.smart_param_bounds,tol=0.0005,options={'disp':True})
        
        #print self.smart_fit_result
        for i,alpha in enumerate(self.alpha_list):
            self.alpha_fit_parameters[alpha] = self.smart_fit_result.x[i*4:i*4+4]
            print("initial:",self.smart_parameters[i*4:i*4+4])
            print("Fit:    ",self.smart_fit_result.x[i*4:i*4+4])
        
        # Make PDF of peaks
        if self.verbose: print("Making PDF's of fit peaks")
        self.peak_pdfs = {}
        for ia,alpha in enumerate(self.alpha_fit_parameters.keys()):
            self.peak_pdfs[alpha] = self.fitfun_gauss_lorentz(self.alpha_fit_parameters[alpha])

        # We dont want to use the tails too much in assigning peaks, so small tails are zeroed
        for alpha in self.peak_pdfs.keys():
            pdf = self.peak_pdfs[alpha]
            pdf[pdf/pdf.max() < 1.e-4] = 0
            self.peak_pdfs[alpha] = pdf
             
        if self.verbose:
            print("SMRT FIT PARAMETERS:")
            print(self.smart_fit_result)
            plt.plot(self.sum_spec)
            leg = []
            for alpha in self.peak_pdfs.keys():
                plt.plot(self.peak_pdfs[alpha])
                leg.append(alpha)
            plt.legend(['data']+leg)
            plt.title('Smart Fit Peaks')
            plt.xlabel('Channel #')
            plt.yscale('log')
            plt.show()

      
    def initial_fit_peaks(self):
        """
        Fits peaks based on initial position guess (initial_find_peaks)
        Performs NLL minimization based on model of sum of gauss_lorentz
        """
        #parameter_order ['Amp','Center','Gaus','Lorentz']
        self.initial_parameters  = []
        self.initial_param_bounds = []
        #self.par_initial = []
        #self.par_bounds  = []
        for i,p in enumerate(self.initial_peaks):
            lw,gw = self.guess_sigmas(p)
            amplitude = self.sum_spec[p]
            if 'gsig' in self.esc_initials.keys():
                gsig = self.esc_initials['gsig']
            else: gsig = gw
            if 'lsig' in self.esc_initials.keys():
                lsig = self.esc_initials['lsig']
            else: lsig = lw
            self.initial_parameters += [amplitude, p, gsig, lsig]
            self.sum_spec
            self.initial_param_bounds += [(.25*p,2.*p), (p-1.,p+1.), (lw*0.5,gw*2.0),(lw*0.5,lw*2.0)]
        print('Initials:', self.initial_parameters)
        self.ret1 = scipy.optimize.minimize(self.multi_peak_nll,self.initial_parameters,method='L-BFGS-B',
                bounds=self.initial_param_bounds,tol=0.000005,options={'disp':True})
        #self.ret1 = scipy.optimize.minimize(self.multi_peak_nll,self.initial_parameters,method='BFGS',options={'disp':True})
        #self.ret1 = scipy.optimize.minimize(self.multi_peak_nll,self.initial_parameters,options={'disp':True})
    
    
    def peak_assign_manual(self, iso1, chn1, iso2, chn2): #Po210=None, Po212=None, Po214=None, Po216=None, Po218=None
        """
        This requires four arguments, (isotope1, channel1, isotope2, channel2) to set the energy scale
        Isotopes needs to be one of ['Po210','Po212','Po214','Po216','Po218']
        """
        print("User setting peak positions/energy scale:")
        parms,chi2pdf = self.linear_energy_fit([chn1,chn2],[iso1,iso2])
        if self.verbose: print(parms,chi2pdf)
        # Save parameters and calibrated channel energy array to self
        chns = numpy.arange(0,self.sum_spec.size)
        # This is just for makeing a plot
        if self.verbose:
            plt.subplot(2,1,1)
            plt.plot(self.sum_spec)
            plt.xlim(0,self.sum_spec.size)
            plt.xlabel('Channel #')
            plt.ylabel('Counts')

            plt.title('Linear Energy Fit y=%0.3fx+%0.3f'%(parms[0],parms[1]))
            plt.subplot(2,1,2)
            for i,alpha in enumerate(self.alpha_list):
                x = decays[alpha][0]['energy']
                y = max(self.sum_spec)
                plt.text(x,y,alpha,rotation='vertical')
                plt.vlines(x,0,max(self.sum_spec),colors='g',linestyles='dashed',label=alpha)
            x = (chns - parms[1])/parms[0]
            plt.plot(x,self.sum_spec)
            plt.xlim(4,10)
            plt.title('Smart Guess Peaks')
            plt.xlabel('Energy (MeV)')
            plt.ylabel('Counts')
            plt.show()
        self.energy_parms = parms
        self.chn_energy   = (chns - parms[1])/parms[0]
        self.energy_parms_chi2pfd = chi2pdf
        self.smart_peaks  = {}
        for alpha in self.alpha_list:
            print(alpha,decays[alpha][0])
            self.smart_peaks[alpha] = (int(numpy.polyval(self.energy_parms,decays[alpha][0]['energy'])))
        print("PEAK_ASSIGN_MANUAL: going with this calibration")


    def fit_peaks_lmfit(self, float_all = False):
        """
        Fits peak shape based on initial alpha peak position guesses.
        Uses LMFIT package to improve the way variables are correlated in fit. 
        LMFIT uses least-squares fitting technique. This function needs peak
        assignment to be done before it can run (uses self.alpha_peaks attribute).
        
        float_all=<bool> (optional) determines if each peak get to float the gauss/lorentz widths.
        """
        method_start_time = datetime.datetime.now()
        # NOTE: This function added crap to multi_peak_spec, so if you delete this
        # method, clean that up too!!
        # Trying to get a good idea of peak widths for initial values
        val_gaus = []
        val_laur = []
        val_height = []
        for alpha in self.alpha_list:
            lw, gw = self.guess_sigmas(self.smart_peaks[alpha])
            if None in (lw,gw): lw,gw = 10.,2.
            val_gaus.append(gw)
            val_laur.append(lw)
            val_height.append(self.sum_spec[self.smart_peaks[alpha]])
        gaus = val_gaus[val_height.index(max(val_height))]
        laur = val_laur[val_height.index(max(val_height))]
        if self.verbose:
            print("  Max peak alpha = %s"%self.alpha_list[val_height.index(max(val_height))])
            print("  Gaussian Width = %.2f"%gaus)
            print("  Laurentzian w  = %.2f"%laur)
        peak_fit_parms = lmfit.Parameters()
        for alpha in self.alpha_list:
            val_p0 = self.smart_peaks[alpha]
            min_p0 = max([0, val_p0-5])
            max_p0 = min([1024, val_p0+5])
            val_A0 = self.sum_spec[self.smart_peaks[alpha]]
            peak_fit_parms.add('%s_p0'%alpha, vary=True, value = val_p0, min=min_p0, max=max_p0)
            peak_fit_parms.add('%s_A0'%alpha, vary=True, value = val_A0, min = 0, max = max([val_A0*1.5,100]))
            if float_all == True:
                peak_fit_parms.add('%s_gw'%alpha, vary=True, value = gaus,   min = 1,  max = gaus*2.)
                peak_fit_parms.add('%s_lw'%alpha, vary=True, value = laur,   min = 1,  max = laur*2.)
        if float_all == False:
            peak_fit_parms.add('gw', vary=True, value = gaus,   min = 1,  max = gaus*2.)
            peak_fit_parms.add('lw', vary=True, value = laur,   min = 1,  max = laur*2.)
        # The residual function
        resid = lambda parms: (self.sum_spec - self.multi_peak_spec(parms))**2
        # The fitting call
        result = lmfit.minimize(resid, peak_fit_parms)
        self.peak_fit_parms = {}
        for alpha in self.alpha_list:
            if float_all == True:
                self.peak_fit_parms[alpha] = [
                    peak_fit_parms['%s_p0'%alpha].value,
                    peak_fit_parms['%s_A0'%alpha].value,
                    peak_fit_parms['%s_gw'%alpha].value,
                    peak_fit_parms['%s_lw'%alpha].value]
            else:
                self.peak_fit_parms[alpha] = [
                    peak_fit_parms['%s_p0'%alpha].value,
                    peak_fit_parms['%s_A0'%alpha].value,
                    peak_fit_parms['gw'].value,
                    peak_fit_parms['lw'].value]
        self.peak_pdfs = {}
        for alpha in self.alpha_list:
            if 'gw' in peak_fit_parms.keys() and 'lw' in peak_fit_parms.keys():
                peak_par = [peak_fit_parms['%s_A0'%alpha].value, peak_fit_parms['%s_p0'%alpha].value,
                            peak_fit_parms['gw'].value, peak_fit_parms['lw'].value]
            else:
                peak_par = [peak_fit_parms['%s_A0'%alpha].value, peak_fit_parms['%s_p0'%alpha].value,
                            peak_fit_parms['%s_gw'%alpha].value, peak_fit_parms['%s_lw'%alpha].value]
            self.peak_pdfs[alpha] = self.fitfun_gauss_lorentz(peak_par)
        method_end_time = datetime.datetime.now()
        print("fit_peaks_lmfit took %d sec"%(method_end_time - method_start_time).total_seconds())
        # Verbose output plus plots
        if self.verbose:
            print("fit_peaks_lmfit results:")
            lmfit.report_fit(peak_fit_parms)
            # make fit result subplot
            fig = plt.figure(figsize=(10,10))
            f_sum = plt.subplot(211)
            f_sum.plot(self.chn_energy, self.sum_spec, label='sum spec')
            f_sum.plot(self.chn_energy, self.multi_peak_spec(peak_fit_parms), 'k.', alpha=0.4, label='sum fit')
            for alpha in self.alpha_list:
                f_sum.plot(self.chn_energy, self.peak_pdfs[alpha], label='%s fit'%alpha)
            f_sum.set_xlim(4,10)
            f_sum.set_yscale('log')
            f_sum.set_title('Peak Fits')
            f_sum.set_ylim(bottom=1e-2)
            f_sum.grid()
            plt.legend(loc=1, borderaxespad=0.)
            # make residual subplot
            f_res = plt.subplot(212)
            f_res.plot(self.chn_energy, self.sum_spec - self.multi_peak_spec(peak_fit_parms))
            f_res.set_xlim(4,10)
            f_res.set_ylabel('Counts')
            f_res.set_title('Residule')
            f_res.grid()
            #final = self.sum_spec + result.residual
            #plt.plot(self.chn_energy,self.sum_spec)
            #plt.plot(self.chn_energy,final)
            plt.show()
        
    def brute_force_peaks(self,sig = None, force_fit_zero = False):
        """
        Here we take a brute force approach to find what kind of spectrum it can be
        Take all permutations of significant alpha emitters on the diode and try to fit them
        """
        # THIS IS NOT BEING USED RIGHT NOW
        import itertools
        #alpha_list = ['Po210','Po214','Po218','Po216','Po212'] #TODO finish adding chains
        results = []
        if sig == None: sig = 0.1
        significant_peaks = []
        for p0 in self.initial_peaks:
            if self.sum_spec[p0] >= sig*max(self.sum_spec):
                significant_peaks.append((p0,self.sum_spec[p0]))
        print("brute_force_peaks",significant_peaks)
        alpha_permutations = itertools.combinations(self.alpha_list,len(significant_peaks))
    
        if len(significant_peaks) < 3 or force_fit_zero:
            significant_peaks.append((0,0))
            significant_peaks.sort(key=lambda k: k[0])
            force_fit_zero = True

        for permute in alpha_permutations:
            alphas = list(permute[:])
            if force_fit_zero:
                alphas.append('Zero')
            #print alphas,significant_peaks
            parms,chi2pdf = self.linear_energy_fit(significant_peaks,alphas)
            results.append((chi2pdf,parms))
        results.sort(key=lambda k: k[0])
        print(results[0])
        if len(results)>=2:
            print(results[1])   

        
    def fit_single_nll(self,alpha,profile=False):
        """
        Fits a single alpha over time using minimize NLL method.
        Specify alpha as a string: 'Po218', etc
        """
        ## Does alpha_counts exist? If not no point in continuing...
        #if not hasattr(self,'alpha_counts'):
            #print "You need to assign and count alpha_counts before fitting"
            #return 0
        for i,a in enumerate(self.decay_chain_U):
            if a['decay'] == alpha:
                ialpha = i
                if self.verbose: print("%s has index %d"%(alpha,i))
                break
        
        N0_initial = self.initial_conditions_estimate_U()
        N0_bounds  = []
        for i in N0_initial:
            N0_bounds.append((0,i*3.))
        
        print("Before LL calc...", datetime.datetime.now().strftime('%H:%M:%S'))
        print("Alpha counts=",numpy.rint(self.alpha_counts[alpha]).astype(int))
        tmp = self.U_chain_rate(N0_initial)
        print("Initial Model Counts=",tmp)
        nll = lambda N0: -numpy.sum( -scipy.stats.poisson.logpmf(numpy.rint(self.alpha_counts[alpha]).astype(int), self.U_chain_rate(N0)[ialpha]) )
        res = scipy.optimize.minimize(nll, N0_initial, bounds=N0_bounds, method='TNC')#, options={'iprint':0})
        print("NLL minimization results = ", res)
        print("After LL calc...", datetime.datetime.now().strftime('%H:%M:%S'))
        
        # 1D profile scan of result
        if profile in self.alpha_list:
            # Find the ingex of the alpha we're profiling
            for i,a in enumerate(self.decay_chain_U):
                if a['decay'] == profile:
                    palpha = i
                    if self.verbose: 
                        print("Profiling over %s w/ index %d"%(profile,i))
                    break
            # Make profile
            if res.x[palpha] > 100:
                profile_var = numpy.linspace(res.x[palpha]*0.9,res.x[palpha]*1.1,30)
            else:
                profile_var = numpy.linspace(0,res.x[palpha]*2.,30)
            profile_nll = numpy.zeros(profile_var.size)
            profile_N0 = res.x
            for i,x in enumerate(profile_var):
                profile_N0[palpha] = x
                profile_nll[i] = nll(profile_N0)
            #print profile_var
            #print profile_nll
            plt.plot( profile_var, max(profile_nll) - profile_nll, 'o')
            plt.title('Profile of %s'%profile)
            plt.ylabel('NLL - max(NLL)')
            plt.xlabel('Initial %s atoms'%profile)
            #print "Close plot to continue..."
            plt.show()
        # 2D scan is done by specifying the two alphas to profile over in a list 
        if type(profile) == type([]):
            # Find the ingex of the alpha we're profiling
            n = 10
            for i,a in enumerate(self.decay_chain_U):
                if a['decay'] == profile[0]:
                    palpha1 = i
                    if self.verbose: print("Profiling over %s w/ index %d"%(profile[0],i))
                    break
            for i,a in enumerate(self.decay_chain_U):
                if a['decay'] == profile[1]:
                    palpha2 = i
                    if self.verbose: print("Profiling over %s w/ index %d"%(profile[1],i))
                    break
            profile_var1 = numpy.linspace(res.x[palpha1]*0.8,res.x[palpha1]*1.2,n)
            #profile_var2 = numpy.linspace(res.x[palpha2]*0.9,res.x[palpha2]*1.1,n)
            profile_var2 = numpy.linspace(-10,10,n)
            #print "profile1 %d-%d"%(res.x[palpha1]*0.9,res.x[palpha1]*1.1)
            #print "profile2 %d-%d"%(res.x[palpha2]*0.9,res.x[palpha2]*1.1)
            profile_nll = numpy.zeros((n,n))
            profile_N0 = res.x
            for i,x in enumerate(profile_var1):
                profile_N0[palpha1] = x
                for j,y in enumerate(profile_var2):
                    profile_N0[palpha2] = y
                    profile_nll[i,j] = nll(profile_N0)
            profile_nll = profile_nll.max() - profile_nll
            #print profile_nll
            plt.pcolormesh(profile_var1,profile_var2,profile_nll,cmap='jet')
            plt.colorbar()
            plt.show()


        


    
    def nll_top_U_chain_iminuit(self, Ra226_N0, Rn222_N0):
        """
        Fit using only Rn and Ra as floating parameters
        NLL = sum( (model_Po218 + model_Po214) - ( data_Po218*ln(model_Po218) + data_Po214*ln(model_Po214) ))
        """
        N0 = [Ra226_N0, Rn222_N0, 0., 0., 0., 0.]
        model = self.U_chain_rate(N0)
        data_Po218  = self.alpha_counts['Po218']
        data_Po214  = self.alpha_counts['Po214']
        NLL = numpy.sum( (model[2] + model[5]) - ( data_Po218*numpy.log(model[2]) + data_Po214*numpy.log(model[5]) ))
        return NLL
        
    def nll_top_U_chain_iminuit_floatdrift(self, Ra226_N0, Rn222_N0, coll_fac):
        """
        Fit using only Rn and Ra and a collection factor as floating parameters.
        Po218 has one oppertunity to collect, and Po214 has more
        NLL =numpy.sum( (model[2]*coll_fac + model[5]) - ( data_Po218*numpy.log(model[2]*coll_fac) + data_Po214*numpy.log(model[5]) ))
        """
        N0 = [Ra226_N0, Rn222_N0, 0., 0., 0., 0.]
        model = self.U_chain_rate(N0)
        data_Po218  = self.alpha_counts['Po218']
        data_Po214  = self.alpha_counts['Po214']
        NLL = numpy.sum( (model[2]*coll_fac + model[5]) - ( data_Po218*numpy.log(model[2]*coll_fac) + data_Po214*numpy.log(model[5]) ))
        return NLL
        
    def fit_U_chain_iminuit_chi2(self):
        """
        This uses iminuit to minimize the Chi2 defined by:
          chi2 = numpy.sum((model[ialpha] - self.alpha_counts[alpha])**2 / (self.alpha_counts[alpha]))
        We get the initial values of Rn and Ra from self.initial_conditions_estimate_U().
        Values are limited such that no value can be negative (but to do this upper limits were also necessary)
        Ra = [0,1e20], remaining limts are=[0,1e9].
        The NLL function is self.nll_U_chain_iminuit(Ra226_N0, Rn222_N0, Po218_N0, Pb214_N0, Po214_N0):
        """
        import iminuit
        N0_initial = self.initial_conditions_estimate_U()
        m = iminuit.Minuit(self.chi2_U_chain_iminuit, Ra226_N0 = N0_initial[0], Rn222_N0 = N0_initial[1], limit_Rn222_N0=(0., 2*N0_initial[1]), limit_Ra226_N0=(0., 1e20), limit_Po218_N0=(0., 1e9), limit_Pb214_N0=(0., 1e9), limit_Bi214_N0=(0., 1e9), print_level=1)
        m.print_param()
        m.migrad()
        #print 'parameters', m.parameters
        #print 'args', m.args
        #print 'value', m.values
        A.fit_result_iminuit_chi2 = m.values
             
    def chi2_U_chain_iminuit(self, Ra226_N0, Rn222_N0, Po218_N0, Pb214_N0, Po214_N0):
        """
        Returns chi2 used by minimizer in fit_U_chain_iminuit_chi2
        """
        N0 = [Ra226_N0, Rn222_N0, Po218_N0, Pb214_N0, Bi214_N0, 0.]
        model = self.U_chain_rate(N0)
        # Calculate chi2 for data (Uranium chain)
        chi2 = {}
        chi2_test = numpy.array([])
        chi2_tot = 0
        for alpha in ['Po214','Po218']:
            for i,a in enumerate(self.decay_chain_U):
                if self.decay_chain_U[i]['decay'] == alpha:
                    ialpha = i
                    break
            #chi2[alpha] = (model[ialpha] - self.alpha_counts[alpha])**2 / (self.alpha_counts[alpha])**.5
            chi2_tot += numpy.sum((model[ialpha] - self.alpha_counts[alpha])**2 / (self.alpha_counts[alpha]))
            #chi2_test = numpy.append(chi2_test,(model[ialpha] - self.alpha_counts[alpha]) / (self.alpha_counts[alpha])**.5)
        #print chi2
        #print chi2_tot
        return chi2_tot
        
    def print_mat(self,mat):
        """
        This prints out a given matrix to STDIO in a pretty format
        """
        if sum(mat.shape)-1 == mat.size:
            # 1D matrix
            for i in range(mat.size):
                print('% .3f'%mat[i])
        else:
            # 2D
            for i in range(len(mat[0,:])):
                s = ''
                for j in range(len(mat[:,i])):
                    s+='% .3e\t'%mat[i,j]
                print(s)
        #print "\n"

    # TODO: Chain constrained...

# --oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo--
#                                                            PLOTS
# --oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo--
def escrun_heat_plot(run,logz=False,accum=False,livetime_corr=True,dpi=100):
    """
    Returns matplotlib.figure object of heat plot
        escrun_heat_plot(run,logz=False,accum=False):
        logz = Scale the color False=linear, True=log(default)
        accum = Plot accumulated counts (True) or interval counts (False=default)
    """
    if accum == True:
        data = run.data
    else:
        data = run.idata
    fig = plt.figure(figsize=(15,8), dpi=dpi)
    if livetime_corr == True:
        # Make an array for every second (rounded) x number of channels
        imgM = numpy.zeros((int(numpy.sum(numpy.round(run.irealtime/60.))),run.nchan),dtype=numpy.uint16)
        istart = 0
        for i in range(run.inum):
            iend = istart+int(numpy.round(run.ilivetime[i]/60.))
            imgM[istart:iend,:] = data[i]
            istart = istart+int(numpy.round(run.irealtime[i]/60.))
        if logz==False:
            cax1 = plt.imshow(imgM, aspect='auto')
        else:
            cax1 = plt.imshow(imgM, aspect='auto', norm=LogNorm(vmin=1,vmax=run.data.max()))
    else: #livetime_corr==False
        if logz==False:
            cax1 = plt.imshow(run.idata, aspect='auto')
        else:
            cax1 = plt.imshow(run.idata, aspect='auto', norm=LogNorm(vmin=1,vmax=run.data.max()))
    plt.ylabel('Minutes (since t0)')
    plt.xlabel('Channel')
    #pylab.colorbar()
    return fig


# --oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo--
#                                                            READCHN
# --oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo--
class readchn:
    """Takes input of filename and outputs esc data for one CHN file"""
    
    def __init__(self, filestream=None, **kwargs):
        self.verbose = False
        if 'verbose' in kwargs.keys():
            self.verbose = kwargs['verbose']
            print("Verbose=True")
        self.from_file = None
        if 'file' in kwargs.keys():
            if self.verbose == True: print("file=", kwargs['file'])
            self.from_file = kwargs['file']
        if kwargs['file'].split('.')[-1].lower() == 'mca':
            # AmpTek MCA file 
            filestream = open(kwargs['file'],'r', encoding='utf-8', errors='ignore')
            self.parse_amptek(filestream)
        else:
            filestream = open(kwargs['file'],'rb').read()
            self.parse_ortec(filestream)
        #(self.ftype, self.mca_num, self.segment, self.secs, self.realtime, self.livetime,
        #self.acqtime, self.channoffset, self.nchan)=self.header
        self.file_mtime = os.path.getmtime(kwargs['file'])
        self.file_ctime = os.path.getctime(kwargs['file'])
        if self.verbose: self.Print()
    
    def parse_amptek(self, filestream):
        from numpy import array
        self.ftype = "AmpTek"
        flines = filestream.readlines()
        self.livetime = float(flines[7].split(' - ')[1])
        self.realtime = float(flines[8].split(' - ')[1])
        fdate_str = flines[9].split(' - ')[1][:-1]
        self.datetime = datetime.datetime.strptime(fdate_str, '%m/%d/%Y %H:%M:%S')
        fmca = []
        start = flines.index('<<DATA>>\n')+1
        end = flines.index('<<END>>\n')
        for i in range(start,end):
            fmca.append(int(flines[i]))    
        self.data = array(fmca)
        for l in flines:
            if l.startswith("MCAC="): 
                fMCAC = int(l.split(";")[0].split("=")[1])
                if self.data.size != fMCAC: raise UnexpectedShit("The num of channels does not agree in this file with the setting")
                self.nchan = fMCAC
            if l.startswith("Real Time: "): fexp_time = l.split(":")

    def parse_ortec(self,filestream):
        import struct
        from numpy import array
        self.ftype = "Ortec"
        #the header contains the following: (ftype,mca_num,segment,secs,realtime,livetime,acqtime,channoffset,nchan)
        hdrfmt='h h h 2s i i 12s h h'
        hdrsize=struct.calcsize(hdrfmt)
        hdr=struct.unpack(hdrfmt,filestream[:hdrsize])
        self.hdr = hdr
        if hdr[0]!=-1: raise ValueError('The file is not recognised as Ortec CHN format')
        if hdr[8]<=0: raise ValueError('Empty Header?')
        datafmt="%ii"%(hdr[8]) # hdr[8] is the number of channels and hdr[7] is the channel offset
        datasize=struct.calcsize(datafmt)
        self.data=array(struct.unpack(datafmt,filestream[hdrsize:hdrsize+datasize]),dtype='i') 
        self.nchan = int(hdr[8])
        # runstartdatetime seems to always be the time of the start of the first interval
        self.runstartdatetime = datetime.datetime.strptime((hdr[6][:7]+hdr[6][8:]+hdr[3]).decode('utf-8'),"%d%b%y%H%M%S")
        self.livetime = int(hdr[5])/50.0 #seconds since start of run
        self.realtime = int(hdr[4])/50.0 #seconds since start of run
        self.datetime = self.runstartdatetime + datetime.timedelta(seconds=self.realtime)
        
    def Print(self):
        print("READCHN ------------------------------------------------------")
        print(" From File?: %s"%(str(self.from_file)))
        print(" Date = %s"%(self.datetime.strftime("%Y/%m/%d  %H:%M:%S")))
        print(" RealTime=%d, LiveTime=%d"%(self.realtime,self.livetime))
        print("--------------------------------------------------------------")


# --oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo--
#                                                            CONSTANTS
# --oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo--
ln2 = numpy.log(2)
# Time units - seconds is SI unit
_s = 1.
_a = 365.25*24.*60.*60.
_d = 24.*60.*60.
_h = 60.*60.
_m = 60.
_ms= 1.0e-3
_us= 1.0e-6
_ns= 1.0e-9

# Energy Units - MeV is default
_MeV = 1.
_KeV = 1.e-3

# Use 'energy'=None for isotopes that cannot be detected by the alpha detector assuming they
#  are located on the sample.
decay_data = {
  # Uranium Series
  "U238":[
    {'BR':1.,'type':'alpha','energy':None,'T12':4.468e9*_a,'daughter':"Th234"}
    ],
  "Th234":[
    {'BR':1.,'type':'beta','energy':None,'T12':24.1*_d,'daughter':"Pa234m"}
    ],
  "Pa234m":[
    {'BR':0.9984,'type':'beta','energy':None,'T12':1.16*_m,'daughter':"U234"},
    {'BR':1.-0.9984,'type':'IT','energy':None,'T12':1.16*_m,'daughter':"Pa234"}
    ],
  "Pa234":[
    {'BR':1.,'type':'beta','energy':None,'T12':6.7*_h,'daughter':"U234"}
    ],
  "U234":[
    {'BR':1.,'type':'alpha','energy':None,'T12':2.455e5*_a,'daughter':"Th230"}
    ],
  "Ra226":[
    {'BR':1.,'type':'alpha','energy':None,'T12':1602*_a,'daughter':"Rn222"}
    ],
  "Rn222":[
    {'BR':1.,'type':'alpha','energy':None,'T12':3.8235*_d,'daughter':"Po218"}
    ],
  "Po218":[
    {'BR':0.9998,'type':'alpha','energy':6.002*_MeV,'T12':3.098*_m,'daughter':"Pb214"},
    {'BR':1.-0.9998,'type':'beta','energy':None,'T12':3.098*_m,'daughter':"At218"}
    ],
  "At218":[
    {'BR':1.,'type':'alpha','energy':6.874*_MeV,'T12':1.5*_s,'daughter':"Bi214"}
    ],
  "Pb214":[
    {'BR':1.,'type':'beta','energy':None,'T12':26.8*_m,'daughter':"Bi214"}
    ],
  "Bi214":[
    {'BR':0.9998,'type':'beta','energy':None,'T12':19.9*_m,'daughter':"Po214"},
    {'BR':(1-0.9998)*0.539,'type':'alpha','energy':5.452*_MeV,'T12':19.9*_m,'daughter':"Tl210"},
    {'BR':(1-0.9998)*0.392,'type':'alpha','energy':5.516*_MeV,'T12':19.9*_m,'daughter':"Tl210"},
    {'BR':(1-0.9998)*0.058,'type':'alpha','energy':5.273*_MeV,'T12':19.9*_m,'daughter':"Tl210"},
    ],
  "Po214":[
    {'BR':0.999895,'type':'alpha','energy':7.687*_MeV,'T12':164.3*_us,'daughter':"Pb210"},
    {'BR':1.-0.999895,'type':'alpha','energy':6.902*_MeV,'T12':164.3*_us,'daughter':"Pb210"}
    ],
  "Tl210":[
    {'BR':1.,'type':'beta','energy':None,'T12':1.3*_m,'daughter':"Pb210"}
    ],
  "Pb210":[
    {'BR':1.,'type':'beta','energy':None,'T12':22.2*_a,'daughter':"Bi210"}
    ],
  "Bi210":[
    {'BR':1.,'type':'beta','energy':None,'T12':5.012*_d,'daughter':"Po210"}
    ],
  "Po210":[
    {'BR':1.,'type':'alpha','energy':5.301*_MeV,'T12':138.376*_d,'daughter':None}
    ],
  # --oo00OOO00oo----oo00OOO00oo----oo00OOO00oo----oo00OOO00oo----oo00OOO00oo----oo00OOO00oo--
  # Thorium Series
  "Th232":[
    {'BR':.782,'type':'alpha','energy':4.012*_MeV,'T12':1.405e10*_a,'daughter':"Ra228"},
    {'BR':1.-.782,'type':'alpha','energy':3.947*_MeV,'T12':1.405e10*_a,'daughter':"Ra228"}
    ],
  "Ra228":[
    {'BR':1.,'type':'beta','energy':None,'T12':5.75*_a,'daughter':"Ac228"}
    ],
  "Ac228":[
    {'BR':1.,'type':'beta','energy':None,'T12':6.15*_h,'daughter':"Th228"}
    ],
  "Th228":[
    {'BR':.722,'type':'alpha','energy':5.423*_MeV,'T12':1.9116*_a,'daughter':"Ra224"},
    {'BR':1.-.722,'type':'alpha','energy':5.3404*_MeV,'T12':1.9116*_a,'daughter':"Ra224"}
    ],
  "Ra224":[
    {'BR':.9492,'type':'alpha','energy':5.685*_MeV,'T12':3.6319*_d,'daughter':"Rn220"},
    {'BR':1.-.9492,'type':'alpha','energy':5.449*_MeV,'T12':3.6319*_d,'daughter':"Rn220"}
    ],
  "Rn220":[
    {'BR':.99886,'type':'alpha','energy':6.288*_MeV,'T12':55.6*_s,'daughter':"Po216"},
    {'BR':1.-.99886,'type':'alpha','energy':5.747*_MeV,'T12':55.6*_s,'daughter':"Po216"}
    ],
  "Po216":[
    {'BR':.99981,'type':'alpha','energy':6.778*_MeV,'T12':145.*_ms,'daughter':"Pb212"},
    {'BR':1.-.99981,'type':'alpha','energy':5.985*_MeV,'T12':145.*_ms,'daughter':"Pb212"}
    ],
  "Pb212":[
    {'BR':1.,'type':'beta','energy':None,'T12':10.6*_h,'daughter':"Bi212"},
    ],
  "Bi212":[
    {'BR':.6406,'type':'beta','energy':None,'T12':60.55*_m,'daughter':"Po212"},
    {'BR':(1-.6406)*0.2713,'type':'alpha','energy':6.090*_MeV,'T12':60.55*_m,'daughter':None},
    {'BR':(1-.6406)*0.6992,'type':'alpha','energy':6.051*_MeV,'T12':60.55*_m,'daughter':None},
    {'BR':(1-.6406)*0.0170,'type':'alpha','energy':5.768*_MeV,'T12':60.55*_m,'daughter':None}
    ],
  "Po212":[
    {'BR':1.,'type':'alpha','energy':8.785*_MeV,'T12':299.*_ns,'daughter':None}
    ],
  # --oo00OOO00oo----oo00OOO00oo----oo00OOO00oo----oo00OOO00oo----oo00OOO00oo----oo00OOO00oo--
  # Actinum Series
  "Rn219":[
      {'BR':0.794,'type':'alhpa','energy':6.819*_MeV,'T12':3.96*_s,'daughter':'Po215'},
      {'BR':0.129,'type':'alhpa','energy':6.553*_MeV,'T12':3.96*_s,'daughter':'Po215'},
      {'BR':0.075,'type':'alhpa','energy':6.425*_MeV,'T12':3.96*_s,'daughter':'Po215'}
    ],
  "Po215":[
      {'BR':1,'type':'alhpa','energy':7.386*_MeV,'T12':1.781*_ms,'daughter':'Pb211'}
    ],
  "Pb211":[
      {'BR':1,'type':'beta','energy':0.579*_MeV,'T12':36.1*_m,'daughter':'Bi211'}
    ],
  "Bi211":[
      {'BR':.99724*0.8377,'type':'alhpa','energy':6.623*_MeV,'T12':2.14*_m,'daughter':'Tl207'},
      {'BR':.99724*0.1623,'type':'alhpa','energy':6.278*_MeV,'T12':2.14*_m,'daughter':'Tl207'},
      {'BR':1-.99724,'type':'beta','energy':0.0*_MeV,'T12':2.14*_m,'daughter':'Po211'}
    ],
  "Po211":[
      {'BR':1,'type':'alhpa','energy':7.450*_MeV,'T12':516*_ms,'daughter':None}
    ]
}
def decay_lamdba(iso,unit=_s):
    """
    Returns the decay constant lambda of the requested isotope
    The isotope must be in decay_chains.keys()
    The units are pydan units: _s,_ms,_d,_us, etc.
    """
    t12 = decay_data[iso][0]['T12']*unit
    return ln2/t12


periodic_table = {
    'H':1,
    'He':2,
    'Li':3,
    'Be':4,
    'B':5,
    'C':6,
    'N':7,
    'O':8,
    'F':9,
    'Ne':10,
    'Na':11,
    'Mg':12,
    'Al':13,
    'Si':14,
    'P':15,
    'S':16,
    'Cl':17,
    'Ar':18,
    'K':19,
    'Ca':20,
    'Sc':21,
    'Ti':22,
    'V':23,
    'Cr':24,
    'Mn':25,
    'Fe':26,
    'Co':27,
    'Ni':28,
    'Cu':29,
    'Zn':30,
    'Ga':31,
    'Ge':32,
    'As':33,
    'Se':34,
    'Br':35,
    'Kr':36,
    'Rb':37,
    'Sr':38,
    'Y':39,
    'Zr':40,
    'Nb':41,
    'Mo':42,
    'Tc':43,
    'Ru':44,
    'Rh':45,
    'Pd':46,
    'Ag':47,
    'Cd':48,
    'In':49,
    'Sn':50,
    'Sb':51,
    'Te':52,
    'I':53,
    'Xe':54,
    'Cs':55,
    'Ba':56,
    'La':57,
    'Ce':58,
    'Pr':59,
    'Nd':60,
    'Pm':61,
    'Sm':62,
    'Eu':63,
    'Gd':64,
    'Tb':65,
    'Dy':66,
    'Ho':67,
    'Er':68,
    'Tm':69,
    'Yb':70,
    'Lu':71,
    'Hf':72,
    'Ta':73,
    'W':74,
    'Re':75,
    'Os':76,
    'Ir':77,
    'Pt':78,
    'Au':79,
    'Hg':80,
    'Tl':81,
    'Pb':82,
    'Bi':83,
    'Po':84,
    'At':85,
    'Rn':86,
    'Fr':87,
    'Ra':88,
    'Ac':89,
    'Th':90,
    'Pa':91,
    'U':92,
    'Np':93,
    'Pu':94,
    'Am':95,
    'Cm':96,
    'Bk':97,
    'Cf':98,
    'Es':99,
    'Fm':100,
    'Md':101,
    'No':102,
    'Lr':103
}

def print_mat(mat):
    """
    This prints out a given matrix to STDIO in a pretty format
    """
    if sum(mat.shape)-1 == mat.size:
        # 1D matrix
        for i in range(mat.size):
            print('% .3e'%mat[i])
    else:
        # 2D
        for i in range(len(mat[0,:])):
            s = ''
            for j in range(len(mat[:,i])):
                s+='% .3e\t'%mat[i,j]
            print(s)
    #print "\n"

def get_isotope_AZ(iso_string):
    """
    I prefer Z to be alpha, i.e. Xe, and A as a number
    this takes Ac123 or 123Ac and finds iso_A=123 and iso_Z=Ac
    """
    isotope_AZ = re.findall("\d+|[a-zA-Z]+",iso_string)
    for iso_az in isotope_AZ:
        if iso_az.isdigit():
            iso_A = iso_az
        if iso_az.isalpha():
            iso_Z = iso_az
        A = int(iso_A)
        Z = int(periodic_table[iso_Z]) #returns a number, i might change it to return str
    return A,Z


# --oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo--
#                                                            Other
# --oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo----oooOOO0000OOOoooo--
class UnexpectedShit(Exception):
    def __init__(self, value):
        self.value = value
    def __str__(self):
        return repr(self.value)