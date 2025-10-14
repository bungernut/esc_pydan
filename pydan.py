import os
import numpy
import datetime
import scipy.signal
import scipy.optimize
import scipy.signal
from matplotlib import pyplot as plt
from matplotlib import dates as dates
from matplotlib.colors import LogNorm
import iminuit
import pickle
import tqdm


class esc_run:
    """
    This class handles a set of ESC files associated with an ESC run.
    It opens all files associated with the run if you give it a zip file or directory.
    It reads them in and populates this.data and this.idata fields.
    This class is compatibile with MCA files from Amptek and Ortec.
    """
    def __init__(self, run_path=None, verbose=False, mask_files=[]):
        self.verbose = False
        self.mask_files = mask_files
        # Parse arguments
        if verbose == True:
            print("Setting Verbose = True")
            self.verbose = True
        # If a run_path was set at init then just start opening files (why wait)
        if type(run_path) == str:
            self.run_path = run_path
            if self.run_path[-1] == '/': self.run_path=self.run_path[:-1]
            self.open_runfiles(fp=self.run_path)
            # Use the last spectrum as the sum spectra as a default
            self.sum_spec = self.data[-1]
        elif type(run_path) == list:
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
        # TODO: if A+B=C. Somehow A.data[-1] is missing and B.idata[-1]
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
                    # Mca is from the AmpTek MCAs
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
        self.elapsed_time_sec = numpy.zeros(self.inum) # TODO should probably be time to end of files?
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


class waveform_data:
    """
    This class stores processed waveform data and can retrieve the full waveform from the 
    file later if needed. 
    It fits a double decaying exp which works for BiPo and Po events.
    Useful Attributes are: alpha_E, beta_E, baseline, tau,
    peaks = index of any pre-trigger peaks,
    fit = tuple of fit parameter one can use in fBiPo(x, *fit),
    spike = T/F if the event is just a sharp spike noise event.
    """
    def __init__(self, file_path):  
        self.file_path = file_path
        wf = self.get_waveform()
        self.event_datetime = wf['t']
        self.find_peaks(wf)
        self.fit_wf(wf)
        # The alpha energy is the rise at t=~0
        # A number of quality checks
        self.is_spike = self.check_spike(wf)
        self.is_rounded = self.check_rounded(wf)

    def get_waveform(self):
        file_ext = self.file_path.split('.')[-1].lower()
        if file_ext == 'tdms':
            from nptdms import TdmsFile
            a = TdmsFile.read(self.file_path)
            t = datetime.datetime.strptime(a.properties["Date Time"].split('.')[0], "%Y-%m-%d %H:%M:%S")
            x = a['data']['Time (s)'][:]
            y = a['data']['Channel 1 (V)'][:]
        elif file_ext == 'csv':
            x,y = numpy.loadtxt(self.file_path, skiprows=19, delimiter=',', unpack=True)
            with open(self.file_path, "r") as fp:
                for line in fp:
                    if line[:12] == '#Date Time: ':
                        t = datetime.datetime.strptime(line[12:].split('.')[0], "%Y-%m-%d %H:%M:%S")
                        break
        return {'t':t,'x':x,'y':y}
    
    def find_peaks(self, wf, thresh = 0.0055):
        """
        Finds peaks in the pre-trigger area (before t=0), only focused on finding beta peaks and generally looking for 
        Bi events in a BiPo with gradient thresh of at least 0.0055. This value was chosen by minimizing the amount of
        beta events that are not in the Po-214 channel of the alpha energy spectrum.
        """
        mask = numpy.where(wf['x']<-1e-6)
        grad = numpy.gradient(wf['y'][mask])
        peaks = self.unique_within( numpy.where( grad > thresh )[0],5)
        self.peaks = peaks
    
    def fit_wf(self, wf):
        """
        -Fits decaying exp at t=0 (trigger) and one before. 
        -If find_peaks finds a singular peak Bi-like event in the pre-trigger it will use that location.
        -If find_peaks finds multiple peaks, the peak with the highest gradient value will be used
        -If find_peaks does not find any peaks, the peak location is set to the beginning of the waveform (t=-) (Bi originating 
        before the event-start)
        -This fits the baseline well when there is and isn't a pre-Bi event below trigger threshold
        and therefore is a good comprimize generally for the shape of BiPo and Po events.
        """
        if len(self.peaks) == 1:
            # This is likley a BiPo event w/ x0 at the Bi decay
            self.x0_Bi = wf['x'][self.peaks[0]]
        elif len(self.peaks) == 0:
           # Lets fit the pre-trigger with a decay exp incase it's a BiPo before window
            self.x0_Bi = wf['x'][0]
        else:
            # For cases where the grad finds more peaks over the threshold than 1, 
            # checks the highest grad value for each bin
            mask = numpy.where(wf['x']<-1e-6)
            grad = numpy.gradient(wf['y'][mask])
            index_max = numpy.argmax(grad[self.peaks])
            self.x0_Bi = wf['x'][self.peaks[index_max]]


        fit = scipy.optimize.curve_fit( self.fBiPo, wf['x'], wf['y'], \
                p0=[1., 150e-6, 0.1, 0.], \
                bounds=[[0., 120e-6, 0., -0.2],[3., 300e-6, 0.3, 0.3]] )
        self.fit = fit[0]
        self.fit_err = numpy.sqrt( numpy.diag( fit[1] ))
        fit_y = self.fBiPo( wf['x'], *fit[0] )
        self.fit_pre_res = numpy.sum( numpy.square( wf['y'] - fit_y ))
        self.alpha_E = fit[0][0]
        self.tau = fit[0][1]
        self.beta_E = fit[0][2]
        self.baseline = fit[0][3]

    def fBiPo(self, x, A, tau, ABi, offset):
        mask_Bi = numpy.where( x > self.x0_Bi )
        mask_A  = numpy.where( x > 1e-7 )
        f = numpy.ones(x.size)*offset          
        fBi = ABi * numpy.exp( -( x[mask_Bi] - self.x0_Bi )/tau )
        f[mask_Bi] = f[mask_Bi] + fBi
        fA  = A   * numpy.exp( -x[mask_A]/tau )
        f[mask_A] = f[mask_A]+fA
        return scipy.ndimage.gaussian_filter(f,1)

    @staticmethod
    def unique_within(A,a):
        """
        returns unique array within range a of items in A.
        A is a list of indicies for example that meet a cut
        """ 
        unique = []
        for i in A:
            if numpy.isin(A,i-(numpy.arange(a)+1), assume_unique=True).any():
                continue
            unique.append(i)
        return numpy.array(unique)
    
    @staticmethod
    def check_spike(wf):
        # A spike has a max at the trigger, and is near the baseline before 1 us
        mask_spike = numpy.logical_and( wf['x']>0, wf['x']<3e-6 )
        baseline = min( numpy.mean(wf['y'][-50:]), numpy.mean(wf['y'][:50]) )
        max_spike = numpy.max(wf['y'][mask_spike])-baseline
        if max_spike > numpy.std(wf['y'])*5 and \
                wf['y'][numpy.where(wf['x']>3e-6)[0][0]]-baseline < 0.05*max_spike:
            return True
        return False

    def check_rounded(self, wf):
        """
        Looks for waveforms with a rounded peak. Checks for the area under the waveform and
        finds the average difference between each point on the waveform and the gaussian 
        fit to determine if the event has a rounded peak. 
        Return: True or False.

        * = these values were effective in our tests and detected rounded peaks while 
        not giving false positives. They were determined by trial and error.
        """
        def gaussian(x, amplitude, x0, standard_deviation, offset):
          return amplitude * numpy.exp(-(x - x0)**2 / (2 * standard_deviation**2)) + offset

        ydiff = 0
        counter = 0
        regional_diff = 0
        # finding area under the waveform while accounting for waveform being raised above the x-axis,
        # then using this to weed out spikes (these possess low areas).
        wf2 = wf
        wf2copy = wf2
        for q in range(len(wf2['y'])):
            wf2copy['y'][q] = wf2['y'][q] - self.baseline
        area = numpy.sum(wf2copy['y'])
        if area > 60: #*
          # setting up gaussian fit to compare to waveform
          x0 = wf2['x'][numpy.where(wf2['y'] == numpy.max(wf2['y']))]
          initial_guess = [numpy.max(wf2['y']), x0[0], 4e-5, .2] #*
          try:
            fit_params = scipy.optimize.curve_fit(gaussian, wf2['x'], wf2['y'], p0=initial_guess)
            fitted_amplitude, fitted_center, fitted_std_dev, offset = fit_params[0]
            fitted_curve = gaussian(wf2['x'], fitted_amplitude, fitted_center, fitted_std_dev, offset)
            #adjusting gaussian fit to more closely align with waveform
            max_point_G = wf2['x'][numpy.where(fitted_curve == numpy.max(fitted_curve))]
            max_point_diff = x0[0] - max_point_G[0]
            new_offset = offset + (numpy.max(wf2['y']) - numpy.max(fitted_curve))
            new_center = fitted_center + 0.95 * max_point_diff #*
            fitted_curve = gaussian(wf2['x'], fitted_amplitude, new_center, fitted_std_dev, new_offset)
            # finding average difference between all points on waveform and fit, and also particularly the
            # center of the waveform, then using these values to weed out non-curves
            for h in range(len(wf2['x'])):
              ydiff += numpy.abs(fitted_curve[h] - wf2['y'][h])
              if numpy.abs(wf2['x'][h] - x0[0]) < 1.4e-5: #*
                counter += 1
                regional_diff += numpy.abs(fitted_curve[h] - wf2['y'][h])
            ave_diff = ydiff / len(wf2['x'])
            if ave_diff < 0.3: #*
              regional_ave_diff = regional_diff / counter
              if regional_ave_diff / area <= 0.0013: #*
                return True
              else:
                return False
          except:
            pass


class esc_run_scope:
    """
    This class takes in input data of a different format than the esc_run class.
    esc_run_scope reads the scope files and then makes an MCA object through emulation.
    It reads them in and populates this.data and this.idata fields.
    Pydan uses MCA objects for the fit functions. 
    """
    def __init__(self, run_path, save_pkl=None): 
        self.run_path = run_path
        ls = os.listdir(run_path)
        self.wf_data = {}
        self.ene_arr = []
        self.pickle_resume = False
        if save_pkl != None:
            try:
                pickle_fp = open(save_pkl,'rb')
                pickle_data = pickle.load(pickle_fp)
                print("Opened PKL file")
                pickle_fp.close()
                self.pickle_resume = True
                _pfiles = [pickle_data.wf_data[k].file_path for k in pickle_data.wf_data.keys()]
            except:
                print("No PKL file found, will write one")
        for f in tqdm.tqdm(ls):
            if f.split('.')[-1].lower() == 'tdms' or f.split('.')[-1].lower() == 'csv':
                file_path = run_path + f
                acqnum = int(f.split('.')[0][3:])
                if self.pickle_resume == True and file_path in _pfiles:
                    self.wf_data[acqnum] = pickle_data.wf_data[acqnum]
                else:
                    self.wf_data[acqnum] = waveform_data(file_path)
                    #self.ene_arr.append(self.wf_data[acqnum].alpha_E)
        #self.ene_arr = numpy.array(self.ene_arr)
        if save_pkl != None:
            pickle.dump(self, open(save_pkl,'wb'))
            print('Saved %d wf_data to PKL'%len(self.wf_data.values()))
    
    def bin_energy(self, ene_bin_edges):
        self.nchan = len(ene_bin_edges) - 1
        self.ene_bin_edges = ene_bin_edges
        for k in self.wf_data.keys():
            self.wf_data[k].bin_e = numpy.digitize(self.wf_data[k].alpha_E, self.ene_bin_edges)
            #bin0 = underflow bin
            #len(ene_bin_edges) = overflow bin
    
    def bin_exposure(self, dt_bin_edges):
        """
        Bin edges are a 1D array of datetimes given by the user.
        """
        self.inum = len(dt_bin_edges) - 1
        self.dt_bin_edges = dt_bin_edges
        self.realtime = numpy.zeros(self.inum)
        self.irealtime = numpy.zeros(self.inum)
        self.elapsed_time_sec = numpy.zeros(self.inum) #should probably be time to start of files?
        for i in range(self.inum):
            self.irealtime[i] = (dt_bin_edges[i+1] - dt_bin_edges[i]).total_seconds()
            self.realtime[i]  = (dt_bin_edges[i+1] - dt_bin_edges[0]).total_seconds()
        self.istarttime = dt_bin_edges[:-1]
        self.iendtime = dt_bin_edges[1:]
        self.imidtime = [ dt_bin_edges[i] + (dt_bin_edges[i+1] - dt_bin_edges[i])/2. for i in range(len(dt_bin_edges)-1) ]
        self.livetime = self.realtime
        self.ilivetime = self.irealtime
        npdt_bin_edges = [numpy.datetime64(i).astype('float') for i in dt_bin_edges]
        # NOTE: The datetime64 objects seem to be ms since epoch rather than s like datetime timestamps
        # be careful about factors of 1e6. Also what is going to happen for timezones?? TODO
        for k in self.wf_data.keys():
            np_t = numpy.datetime64(self.wf_data[k].event_datetime).astype('float')
            self.wf_data[k].bin_t = numpy.digitize(np_t, npdt_bin_edges)

    def bin(self, ene_bin_edges, dt_bin_edges):
        self.bin_energy(ene_bin_edges)
        self.bin_exposure(dt_bin_edges)
        self.idata = numpy.zeros((self.inum,self.nchan))
        for k in self.wf_data.keys():
            bin_e = self.wf_data[k].bin_e
            bin_t = self.wf_data[k].bin_t
            #digitize returns 0 / len(bins) for underflow / overflow bins
            if bin_e == 0 or bin_e == len(ene_bin_edges):
                continue
            if bin_t == 0 or bin_t == len(dt_bin_edges):
                continue
            self.idata[ bin_t-1, bin_e-1 ] += 1
        #self.data = numpy.cumsum(self.idata, axis=0)
        self.sum_spec = numpy.cumsum(self.idata, axis=0)[-1,:]


def combine_run_objects(run_objects):
    """
    run_objects is a list of ordered runs to be combined.
    
    The assumption is that the energy-scale is constant between runs.
    This essentially appends the important attributes together, but there will be loss
    of data specific to waveform or amptek origin. This should be similar construction
    to a fit_peaks object.
    The objects should be in order [first, second, ...], this is checked.
    """
    class blank_class:
        pass
    A = blank_class()
    nchan = [run.nchan for run in run_objects]
    if len(set(nchan)) != 1:
        UnexpectedShit('These run objects do not have similar nchan')
    A.nchan = nchan[0]    
    A.inum = sum([run.inum for run in run_objects])
    #A.data = numpy.zeros((A.inum,A.nchan))
    A.idata = numpy.zeros((A.inum,A.nchan))
    A.livetime = numpy.zeros(A.inum)
    A.ilivetime = numpy.zeros(A.inum)
    A.realtime = numpy.zeros(A.inum)
    A.irealtime = numpy.zeros(A.inum)
    A.elapsed_time_sec = numpy.zeros(A.inum) # should probably be time to start of files?
    A.istarttime = []
    A.iendtime = []
    A.imidtime = []
    i = 0
    for run in run_objects:
        for j in range(run.inum):
            A.idata[i,:] = run.idata[j,:]
            A.livetime[i] = run.livetime[j]
            A.ilivetime[i] = run.ilivetime[j]
            A.realtime[i] = run.realtime[j]
            A.irealtime[i] = run.irealtime[j]
            A.elapsed_time_sec[i] = run.elapsed_time_sec[j]
            A.istarttime.append(run.istarttime[j])
            A.iendtime.append(run.iendtime[j])
            A.imidtime.append(run.imidtime[j])
            i+=1
    A.sum_spec = numpy.cumsum(A.idata, axis=0)[-1,:]
    if not numpy.all(numpy.array(A.istarttime[1:])>numpy.array(A.istarttime[1:])):
        UnexpectedShit("Run objects overlap or are not in order")
    return A


class fit_peaks:
    """
    It can try to find the spectral peak assignments and determine the energy calibration.
    It can fit the spectral shape of the final spectrum.
    It can determine the number of counts in each peak as a function of time.
    """
    def __init__(self, rundata, verbose=False): 
        #lmfit = __import__('lmfit') #import minimize, Parameters
        self.verbose=False
        if verbose == True:
            print("Setting Verbose = True")
            self.verbose = True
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
        self.alpha_list = ['Po210','Po218','Po216','Po214','Po212'] # this is basically saying we always do FOURFREE 
        # possibilites are ['Po210','Po214','Po218','Po216','Po212','Po215?']
        self.esc_calib = None # Holds calibration parameters
        self.mask_cut = 0.01 #Cutoff for a PDF to result in a count

    def initial_find_peaks(self,min_width=1, max_width=55, threshold=0.05):
        """
        Finds peaks in sum_spec with the SciPy (version >0.11) builtin find_peaks_cwt() function. 
        USEAGE: initial_find_peaks(min_width=1, max_width=55, threshold=0.05).
        RESULT: prints channels of peaks found, useful if a plot of the sum_spec is available to assign
                alphas to these peaks
                e.g. `initial_find_peaks: [317, 361, 464, 532]`.
        This has an input parameter which should be tuned for the data, at WIPP use ~90.
        Threshold = fraction of max height to count, removes really small found peaks.
        Use linear_energy_fit_multipeak([317,464,532],['Po210','Po214','Po212']) to assign a calibration.
        """
        #Find biggest peaks in the range (trivial peaks)
        peaks = scipy.signal.find_peaks_cwt(self.sum_spec,numpy.arange(min_width,max_width))
        peaks.sort()
        self.initial_peaks = []
        for peak in peaks:
            if self.sum_spec[peak] > threshold*max(self.sum_spec):
                self.initial_peaks.append(peak)
        print("initial_find_peaks:", self.initial_peaks)
        return 

    def linear_energy_fit_multipeak(self, peak_list, alpha_list):
        """
        Allowes the user to input peak positions and corresponding alphas
        to create a calibration for the detector.
        USEAGE: linear_energy_fit(peak_list=[], alpha_list=[])
        alpha_list is subset of ['Po210','Po214','Po218','Po216','Po212']
        if alpha_list was not set this method will use the list provided
        you can override it anytime by setting the attribute self.alpha_list = [...]
        """
        alpha_energy = []
        if self.alpha_list == []: 
            self.alpha_list = alpha_list
        for alpha in alpha_list:
            alpha_energy.append(decay_data[alpha][0]['energy'])
        alpha_energy.sort()
        peak_list.sort()
        alpha_energy = numpy.array(alpha_energy)
        peak_list = numpy.array(peak_list)
        # Fits polynomial and obtains m and b values for the line
        parms = numpy.polyfit(alpha_energy,peak_list,1) 
        # Interpolates parms fit function to specific alpha energy values
        chi2pdf = numpy.sum((numpy.polyval(parms, alpha_energy) - peak_list) ** 2)/2.
        if self.verbose:
            print(alpha_energy,peak_list)
            plt.figure(figsize=(7,3))
            plt.plot(alpha_energy,peak_list,'o')
            plt.plot(alpha_energy,numpy.polyval(parms,alpha_energy))
            plt.title('Linear Energy Fit y=%0.3fx+%0.3f'%(parms[0],parms[1]))
            plt.xlabel('Energy (MeV)')
            plt.ylabel('Channel #')
            plt.show() 
        self.esc_calib = {'m':parms[0],'b':parms[1]}
        self.channel_energy = (numpy.arange(self.nchan)-parms[1])/parms[0] #x=(y-b)/m
        print(f"polyfit values: {parms}, chi2: {chi2pdf}")  
    
    def fun_gaus_lornz(self, X, alpha_A, alpha_e, gw, lw):
        """
        USAGE:
        X: array of energies related to the chan #. Vals span the first chan # to the last (ex. 3.3-13.3 MeV).
        alpha_A: amount of counts in the channel # hist, or amount of events in a particular energy.
        alpha_e: energy of cooresponding channel

        This function fits the right side of the curve to a gaussian function and the left side to a lorentzian
        """
        Y = numpy.zeros(X.size)
        mask_gaus = numpy.where(X > alpha_e)
        mask_lorn = numpy.where(X <= alpha_e)
        Y[mask_gaus] = alpha_A * numpy.exp(-0.5*((X[mask_gaus]-alpha_e)/gw)**2.0)
        Y[mask_lorn] = alpha_A * (lw/2.)**2. / ((X[mask_lorn]-alpha_e)**2. + (lw/2.)**2.)
        return Y

    def multi_peak_fun(self, x_m, x_b, GausW, LornW, A210, A218, A214, A216, N212):
        """
        Builds complete spectrum of peaks from fitting parameter values
        Called by fit_peaks: 
        required: x_m, x_b, GausW, LornW
        Optional:  A210, A218, A216, A214, N212
        """
        x = (numpy.arange(self.nchan) - x_b ) / x_m
        y = numpy.zeros(x.size)
        #alpha_E = decay_data['Po'+a[1:]][0]['energy'] 
        y += self.fun_gaus_lornz(x, A210, decay_data['Po210'][0]['energy'], GausW, LornW)
        y += self.fun_gaus_lornz(x, A218, decay_data['Po218'][0]['energy'], GausW, LornW)
        y += self.fun_gaus_lornz(x, A216, decay_data['Po216'][0]['energy'], GausW, LornW)
        y += self.fun_gaus_lornz(x, A214, decay_data['Po214'][0]['energy'], GausW, LornW)
        
        int_alpha_pdf = numpy.sum(self.fun_gaus_lornz(x, 1.0, 5.5, GausW, LornW))
        ABi212_1 = N212/int_alpha_pdf * decay_data["Bi212"][1]['BR']
        ABi212_2 = N212/int_alpha_pdf * decay_data["Bi212"][2]['BR']
        ABi212_3 = N212/int_alpha_pdf * decay_data["Bi212"][3]['BR']
        y += self.fun_gaus_lornz(x, ABi212_1, decay_data["Bi212"][1]['energy'], GausW, LornW)
        y += self.fun_gaus_lornz(x, ABi212_2, decay_data["Bi212"][2]['energy'], GausW, LornW)
        y += self.fun_gaus_lornz(x, ABi212_3, decay_data["Bi212"][3]['energy'], GausW, LornW)
        
        # TODO For the Actinium chain (TODO fix from rmfit branch)
        # yPo215 = self.fun_gaus_lornz(x,APo215,decay_data["Po215"][0]['energy'],GausW,LornW)
        # ABi211_1 = NBi211/int_alpha_pdf*decay_data['Bi211'][0]['BR']
        # ABi211_2 = NBi211/int_alpha_pdf*decay_data['Bi211'][1]['BR']
        # yBi211_1 = self.fun_gaus_lornz(x,ABi211_1,decay_data["Bi211"][0]['energy'],GausW,LornW)
        # yBi211_2 = self.fun_gaus_lornz(x,ABi211_2,decay_data["Bi211"][1]['energy'],GausW,LornW)

        return y

    def peak_fit_NLL(self, x_m, x_b, GausW, LornW, A210, A218, A214, A216, N212):
        if hasattr(self, "energy_mask"):
            energy_mask = self.energy_mask
        else:
            energy_mask = (self.channel_energy > 4.5) & (self.channel_energy < 8)
        data = self.sum_spec * energy_mask
        model_values = self.multi_peak_fun(x_m, x_b, GausW, LornW, A210, A218, A214, A216, N212)
        valid_mask = (model_values > 0) & energy_mask
        nll = numpy.sum(model_values[valid_mask] - data[valid_mask] * numpy.log(model_values[valid_mask])) 
        self.peak_fit_NLL_vals.append(nll)
        self.valid_mask = valid_mask
        return nll
        
    def fit_peaks(self, *args):
        """
        Need a ESC calibration by running linear_energy_fit_multipoint() 
         to fill self.esc_calib['m'], self.esc_calib['b']
        TODO: Add floating energy scale eventually and ways to toggle various parts of the fit
        TODO: FIX hardcoded Po212 ROI
        [x_m, x_b, GausW, LornW, A210, A218, A216, A214, N212]
        maybe make a new ._fit_peaks attribute incase the user one changes which would cause chaos
        """
        self._fit_args = args
        self._fit_parms_init = {'x_m':self.esc_calib['m'], 'x_b':self.esc_calib['b'], 'GausW':0.03, 'LornW':0.08}
        #self._fit_initial_conditions = [self.esc_calib['m'], self.esc_calib['b'], 0.03, 0.08]
        if 'Po210' in args:
            alpha_chn = decay_data['Po210'][0]['energy']*self.esc_calib['m'] + self.esc_calib['b']
            self._fit_parms_init['A210'] = max(1,self.sum_spec[int(alpha_chn)])
        else:
            self._fit_parms_init['A210'] = 0
        
        if 'Rn222' in args:
            # Fitting the Po218 and Po214 peaks
            alpha_chn = decay_data['Po218'][0]['energy']*self.esc_calib['m'] + self.esc_calib['b']
            self._fit_parms_init['A218'] = max(1,self.sum_spec[int(alpha_chn)])
            alpha_chn = decay_data['Po214'][0]['energy']*self.esc_calib['m'] + self.esc_calib['b']
            self._fit_parms_init['A214'] = max(1,self.sum_spec[int(alpha_chn)])
        else:
            self._fit_parms_init['A218'] = 0
            self._fit_parms_init['A214'] = 0
        
        if 'Rn220' in args:
            alpha_chn = decay_data['Po216'][0]['energy']*self.esc_calib['m'] + self.esc_calib['b']
            self._fit_parms_init['A216'] = max(1,self.sum_spec[int(alpha_chn)])
            self._fit_parms_init['N212'] = numpy.sum(self.sum_spec[numpy.argmax(self.channel_energy>8):numpy.argmax(self.channel_energy>9.25)])
        else:
            self._fit_parms_init['A216'] = 0
            self._fit_parms_init['N212'] = 0
        
        # Setup Minuit Object
        # print(self._fit_parms_init)
        self.peak_fit_NLL_vals = []
        self.peak_fit = iminuit.Minuit(self.peak_fit_NLL, \
                                       x_m = self._fit_parms_init['x_m'], x_b = self._fit_parms_init['x_b'], \
                                       GausW = self._fit_parms_init['GausW'], LornW = self._fit_parms_init['LornW'], \
                                       A210 = self._fit_parms_init['A210'], \
                                       A218 = self._fit_parms_init['A218'], A214 = self._fit_parms_init['A214'], \
                                       A216 = self._fit_parms_init['A216'], N212 = self._fit_parms_init['N212'] \
                                      ) 
        # self.peak_fit.tol = 0.0001
        self.peak_fit.errordef = iminuit.Minuit.LIKELIHOOD
        # self.peak_fit.strategy = 2

        self.peak_fit.limits['x_m'] = (0, None)
        self.peak_fit.fixed['N212'] = True # Computed by counts in ROI
        for k in ['A210','A218','A214','A216']:
            if k in self._fit_parms_init.keys():
                self.peak_fit.limits[k] = (0, None)
        if 'N210' in self._fit_parms_init.keys():
            self.peak_fit.fixed['N210'] = True
        if 'Po210' not in args:
            self.peak_fit.fixed['A210'] = True
        if 'Rn220' not in args:
            self.peak_fit.fixed['A216'] = True
        if 'Rn220' not in args:
            self.peak_fit.fixed['A218'] = True
            self.peak_fit.fixed['A214'] = True
        self.peak_fit.migrad()
        self.peak_fit.minos()
        # Fits are done, make PDFs of each alpha peak for the time fit
        self.alpha_peak = {}
        # Re-calibrate the energy scale with the fitted slope and intercept
        self.channel_energy = (numpy.arange(self.nchan)-self.peak_fit.values['x_b'])/self.peak_fit.values['x_m'] #x=(y-b)/m
        x = self.channel_energy
        gw = self.peak_fit.values['GausW']
        lw = self.peak_fit.values['LornW']
        self.alpha_peak['NPo212'] = numpy.sum(self.sum_spec[numpy.argmax(self.channel_energy>8):numpy.argmax(self.channel_energy>9.25)])
        self.alpha_peak['Po210'] = self.fun_gaus_lornz(x, self.peak_fit.values['A210'], decay_data['Po210'][0]['energy'], gw, lw)
        self.alpha_peak['Po218'] = self.fun_gaus_lornz(x, self.peak_fit.values['A218'], decay_data['Po218'][0]['energy'], gw, lw)
        self.alpha_peak['Po214'] = self.fun_gaus_lornz(x, self.peak_fit.values['A214'], decay_data['Po214'][0]['energy'], gw, lw)
        self.alpha_peak['Po216'] = self.fun_gaus_lornz(x, self.peak_fit.values['A216'], decay_data['Po216'][0]['energy'], gw, lw)
        norm = 1.0/numpy.sum(self.fun_gaus_lornz(x, 1.0, 5.5, lw, gw))
        self.alpha_peak['Bi2121'] = norm * decay_data["Bi212"][1]['BR'] * \
                                  self.fun_gaus_lornz(x, self.peak_fit.values['N212'], decay_data['Bi212'][1]['energy'], gw, lw)
        self.alpha_peak['Bi2122'] = norm * decay_data["Bi212"][2]['BR'] * \
                                  self.fun_gaus_lornz(x, self.peak_fit.values['N212'], decay_data['Bi212'][2]['energy'], gw, lw)
        self.alpha_peak['Bi2123'] = norm * decay_data["Bi212"][3]['BR'] * \
                                  self.fun_gaus_lornz(x, self.peak_fit.values['N212'], decay_data['Bi212'][3]['energy'], gw, lw)
        self.alpha_peak['Bi212'] = self.alpha_peak['Bi2121']+self.alpha_peak['Bi2122']+self.alpha_peak['Bi2123']
        self.alpha_peak['sum'] = self.alpha_peak['Po210'] +  self.alpha_peak['Po218'] + self.alpha_peak['Po214'] + \
                                 self.alpha_peak['Po216'] + self.alpha_peak['Bi212']        
        # Cleanup by computing the rough alpha_counts and plots
        self.compute_alpha_counts()
        if(self.verbose==True):
            self.make_peak_fit_plt()
    
    
    def make_peak_fit_plt(self):
        x = self.channel_energy
        c = {218:'orange',216:'purple',214:'green',215:'brown',212:'slategrey',210:'tan',\
                2121:'cyan',2122:'olive',2123:'coral',2111:'lime',2112:'plum'}
        plt.figure(figsize=(9,4))
        plt.plot(x, self.sum_spec, "k.", label='data')
        plt.plot(x, self.alpha_peak['sum'], color='b', alpha=0.3,label="sum fit")
        plt.plot(x, self.alpha_peak['Po218'], color=c[218], label='Po218=%.1f'%numpy.sum(self.alpha_peak['Po218']))
        plt.plot(x, self.alpha_peak['Po216'], color=c[216], label='Po216=%.1f'%numpy.sum(self.alpha_peak['Po216']))
        plt.plot(x, self.alpha_peak['Po214'], color=c[214], label='Po214=%.1f'%numpy.sum(self.alpha_peak['Po214']))
        #plt.plot(x, Po212_pdf, label='Po212=%.1f'%numpy.sum(Po212_pdf))
        plt.plot(x, self.alpha_peak['Bi212'], color=c[2121], label='Bi212=%.1f'%numpy.sum(self.alpha_peak['Bi212']))
        plt.annotate("Po212 ROI\nN=%d"%(self.peak_fit.values['N212']),xy=(9,10))
        plt.xlim(5.5,9.5)
        xroi = numpy.where(numpy.logical_and(x>5.5,x<9.5))
        plt.ylim(0,1.1*max((max(self.alpha_peak['Po214']),max(self.alpha_peak['Po216']),max(self.sum_spec[xroi]))))
        plt.legend()
        
        plt.figure(figsize=(9,4))
        plt.plot(x, self.sum_spec,"k.",alpha=0.5,label="Data")
        plt.plot(x, self.alpha_peak['sum'],"b",alpha=0.5,label="Sum")
        #plt.plot(x, Po210_pdf,"r",label="Po210")
        plt.plot(x, self.alpha_peak['Po218'], color=c[218], label="Po218")
        plt.plot(x, self.alpha_peak['Bi2121'], color=c[2121], label="Bi212_1")
        plt.plot(x, self.alpha_peak['Bi2122'], color=c[2122], label="Bi212_2")
        plt.plot(x, self.alpha_peak['Bi2123'], color=c[2123], label="Bi212_3")
        #plt.plot(x, Bi2112_pdf, color=c[2112], label='Bi2112=%.1f'%numpy.sum(Bi2112_pdf)) 
        plt.legend()
        plt.xlim(5.,6.3)
        xroi = numpy.where(numpy.logical_and(x>5.6,x<6.3))
        plt.ylim(-0.5,1.1*max(max(self.sum_spec*numpy.where(x>5.6,1,0)*numpy.where(x<6.3,1,0)),max(self.sum_spec[xroi])))
        plt.title("Po218 and Bi212 alpha peaks fit")

    
    # def fit_idata_NLL(self, A0, A8, A21, A22, A23, A6, A4):
    #     data = self._ifit_data
    #     pdf0 = self.peak_pdf['Po210']/sum(self.peak_pdf['Po210'])
    #     pdf8 = self.peak_pdf['Po218']/sum(self.peak_pdf['Po218'])
    #     pdf4 = self.peak_pdf['Po214']/sum(self.peak_pdf['Po214'])
    #     pdf6 = self.peak_pdf['Po216']/sum(self.peak_pdf['Po216'])
    #     pdf21 = self.peak_pdf['Bi2121']/sum(self.peak_pdf['Bi2121'])
    #     pdf22 = self.peak_pdf['Bi2122']/sum(self.peak_pdf['Bi2122'])
    #     pdf23 = self.peak_pdf['Bi2123']/sum(self.peak_pdf['Bi2123'])
    #     model = A0*pdf0 + A8*pdf8 + A21*pdf21 + A22*pdf22 + A23*pdf23 + A6*pdf6 + A4*pdf4
    #     mask = model > 0
    #     return numpy.sum(model[mask] - data[mask]*numpy.log(model[mask]))


    # def compute_alpha_counts(self):
    #     """
    #     NOTE: THIS WORKS BUT IT DOES NOT ACCURATLY PRODUCE COUNTS THAT MAKE SENSE.
    #     This is because the ROI's are not orthagonal i.e. Bi212 and Po218
    #     There is no way to know what count is what alpha...

    #     Get number of counts for each of the peaks for each time spectra.
    #     USEAGE: compute_alpha_counts().
    #     RESULT: alpha_counts{} and alpha_cph{} are populated per alpha in alpha_list.
    #     nll = numpy.sum(model_values[valid_mask] - data[valid_mask] * numpy.log(model_values[valid_mask]))
    #     self.peak_fit = iminuit.Minuit(self.peak_fit_NLL, \
    #                                    x_m = self._fit_parms_init['x_m'], x_b = self._fit_parms_init['x_b'], \
    #                                    GausW = self._fit_parms_init['GausW'], LornW = self._fit_parms_init['LornW'], \
    #                                    A210 = self._fit_parms_init['A210'], \
    #                                    A218 = self._fit_parms_init['A218'], A214 = self._fit_parms_init['A214'], \
    #                                    A216 = self._fit_parms_init['A216'], N212 = self._fit_parms_init['N212'] \
    #                                   ) 
    #     def multi_peak_fun(self, x_m, x_b, GausW, LornW, A210, A218, A214, A216, N212):
    #     def fun_gaus_lornz(self, X, alpha_A, alpha_e, gw, lw):
    #     """
    #     self.ifit = []
    #     #for a in ['Po210','Po218','Po216','Po214']:
    #     for i in range(self.inum):
    #         self._ifit_data  = self.idata[i,:]
    #         N2 = numpy.sum(self._ifit_data[numpy.argmax(self.channel_energy>8):numpy.argmax(self.channel_energy>9.25)])    
    #         if 'Po210' in self._fit_args:
    #             iA0 = 1
    #         else: iA0 = 0
    #         if 'Rn222' in self._fit_args:
    #             iA8 = iA4 = 1
    #         else:
    #             iA8 = iA4 = 0
    #         if 'Rn220' in self._fit_args:
    #             iA6 = iA21 = iA22 = iA23 = 1
    #         else:
    #             iA6 = iA21 = iA22 = iA23 = 0
    #         ifit = iminuit.Minuit(self.fit_idata_NLL, A0=iA0, A8=iA8, A21=iA21, A22=iA22, A23=iA23, A6=iA6, A4=iA4)
    #         for k in ['A0','A8','A21','A22','A23','A6','A4']:
    #             ifit.limits[k] = (0, None)
    #         ifit.migrad()
    #         ifit.minos()
    #         self.ifit.append(ifit)

    def compute_alpha_counts(self):
        """
        Get number of counts for each of the peaks for each time spectra.
        This uses the alpha-probability-densitiy-functions computed by the 
        make_lmfit_pdfs() method. 
        Alpha counts are then produced by multipling idata with each PDF.
        USEAGE: compute_alpha_counts().
        RESULT: alpha_counts{} and alpha_cph{} are populated per alpha in alpha_list.
        """
        self.alpha_counts = {}
        self.alpha_cph = {}
        self.alpha_cps = {}

        x = self.channel_energy
        Po212_mask = numpy.where(x>8,1,0)*numpy.where(x<10,1,0) # TODO: Fix Me hardcoded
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

        for i,v in enumerate(self.alpha_peak['sum']):
            if v == 0:
                continue
            # These produce sum_spec data that is only contributing for the individual element peak
            Po210_mask[i] = self.alpha_peak['Po210'][i]/v
            Po214_mask[i] = self.alpha_peak['Po214'][i]/v
            #Po215_mask[i] = Po215_pdf[i]/v
            Po216_mask[i] = self.alpha_peak['Po216'][i]/v
            Po218_mask[i] = self.alpha_peak['Po218'][i]/v
            Bi2121_mask[i] = self.alpha_peak['Bi2121'][i]/v
            Bi2122_mask[i] = self.alpha_peak['Bi2122'][i]/v
            Bi2123_mask[i] = self.alpha_peak['Bi2123'][i]/v
            #Bi2111_mask[i] = Bi2111_pdf[i]/v
            #Bi2112_mask[i] = Bi2112_pdf[i]/v
        # Cutoff the PDFs where they tail off at the threshold mask_cut, 
        #  specifically cuts off where the height is less than 1% of the max.
        Po210_mask[self.alpha_peak['Po210']/max(self.alpha_peak['Po210'])<self.mask_cut] = 0
        Po214_mask[self.alpha_peak['Po214']/max(self.alpha_peak['Po214'])<self.mask_cut] = 0
        # Po215_mask[Po215_pdf/max(Po215_pdf)<self.mask_cut] = 0
        Po216_mask[self.alpha_peak['Po216']/max(self.alpha_peak['Po216'])<self.mask_cut] = 0
        Po218_mask[self.alpha_peak['Po218']/max(self.alpha_peak['Po218'])<self.mask_cut] = 0
        Bi2121_mask[self.alpha_peak['Bi2121']/max(self.alpha_peak['Bi2121'])<self.mask_cut]=0
        Bi2122_mask[self.alpha_peak['Bi2122']/max(self.alpha_peak['Bi2122'])<self.mask_cut]=0
        Bi2123_mask[self.alpha_peak['Bi2123']/max(self.alpha_peak['Bi2123'])<self.mask_cut]=0
        # Bi2111_mask[Bi2111_pdf/max(Bi2111_pdf)<self.mask_cut]=0
        # Bi2112_mask[Bi2112_pdf/max(Bi2112_pdf)<self.mask_cut]=0
        self.alpha_mask = {"Po210":Po210_mask, "Po214":Po214_mask, "Po215":Po215_mask, "Po216":Po216_mask, "Po218":Po218_mask, 
                           "Po212":Po212_mask, "Bi2121":Bi2121_mask, "Bi2122":Bi2122_mask, "Bi2123":Bi2123_mask,
                           "All212":Po212_mask+Bi2121_mask+Bi2122_mask+Bi2123_mask,
                           "Bi2111":Bi2111_mask,"Bi2112":Bi2112_mask,"All211":Bi2111_mask+Bi2112_mask}
        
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
        Produce a list of the counts in each spectrum of the esc_run between two channels (inclusive).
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
    def __init__(self, peak_fits, mask_intervals=None, verbose=False):
        self.verbose = verbose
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
        self.alpha_peak = peak_fits.alpha_peak # These are the fits for each alpha in the sum_spec
        self.peak_fit = peak_fits.peak_fit # output of iMinuit fitting alpha peaks in sum_spec
        self.alpha_counts = peak_fits.alpha_counts
        #self.alpha_cph = peak_fits.alpha_cph
        #self.alpha_cps = peak_fits.alpha_cps
        self.rebined = False
        self.Po212_ROI = (8.25, 9.5)
        # Run these methods to load the decay chain constants
        self.get_decay_chains() # Populates self.decay_chain_U, self.decay_chain_Th with all decay data chains put toegther
        self.get_U_chain_matrix()
        self.get_Th_chain_matrix()
        self.generate_alpha_pdfs()
        self.bin_idata()
        if mask_intervals is None:
            self.mask_intervals =  numpy.zeros((self.inum))
        else: #masks a given amount of intervals in the data without affecting the decaying fit 
            self.mask_intervals =  mask_intervals


    def bin_idata(self):
        """
        This function cleans up the idata to fit to our model.
        Removes stuff from Po210 and lower energy.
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
            self.alpha_peak['Po210'] < 1e-5))
        _bin_idata[:,_Po210_mask] = 0
        self.idata_binned = _bin_idata

    def fit2D(self, IC=[1e6, 1.0, 1e13, .8, .3]):
        fitter = iminuit.Minuit(self.ComputeNLL, IC, name=("NRa","NRn","NTh","eff84","eff62"))
        fitter.errordef = iminuit.Minuit.LIKELIHOOD # Because we're using a NLL
        fitter.limits = [(0.,None), (0.,None), (0.,None), (0.,1.), (0.,1.)]
        fitter.migrad()
        fitter.minos()
        self.fit2D_out = fitter

    def ComputeNLL(self, v):
        model = self.data_model(v[0], v[1], v[2], v[3], v[4])
        mask = numpy.where((numpy.logical_and(model > 0.0, numpy.tile(self.mask_intervals,(model.shape[1],1)).T < 1 ))) 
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
        t_arr - a vector of time stamps to use for the course of the data.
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
        See U_chain_pop() for general description.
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
        gw = self.peak_fit.values["GausW"]
        lw = self.peak_fit.values["LornW"]
        self.Po218pdf = self.fun_gaus_lornz(x, 1, decay_data['Po218'][0]['energy'], gw, lw)
        self.Po214pdf = self.fun_gaus_lornz(x, 1, decay_data['Po214'][0]['energy'], gw, lw)
        self.Po216pdf = self.fun_gaus_lornz(x, 1, decay_data['Po216'][0]['energy'], gw, lw)
        self.Po212pdf = self.fun_gaus_lornz(x, decay_data['Bi212'][0]['BR'],decay_data['Po212'][0]['energy'],gw,lw) \
                +self.fun_gaus_lornz(x, decay_data['Bi212'][1]['BR'],decay_data['Bi212'][1]['energy'],gw,lw) \
                +self.fun_gaus_lornz(x, decay_data['Bi212'][2]['BR'],decay_data['Bi212'][2]['energy'],gw,lw) \
                +self.fun_gaus_lornz(x, decay_data['Bi212'][3]['BR'],decay_data['Bi212'][3]['energy'],gw,lw)
        # Normalize them all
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
        """
        USAGE:
        X: array of energies related to the chan #. Vals span the first chan # to the last (ex. 3.3-13.3 MeV).
        alpha_A: amount of counts in the channel # hist, or amount of events in a particular energy.
        alpha_e: energy of cooresponding channel

        This function fits the right side of the curve to a gaussian function and the left side to a lorentzian
        """
        Y = numpy.zeros(X.size)
        mask_gaus = numpy.where(X > alpha_e)
        mask_lorn = numpy.where(X <= alpha_e)
        Y[mask_gaus] = alpha_A * numpy.exp(-0.5*((X[mask_gaus]-alpha_e)/gw)**2.0)
        Y[mask_lorn] = alpha_A * (lw/2.)**2. / ((X[mask_lorn]-alpha_e)**2. + (lw/2.)**2.)
        return Y

    def rebin_uniform(self,n,remainder='cut'):
        """
        Rebins by combining adjacent bins in a uniform way by 'n' spectrum.
        n = number of spec to bin together,
        remainder = ['cut','add'],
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
            _idata[i,:] = numpy.sum(self.idata[i*n:(i+1)*n-1,:],axis=0)
            _irealtime.append( sum(self.irealtime[i*n:(i+1)*n-1]) )
            _istarttime.append( self.istarttime[i*n] )
            _iendtime.append( self.iendtime[(i+1)*n-1] )
            _ilivetime.append( sum(self.ilivetime[i*n:(i+1)*n-1]) )
        # for a in self.alpha_counts.keys():
        #     _alpha_counts[a] = []
        #     for i in range(_inum):
        #         _alpha_counts[a].append(sum(self.alpha_counts[a][i*n:(i+1)*n]))
        if remainder == 'add':
            _idata[-1,:] = _idata[-1,:] + numpy.sum(self.idata[-rem:,:],axis=0)
            _irealtime[-1] = _irealtime[-1] + sum(self.irealtime[-rem:])
            _iendtime[-1] = self.iendtime[-1]
            _ilivetime[-1] = _ilivetime[-1] + sum(self.ilivetime[-rem:])
            # for a in self.alpha_counts.keys():
            #     _alpha_counts[a][-1] =_alpha_counts[a][-1] + sum(self.alpha_counts[a][-rem:])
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
        # self.alpha_counts = _alpha_counts
        self.bin_idata()

    def get_decay_chains(self):
        """
        Assembles the decay chain information needed by the fitting model.
        Since there are no data dependencies, this can be run in _init_ (and is).
        After running this, self.decay_chain_U and self.decay_chain_Th are available.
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
        # if self.verbose:
        #     print('Uranium decay_chain=')
        #     for i in U_chain:
        #         print(i)
        #     print('Thorium decay_chain=')
        #     for i in Th_chain:
        #         print(i)
        self.decay_chain_U = U_chain
        self.decay_chain_Th = Th_chain    

    def get_U_chain_matrix(self):
        """
        This just grabs data from isotopes table about the U chain for the diff'e'qs.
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
        This just grabs data from isotopes table about the Th chain for the diff'e'qs.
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

"""
Use 'energy'=None for isotopes that cannot be detected by the alpha detector assuming they 
are located on the sample.
BR is branching ratio, probability that an isotope decays into the possible next elements
T12 is half life of the isotope
"""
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
    Returns the decay constant lambda of the requested isotope.
    The isotope must be in decay_chains.keys(), e.g. 'Po212'.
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
