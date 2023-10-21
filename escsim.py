import numpy
import datetime
import pydan

class sim_esc():
    """
    This builds effectivly a generic pydan.fit_esc object that can be passed to 
    pydan.fit_chain, or the sim_fit class which inherits fit_chain.
    The data will be zeros. 
    Can override defaults:
        self.esc_calib = {'m':102.8,'b':-196.3,'GausW':0.028,'LornW':0.063}
        self.run_time = 4*7*24*3600. #seconds
        self.interval_time = 3*3600. #seconds
        self.nchan = int(1000)
        self.start_dt = datetime.datetime(2023,1,1,0,0,0)
        self.alpha_list = ['Po210', 'Po218', 'Po214', 'Po216', 'Po212']
    Run self.build() to finish. 
    """
    def __init__(self):
        self.esc_calib = {'m':102.8,'b':-196.3,'GausW':0.028,'LornW':0.063}
        self.run_time = 4*7*24*3600. #seconds
        self.interval_time = 3*3600. #seconds
        self.nchan = int(1000)
        self.start_dt = datetime.datetime(2023,1,1,0,0,0)
        self.alpha_list = ['Po210', 'Po218', 'Po214', 'Po216', 'Po212']
    def build(self):
        self.inum = int(self.run_time/self.interval_time)
        self.idata = numpy.zeros((self.inum,self.nchan))
        self.alpha_counts = {}
        for a in self.alpha_list:
            self.alpha_counts[a] = numpy.zeros(self.inum)
        self.livetime = numpy.array([i*self.interval_time for i in range(self.inum)])
        self.ilivetime = numpy.ones(self.inum)*self.interval_time
        self.realtime = self.livetime
        self.irealtime = self.ilivetime
        self.elapsed_time_sec = self.livetime
        self.istarttime = [self.start_dt+i*datetime.timedelta(seconds=self.interval_time) for i in range(self.inum)]
        self.iendtime = [self.start_dt+(i+1)*datetime.timedelta(seconds=self.interval_time) for i in range(self.inum)]
        self.imidtime = [self.start_dt+(i+0.5)*datetime.timedelta(seconds=self.interval_time) for i in range(self.inum)]
        self.sum_spec = numpy.zeros(self.nchan)
        self.channel_energy = (numpy.arange(self.nchan)-self.esc_calib['b'])/self.esc_calib['m']
        self.lmfit_out = self.shape_fit(self.esc_calib)

    class shape_fit():
        def __init__(self, calib):
            self.params = {'GausW':calib['GausW'], 'LornW':calib['LornW']}


class sim_fit(pydan.fit_chain):
    def __init__(self, fit_peaks, N0_U, NTh232):
        super().__init__(fit_peaks)
        self.N0_U = N0_U
        lamb = self.Th_chain_lambdas.T[0]
        self.N0_Th = [NTh232, NTh232*lamb[0]/lamb[1], NTh232*lamb[0]/lamb[2], NTh232*lamb[0]/lamb[3], NTh232*lamb[0]/lamb[4], 0, 0, 0, 0, 0]
        
    def run_sim(self):
        Nts = self.U_chain_pop(self.ts, self.N0_U)
        Nte = self.U_chain_pop(self.te, self.N0_U)
        self.decays_U = (numpy.multiply(( Nte + Nts )/2.0, self.U_chain_lambdas.T).T * self.ilivetime).T
        Nts_Th = self.Th_chain_pop(self.ts, N0_Th)
        Nte_Th = self.Th_chain_pop(self.te, N0_Th)
        self.decays_Th = (numpy.multiply(( Nte_Th + Nts_Th )/2.0, self.Th_chain_lambdas.T).T * self.ilivetime).T

