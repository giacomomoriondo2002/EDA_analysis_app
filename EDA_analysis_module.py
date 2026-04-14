#Questo modulo contiene le funzioni necessarie all'analisi dei dati EDA



import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
from functools import partial
import bioread
from datetime import datetime


##Sezione di estrazione dei driver

def initializer(filename, channel:int=0, skiprows=0, trace_column='second',tvec='fix', fs='auto', markers_mode='auto',
                custom_markers=None, filter=True, t0=0, tf=10, order=8, cutoff_freq='optimize',
                bounds=(1,20), grid_spacing=1, weight=100, skin_param='auto', delimiter=None):
    
    """
    Load, pre-process, and optionally filter a physiological signal from `.acq`, `.txt`, or `.csv` files.

    Parameters
    ----------
    filename : str
        Path to the data file to import.
    channel : int, optional
        Index of the channel to use (only for `.acq` files). Default: 0.
    skiprows : int, optional
        Number of rows to skip at the beginning (only for `.txt`/`.csv`). Default: 0.
    trace_column : str or int, optional
        Column containing the signal to use: 'first', 'second', or a numeric index. Default: 'second'.
    tvec : str or np.ndarray, optional
        Handling of the time axis:
        - 'fix': rebuilds the time from rawtime with fs,
        - 'raw': uses the time stored in the file,
        - 'create': generates a time vector from t0 to tf; only available for `.txt` and `.csv`,
        - array: custom time vector. Default: 'fix'.
    fs : int, float or 'auto', optional
        Sampling frequency. If 'auto', it is estimated. Default: 'auto'.
    markers_mode : str, optional
        Mode for handling markers:
        - 'auto': from file (only `.acq`),
        - 'custom': from custom_markers list,
        - 'add': combines both (only `.acq`). Default: 'auto'.
    custom_markers : list or array, optional
        List of custom temporal markers. Used only with markers_mode='custom' or 'add'.
    filter : bool, optional
        If True, applies a low-pass Bessel filter. Default: True.
    t0 : float, optional
        Start time (only for tvec='create'). Default: 0.
    tf : float, optional
        End time (only for tvec='create'). Default: 10.
    order : int, optional
        Order of the Bessel filter. Default: 8.
    cutoff_freq : float or 'optimize', optional
        Cutoff frequency in Hz or 'optimize' for automatic selection. Default: 'optimize'.
    bounds : tuple, optional
        Search bounds for filter optimization (in Hz). Default: (1, 20).
    grid_spacing : int, optional
        Grid step for filter optimization. Default: 1.
    weight : float, optional
        Relative weight for filter quality. Default: 100.
    skin_param : float, optional
        Parameter representing the threshold thickness before which the weight given to the number of peaks
        (compared to the unfiltered trace) grows exponentially. Default: 'auto'.
    delimiter : str or None, optional
        Delimiter for `.txt` files (e.g., '\\t' for tabulation). If None, autodetect. Default: None.

    Returns
    -------
    dict
        A dictionary with the following keys:
        - 't': time vector (np.ndarray)
        - 'trace': filtered or raw signal (np.ndarray)
        - 'markers': array of temporal markers (np.ndarray)
        - 'fs': sampling frequency 
        - 'filter_info': (cutoff_freq, index) if filter is active and optimized,
                         or only index if cutoff_freq is numeric.

    Notes
    -----
    - Supports only `.acq` (Biopac), `.txt`, and `.csv` files.
    - For `.acq` files, `bioread` is used.
    
    Example
    -------
    >>> result = initializer('example.acq', channel=0, tvec='fix', cutoff_freq=3)
    >>> t = result['t']
    >>> y = result['trace']
    """
    
    typefile = filename[-3:]     #we take the last three letters: it's where the file extection is

    if typefile not in ['txt','acq','csv']:  #supported files check
        raise ValueError('Data file not supported')
    else:

        dt=None                                                #Initialization of used variables
        marktime = np.array([])

        
        if typefile == 'acq':    #If the file is Biopac file           
            Data = bioread.read_file(filename)   #we open the file with Bioread
            #Here we deal with the sample frequency:
            if isinstance(fs,str) and fs=='auto':  #if fs is set on auto we take it from the Data itselfe
                fs = Data.samples_per_second
            elif isinstance(fs,str) and fs!='auto':   #if not the user must insert it manually
                raise ValueError('maybe you meant auto mode? fs keyword can only be an integer, a float or the string "auto" ')
            dt = 1 / fs                                #the t vector dt is calculated
            SC_trace = Data.channels[channel].data    #now we extract the trace
            traw = Data.channels[channel].time_index  #and the time vector that is in the file
            
            # time managing
            if isinstance(tvec,str) and tvec not in ['raw','fix','create']:   #if the uer selected a tvec modality that isn't one of those 
                raise ValueError('check for a typo? This time managing mode is not recognised ')
            if isinstance(tvec, str) and tvec == 'fix':   #If fix has been selected we create a uniformly sampled time vector 
                treal = np.arange(traw[0], traw[-1]+15*dt, dt)
                treal=treal[:len(SC_trace)]  #to be sure we make it a little longer and then we crop it
            elif isinstance(tvec, str) and tvec == 'raw':  #If raw is selected we leave it as it is
                treal = traw
            elif isinstance(tvec, str) and tvec=='create':   #create mode is not avaiable for Bioread files because time is always present in the files
                raise ValueError('create mode not supported for .acq files')
            else:    #this is the custom vector modality: if you insert a time array, that is the time that will be considered
                treal = tvec
                if len(treal) != len(SC_trace):
                    raise ValueError('Incompatible size; try using another time vector')
            
            # markers managing. 
            if markers_mode not in ['auto','custom','add']:  #there are three markers mode
                raise ValueError('Unrecognised marker mode, check for typo')
            if markers_mode == 'auto':  #In this modality we simply extract them from the Bioread file
                marktime = np.array([m.sample_index * dt for m in Data.event_markers])   
            elif markers_mode == 'custom':   #if it's custom the user must insert them manually
                if custom_markers is None:
                    raise ValueError('Custom marker vector required for mode "custom markers"')
                marktime = np.array(custom_markers)
            elif markers_mode == 'add':   #in this case the user selects a serie of markers and adds them to the ones present in the file
                if custom_markers is None:
                    raise ValueError('Custom marker vector required for mode "add"')
                pre_marktime = np.array([m.sample_index * dt for m in Data.event_markers])  
                marktime = np.sort(np.append(pre_marktime, custom_markers)) #we add the markers and sort the marker vector

        elif typefile in ['txt', 'csv']:
            delim = delimiter if typefile == 'txt' else ','    #if the file is a txt or a csv

            #Time managing

            if isinstance(tvec, str) and tvec in ['fix','raw']:   #in those two cases
                data = np.loadtxt(filename, skiprows=skiprows, delimiter=delim)   #we load the time vector in the file
                if data.ndim == 1:   #we must have a time column in the file clearly
                    raise ValueError("File must contain at least two columns for 'fix' or 'raw' mode.")
                #now we have to load the time vector and the trace. The user can specify if the trace is the fist or the secont column in the file
                rawtime = data[:, 0] if trace_column == 'second' else data[:, 1]   
                SC_trace = data[:, 1] if trace_column == 'second' else data[:, 0]
                if tvec=='fix':    #then the fix mode works by creating a vector long as the previous one with the same bounds but in this way we assure that it's uniformly sampled 
                    if isinstance(fs,str) and fs == 'auto':   #if fs is auto we use linspace
                        treal = np.linspace(rawtime[0], rawtime[-1], len(SC_trace))
                        fs = 1 / np.diff(treal).mean()
                    else:
                        dt = 1 / fs   #else the user has to input the sample frequency and we use arange
                        treal = np.arange(rawtime[0], rawtime[-1] + dt, dt)
                else:
                    treal=rawtime    #else we use the time column in the file
                    fs= 1 / np.diff(treal).mean()   #and optain the mean ssample frequency from the file
            elif isinstance(tvec, str) and tvec == 'create':  #we can also create a time vector
                if isinstance(trace_column,str) and trace_column=='first':  #we load the trace column specifying which is the trace column
                    SC_trace = np.loadtxt(filename, skiprows=skiprows, unpack=True, delimiter=delim,usecols=0)
                elif isinstance(trace_column,str) and trace_column=='second':
                    SC_trace = np.loadtxt(filename, skiprows=skiprows, unpack=True, delimiter=delim,usecols=1)
                elif isinstance(trace_column,(float,int)):  #it can also be a number if the file contanins more than a column
                    if isinstance(trace_column,int):
                        SC_trace = np.loadtxt(filename, skiprows=skiprows, unpack=True, delimiter=delim,usecols=trace_column)
                    elif (isinstance(trace_column,float) and int(trace_column)==trace_column):
                        SC_trace = np.loadtxt(filename, skiprows=skiprows, unpack=True, delimiter=delim,usecols=int(trace_column))
                if isinstance(fs,str) and fs == 'auto':  #and as always we can choose whether to use a custom fs or to extimate it 
                    treal = np.linspace(t0, tf, len(SC_trace))
                    fs = 1 / np.diff(treal).mean()
                else:
                    dt = 1 / fs
                    tmax = t0 + (len(SC_trace) + 5)/fs
                    treal = np.arange(t0, tmax, dt)[:len(SC_trace)]
            else:  #in altenative we can always insert a custom array
                if isinstance(trace_column,str) and trace_column=='first':
                    SC_trace = np.loadtxt(filename, skiprows=skiprows, unpack=True, delimiter=delim,usecols=0)
                elif isinstance(trace_column,str) and trace_column=='second':
                    SC_trace = np.loadtxt(filename, skiprows=skiprows, unpack=True, delimiter=delim,usecols=1)
                elif isinstance(trace_column,(float,int)):
                    if isinstance(trace_column,int):
                        SC_trace = np.loadtxt(filename, skiprows=skiprows, unpack=True, delimiter=delim,usecols=trace_column)
                    elif (isinstance(trace_column,float) and int(trace_column)==trace_column):
                        SC_trace = np.loadtxt(filename, skiprows=skiprows, unpack=True, delimiter=delim,usecols=int(trace_column))
                treal = tvec
                fs = 1 / np.diff(treal).mean()
                if len(treal)!=len(SC_trace):   #of course we check for consistency here
                    raise ValueError('Incompatible size; try using another time vector')
        
                

         #Markers managing: auto mode returns an empty array since there are no markers in a txt file

            if markers_mode == 'auto':
                marktime = np.array([])
            elif markers_mode == 'custom':
                if custom_markers is None:
                    raise ValueError('Custom marker vector required for mode "custom markers"')
                   
                marktime = np.array(custom_markers)
            elif markers_mode == 'add':
                raise ValueError('Add mode not supported for txt/csv')
              
        
        # Filtering: we can also filter the loaded trace
        if filter:  #we can activate the filtering via a bolean trigger
            if isinstance(cutoff_freq, str) and cutoff_freq == 'optimize':  #in this case the cutoff frequency is oiptimized
                optfrq, index, BesselFiltr_SC = optimize_filter(  
                    SC_trace,treal, bounds, order=order,
                    grid_spacing=grid_spacing, weight=weight,
                    skin_param=skin_param
                )   #we use the optimize_filter function of this module (see under)
                return {
                    't': treal,
                    'trace': BesselFiltr_SC,
                    'markers': marktime,
                    'fs': fs,
                    'filter_info': (optfrq, index)
                }#we return the results of the function

            elif isinstance(cutoff_freq, (int, float)):  #we can also decide to insert the cutoff frequency by heand
                Wn = 2 * cutoff_freq / fs
                sos = sp.signal.bessel(N=order, Wn=Wn, btype='low', analog=False, output='sos')
                BesselFiltr_SC = sp.signal.sosfiltfilt(sos, SC_trace)   #the filtering is performed by the scipy module. It's a bessel low pass filter
                index = Good_filter_index(
                    BesselFiltr_SC, SC_trace, treal,
                    grid_spacing=grid_spacing, N_m='auto',
                    skin_param=skin_param, weight=weight
                )   #we extimate the goodness of the filter (defined under in the module)
                return {
                    't': treal,
                    'trace': BesselFiltr_SC,
                    'markers': marktime,
                    'fs': fs,
                    'filter_info': index
                }
            else:  #
                raise ValueError('Invalid cutoff_freq: must be int or float when filter is "yes"')
                

        # If no filtering
        return {
            't': treal,
            'trace': SC_trace,
            'markers': marktime,
            'fs': fs
        }














#funzione di Green
def Green_EDA(t, taul, tauv):
    """
    EDA response function (impulse response function).

    Implements the difference of two exponentials, or its limiting form when
    the time constants are approximately equal.

    Parameters
    ----------
    t : array_like
        Time vector at which to evaluate the response.
    taul : float
        Long time constant (τ_l).
    tauv : float
        Short time constant (τ_v).

    Returns
    -------
    response : ndarray
        The impulse response evaluated at times `t`.

    Notes
    -----
    - If `tauv == 0`, the response reduces to a single exponential.
    - If `taul == tauv`, the function uses the mathematical limit
    ``t / τ² * exp(-t / τ)``.
    - If `taul < tauv`, the two values are swapped so that `taul >= tauv`.

    Examples
    --------
    >>> import numpy as np
    >>> t = np.linspace(0, 5, 100)
    >>> y = Green_EDA(t, taul=2.0, tauv=0.5)
    >>> y[:5]
    array([0.        , 0.154..., 0.278..., 0.373..., 0.444...])
    """
    if taul < tauv:    #we swap the parameters since in general tau_l>=tau_v 
        taul, tauv = tauv, taul

    t = np.asarray(t)  # this is done to implement compatibility with scalar inputs
    vec = np.zeros_like(t, dtype=float)
    mask = t >= 0    #the function is 0 forall t<0 by mathematical definition

    if np.isclose(taul, tauv):  # limit case
        tau = taul  # it the case they are almost the same we have the limit expression
        vec[mask] = (t[mask] / tau**2) * np.exp(-t[mask] / tau)
    elif tauv == 0:   #in the case tauv=0
        vec[mask] = (1 / taul) * np.exp(-t[mask] / taul)  #ve have another limiting expression
    else:   #standard case
        vec[mask] = (1 / (taul - tauv)) * (np.exp(-t[mask] / taul) - np.exp(-t[mask] / tauv))
    return vec if vec.shape != () else float(vec)   #and in this case we distinguish an array from a scalar output

#Funzione_di_convoluzione

def convolution(a, b, mode='full', veca=None,vecb=None):


    """
    Compute the convolution between two signals, with optional scaling
    to preserve physical units when time vectors are provided.

    Parameters
    ----------
    a : array_like
        First input signal (1D array).
    b : array_like
        Second input signal (1D array).
    mode : {'full', 'valid', 'same', 'scaled', 'full scaled'}, optional
        Type of convolution to compute:
        - 'full' (default): standard convolution without scaling.
        - 'valid': only points where signals overlap completely.
        - 'same': result has the same length as `a`.
        - 'scaled': convolution scaled by sampling step `dx`
          and cropped/padded to match the length of `a`.
        - 'full scaled': convolution scaled by sampling step `dx`
          with its natural full length, and time vector returned.
    veca : array_like, optional
        Time vector corresponding to signal `a`. Required for
        'scaled' and 'full scaled' modes.
    vecb : array_like, optional
        Time vector corresponding to signal `b`. If None,
        defaults to `veca`.

    Returns
    -------
    conv : ndarray
        Convolved signal.
        - If `mode` in {'full', 'same', 'valid'} → only the convolved values.
        - If `mode='scaled'` → convolved values rescaled and
          cropped/padded to match `a`.
        - If `mode='full scaled'` → tuple (conv, tfull) where `tfull`
          is the reconstructed time vector.
    tfull : ndarray, optional
        Returned only if `mode='full scaled'`. Time vector of the convolution.

    Raises
    ------
    ValueError
        If 'scaled' or 'full scaled' mode is selected without time vectors.
        If input time vectors are not uniformly sampled or have different
        sampling frequencies.
        If length of time vectors does not match the signal length.

    Notes
    -----
    - Uses `scipy.signal.fftconvolve` for efficiency.
    - Scaling by `dx` ensures that convolution has consistent units
      with continuous-time convolution.
    - In 'scaled' mode, zero-padding or cropping is applied
      to align the result with `veca`.

    Examples
    --------
    >>> import numpy as np
    >>> import scipy.signal as sp
    >>> t = np.linspace(0, 1, 100)
    >>> a = np.sin(2*np.pi*5*t)
    >>> b = np.ones(20)
    >>> conv = convolution(a, b, mode='scaled', veca=t)
    >>> conv_full, tconv = convolution(a, b, mode='full scaled', veca=t)
    """

     
    if mode!='scaled' and mode!='full scaled':   #Here me manage the convolution modes already present in the in numpy and scipy functions
        conv=sp.signal.fftconvolve(a,b,mode=mode)
        return conv
    if veca is None:   #we have to check for the presence of the veca array if the user has selected the scaled and full scaled modes
        raise ValueError("Vecx required for modes 'scaled' and 'full scaled' .")
    if vecb is None: #we use the same time vectors
        vecb=veca
    if len(veca) != len(a) or len(vecb)!=len(b):
        raise ValueError("time vectors length must match the vectors one.")   #we must have matching sizes clearly
        # We verify whether the time vectors are uniformly sampled or not. Allclose does that 
    dtsa = np.diff(veca)
    dtsb = np.diff(vecb)
    if not  ((np.allclose(dtsa, dtsa[0], rtol=1e-6, atol=1e-12) and np.allclose(dtsb, dtsb[0], rtol=1e-6, atol=1e-12) )and np.allclose(dtsa[0], dtsb[0], rtol=1e-6, atol=1e-12)) :
        raise ValueError("veca and vecb must be uniformally samopled and with the same frequency.")
    dx = float(dtsa[0])   #we extract the dt form dtsa
    t0full=veca[0]+vecb[0]   #we have toi define the full scaled convolution time vector bounds. The mathematical reason behind those expressions is in the module explanation notebook 
    t0max=veca[-1]+vecb[-1]
    conv=sp.signal.fftconvolve(a,b)    #this funtion uses the FFT and is much faster
    tfull=np.arange(t0full,t0max+10*dx,dx)  #to ensure no sampling error is committed we make the vector longer and then crop at the right dimensions
    tfull=tfull[0:len(conv)]
    if mode=='full scaled':  
        return conv*dx,tfull   #we scale with the differential to approximate the integral
    elif mode=='scaled':  #we adapt for the lenght of veca
        #we might need to padd the vector
        if t0full<=veca[0]:
            new0=int((veca[0]-t0full)/dx)  #no need to add points
            newmax=int(new0+len(veca))
            conv=conv[new0:newmax]*dx
        else:
            Nptoadd=int((t0full-veca[0])/dx)   #we need a o padding before the first point
            conv=np.concatenate((np.zeros(Nptoadd),conv))
            conv=conv[0:len(veca)]*dx
        return conv

#Funzione_di_deconvoluzione

def reg_deconvolution(trace,Green,tvec,*args,mode='discrete',epsilon=None):
    """
    Regularized frequency-domain deconvolution:

        Ff = Ftrace * conj(FG) / (|FG|^2 + eps)

    where the Green kernel is sampled over lags (tau), not over absolute time.

    Parameters
    ----------
    trace : (L,) array_like
        Input signal to be deconvolved.
    Green : callable
        Function `Green(tau, *args)`, causal (tau >= 0).
    tvec : (L,) array_like
        Time vector of the signal (uniformly spaced).
    *args : tuple
        Parameters for the Green function.
    mode : {'discrete', 'continuous'}, optional
        - 'discrete': no correction is applied.
        - 'continuous': divides by `dt` to compensate the integral,
        so that sum ≈ integral.
    epsilon : float or None, optional
        Regularization term; if very small, it is automatically scaled
        relative to |FG|^2.

    Returns
    -------
    f : (L,) ndarray
        Deconvolved signal, same length as the input trace.
    """
    L=len(trace)
    dts = np.diff(tvec)
    if not np.allclose(dts, dts[0], rtol=1e-6, atol=1e-12):    #we check if the time vector is uniformly sampled
        raise ValueError("tvec must be uniformally samopled and with the same frequency.")
    dt=dts[0]
    tau = np.arange(L) * dt    #The convolution must be evaluated on the delays: its a response signal
    g = Green(tau, *args)
    # zero-padding to reduce the cirularity effects of the deconvolution via FFT trasform
    N = 2** int(np.ceil(np.log2(2*L - 1)))  # powe of 2 >= L+L-1 to avoid circular convolution
    Ftrace=sp.fft.rfft(trace,n=N)    #we use rfft because we know that the trace is a real vector: it increases the performances of the code
    FG=sp.fft.rfft(g,n=N)
    if epsilon is None or epsilon <= 0:      #its scales with the kernel value to better adapt
        eps = 1e-12 + 1e-6* (np.abs(FG)**2).max()   #default option
    else:
        eps = 1e-12+epsilon * (np.abs(FG)**2).max()  #custom choice 
    Ff=Ftrace*np.conj(FG)/(np.abs(FG)**2+eps)     
    f=sp.fft.irfft(Ff,n=N)[0:L]     #we deconvolve and then cut the padded section
    l=1
    if mode=='discrete':
        l=1
    elif mode=='continuous':
        l=np.diff(tvec)[0]   #we have to divide by the differntial because in the continuous: conv = ∫ g(τ) u(t-τ) dτ
    
    return f/l  # 



#Attention: old function, do not use

#funzione che fornisce la ROI, ovvero dove la convoluzione con la Green del driver è abbastanza vicino (quantitativo) alla traccia originale

def Roi_finder(trace,tvec,Green,*args,oscillation_costant=10,trash_hold_ROI=0.005,dur_min=15):   #non deve restituire un vettore vuoto
    regdriver=reg_deconvolution(trace,Green,tvec,*args,mode='continuous')  #questo servirà per rendere il tutto compatibile nelle operazioni
    fs=int(1/np.diff(tvec)[0])
    meanregdriv=np.mean(regdriver[int(len(regdriver)/5):int(4*len(regdriver)/5)])  #faccio la media del segnale tra 1/5 e i 4/4 della sua dirata
    devregdriver=np.std(regdriver[int(len(regdriver)/5):int(4*len(regdriver)/5)])
    tintr=np.array([0])
    while (len(tintr)/fs<dur_min) and meanregdriv+oscillation_costant*devregdriver<np.abs(regdriver).max() : #sicuro questo
        mask= np.logical_and(meanregdriv+oscillation_costant*devregdriver>regdriver,meanregdriv-oscillation_costant*devregdriver<regdriver)
        trealcropped=np.copy(tvec[mask])
        regdrivercropped=np.copy(regdriver[mask])  #tolgo il pezzo problematico: anche quell punto alla fine va tolto: devo togliere solo due punti per ottnere questo
        convolvvec=Green(trealcropped,*args)
        testvec=convolution(regdrivercropped,convolvvec,mode='scaled',vecx=trealcropped)
        diffvecperc=np.abs(testvec-trace[mask])/trace[mask]
        tintr=trealcropped[diffvecperc<trash_hold_ROI]
        oscillation_costant+=5
    if len(tintr)>0:
        validation=[-1,-1,0]
        i=2
        oscillation_costantvec=[0,0,oscillation_costant]
        while ((validation[i]>validation[i-2] or validation[i]>validation[i-1])  or validation[i]==0) and meanregdriv+oscillation_costant*devregdriver<np.abs(regdriver).max() : #poi allungo
            mask= np.logical_and(meanregdriv+oscillation_costant*devregdriver>regdriver,meanregdriv-oscillation_costant*devregdriver<regdriver)
            trealcropped=np.copy(tvec[mask])
            regdrivercropped=np.copy(regdriver[mask])  
            convolvvec=Green(trealcropped,*args)
            testvec=convolution(regdrivercropped,convolvvec,mode='scaled',vecx=trealcropped)
            denominator = trace[mask]
            denominator[denominator == 0] = 1e-12  # o altro piccolo valore
            diffvecperc = np.abs(testvec - trace[mask]) / denominator
            tintr=trealcropped[diffvecperc<trash_hold_ROI]
            oscillation_costant+=1
            oscillation_costantvec.append(oscillation_costant)
            i+=1
            validation.append(len(tintr))
        best=np.argmax(validation)-1
        bestosccost=oscillation_costantvec[best]
        mask2= np.logical_and(meanregdriv+bestosccost*devregdriver>regdriver,meanregdriv-bestosccost*devregdriver<regdriver)
        trealcropped2=np.copy(tvec[mask2])
        regdrivercropped2=np.copy(regdriver[mask2])  
        convolvvec2=Green(trealcropped2,*args)
        testvec2=convolution(regdrivercropped2,convolvvec2,mode='scaled',vecx=trealcropped2)
        denominator2 = trace[mask2]
        denominator2[denominator2 == 0] = 1e-12  # o altro piccolo valore
        diffvecperc2 = np.abs(testvec2 - trace[mask2]) / denominator2
        tintr2=trealcropped2[diffvecperc2<trash_hold_ROI]
        driverintr=regdrivercropped2[diffvecperc2<trash_hold_ROI]
    else:
        raise ValueError("len(tintr)=0, non ci sono punti selezionabili")
    return tintr2,driverintr,diffvecperc2[diffvecperc2<trash_hold_ROI].mean()




#This function patches the trace with C1 brenches that goes to 0 with a 0 derivative: it helps to regolarize the deconvoluzion


def patcher(trace,tvec,d='auto',atol=1e-10):
    """
    Extends (patches) the trace at the beginning and end with squared half-sine waves,
    matched in value and slope at the boundaries, to stabilize FFTs/deconvolutions.

    Parameters
    ----------
    trace : (N,) array_like
        Input signal.
    tvec : (N,) array_like
        Time vector (uniformly sampled).
    d : float or {'auto'}
        Half-period (s) of the base sine wave. If 'auto', the signal duration is used.
    atol : float
        Tolerance threshold for “almost zero” tests.

    Returns
    -------
    tnew : ndarray
        New time vector with patch applied.
    patched_trace : ndarray
        Signal with patches at the beginning and end.
    t0, tf : float
        Limits of the original segment within (tnew, patched_trace).
    """
    if trace.ndim != 1 or tvec.ndim != 1 or trace.size != tvec.size:   #input check
        raise ValueError("trace and tvec must be 1D and have the same length.")
    dts = np.diff(tvec)
    if not np.allclose(dts, dts[0], rtol=1e-6, atol=1e-12):   #sample uniformity check
        raise ValueError("tvec must be uniformly sampled.")
    dt = float(dts[0])
    fs = 1/ dt
    if isinstance(d,str) and d=='auto':    #patch lenght settings: d can be either custo or auto (lenght in seconds)
        d=len(trace)*dt     #the same lenght of the trace: this is found to work well 
    elif d<=0:
        raise ValueError('d must be positive')   #d input check
    else: 
        d=d
    #back patch
    af=trace[-1]
    bf=np.diff(trace)[-1]*fs  #a and b are the value of the function and of the diff vector in the first point, respectly. It's very important that the values are exatly those or the deconvolution will diverge
    #front patch
    a0=trace[0]
    b0=np.diff(trace)[0]*fs  
    if a0>atol and af>atol:    #if we have to patch both sides
        K0=a0+(d*b0/np.pi)**2/a0   #K0 and epsilon0 are exitemated from those expressions
        arg0=(2*d*b0)/(np.pi*K0)
        arg0=np.clip(arg0,-1,1)
        epsilon0=(d/np.pi)*np.arcsin(arg0)
        test00=K0*np.sin((np.pi/(2*d))*(d-epsilon0))**2  #There are two possibles expressions due to the simmetry of the sine function (the actual solution of sin(x)=y is arcsin(x) and pi-arcsin(x)). To determine wich one is the appropriate one for the given variables we physically check.
        test01=K0*np.sin((np.pi/(2*d))*epsilon0)**2   
        if np.abs(trace[0]-test00)<np.abs(trace[0]-test01):
            P0=d-epsilon0    #if the first one is the right choiche then the point of contact between the trace and the patch (P0) is this one
        else:
            P0=2*d+epsilon0    #in the other case is this one
        l0=P0   #l0 is the real lenght of the patch. It can be shortsr or much longer than d depending on the different conditions of the trace to patch
        Kf=af+(d*bf/np.pi)**2/af    
        argf=(2*d*bf)/(np.pi*Kf)
        argf=np.clip(argf,-1,1)
        epsilonf=(d/np.pi)*np.arcsin(argf)
        test10=Kf*np.sin((np.pi/(2*d))*(d-epsilonf))**2  #we do the same for the ending part
        test11=Kf*np.sin((np.pi/(2*d))*epsilonf)**2
        if np.abs(trace[-1]-test10)<np.abs(trace[-1]-test11):
            Pf=d-epsilonf
        else:
            Pf=epsilonf
        
        lf=2*d-Pf  #lenght of the ending patch time vector in seconds.  
        t_patch0=np.arange(0,l0+dt,dt)    #this is the front patch tvector
        t_patch0=t_patch0-(t_patch0[-1]-P0)
        t_patchf=np.arange(Pf,Pf+lf+dt,dt)   #ending part 
        t_patchf=t_patchf-(t_patchf[0]-Pf)
        tnew=np.concatenate([t_patch0[:-1],tvec+P0,t_patchf[1:]-Pf+P0+tvec[-1]])   #new time vector
        patched_trace=np.zeros(len(tnew))    
        patched_trace[0:len(t_patch0)]=K0*np.sin((np.pi/(2*d))*t_patch0)**2   #here we insert the pieces in the patched trace vector
        patched_trace[len(t_patch0)-1:len(tvec)+len(t_patch0)-1]=trace
        patched_trace[len(tvec)+len(t_patch0)-2:]=Kf*np.sin((np.pi/(2*d))*t_patchf)**2
        t0=l0    #and we generate the time stamps to isolate the trace later in the code
        tf=l0+tvec[-1]
    elif a0<=atol and af>atol:   #case with only the final patch to be made. Works exactly as shown above
        Kf=af+((d*bf/np.pi)**2)/af
        arg=(2*d*bf)/(np.pi*Kf)
        arg=np.clip(arg,-1,1)
        epsilonf=(d/np.pi)*np.arcsin(arg)
        test10=Kf*np.sin((np.pi/(2*d))*(d-epsilonf))**2  
        test11=Kf*np.sin((np.pi/(2*d))*epsilonf)**2
        if np.abs(trace[-1]-test10)<np.abs(trace[-1]-test11):
            Pf=d-epsilonf
        else:
            Pf=epsilonf
        
        lf=2*d-Pf
        t_patchf=np.arange(Pf,Pf+lf+dt,dt)
        t_patchf=t_patchf-(t_patchf[0]-Pf)
        tnew=np.concatenate([tvec,t_patchf[1:]-Pf+tvec[-1]])
        patched_trace=np.zeros(len(tnew))
        patched_trace[0:len(tvec)]=trace
        patched_trace[len(tvec)-1:]=Kf*(np.sin((np.pi)/(2*d)*t_patchf))**2
        t0=0
        tf=tnew[len(tvec)-1]

    elif a0>atol and af<=atol:  #case with only the fornt patch to be made. Works exactly as shown above
        K0=a0+((d*b0/np.pi)**2)/a0
        arg=(2*d*b0)/(np.pi*K0)
        arg=np.clip(arg,-1,1)
        epsilon0=(d/np.pi)*np.arcsin(arg)
        test00=K0*np.sin((np.pi/(2*d))*(d-epsilon0))**2  #sarebbe il coseno
        test01=K0*np.sin((np.pi/(2*d))*epsilon0)**2
        if np.abs(trace[0]-test00)<np.abs(trace[0]-test01):
            P0=d-epsilon0
        else:
            P0=2*d+epsilon0
        
        l0=P0
        t_patch0=np.arange(0,l0+dt,dt)
        t_patch0=t_patch0-(t_patch0[-1]-P0)
        tnew=np.concatenate([t_patch0[:-1],tvec+P0])
        patched_trace=np.zeros(len(tnew))
        patched_trace[len(t_patch0):]=trace
        patched_trace[0:len(t_patch0)]=K0*(np.sin((np.pi)/(2*d)*t_patch0))**2
        t0=tnew[len(t_patch0)]
        tf=tnew[-1]
    else: #there can also be a trace that reuires no patching. It's better to adpat the functiom to this eventuality since it could be used inside cycles
        tnew = tvec.copy()
        patched_trace = trace.copy()
        t0, tf = tvec[0], tvec[-1]


    # Guard against boundary-rounding artifacts that can create one off-grid jump
    # at the patch/trace junction after cropping or ROI selection.
    if len(tnew) > 1:
        dts_new = np.diff(tnew)
        if not np.allclose(dts_new, dts_new[0], rtol=1e-6, atol=1e-12):
            tnew = tnew[0] + np.arange(len(tnew)) * dt
            start_idx, stop_idx = best_index_finder(tnew, t0, tf, mode='loose')
            t0 = float(tnew[start_idx])
            tf = float(tnew[stop_idx])

    return tnew,patched_trace,t0,tf    #this is the tuple the function gives out


#Filtering: Those functions deals with the optimal filtering issue

def absolute_grid_sum(trace,tvec,grid_spacing=0.5,return_grid=False):   #It's inspired to INterp_grid
    """
    Computes the absolute sum of windowed signal sums over a time grid.

    Parameters
    ----------
    trace : array_like
        Signal to analyze.
    tvec : array_like
        Time vector (uniformly sampled).
    grid_spacing : float, optional
        Grid spacing in seconds. Default = 0.5.
    return_grid : bool, optional
        If True, also returns the grid center times and per-cell contributions.

    Returns
    -------
    absolute_grid_difference : float
        Sum of the absolute values of the sums over the grid windows.
    tgrid, grid_diff : ndarray, optional
        Returned only if `return_grid=True`.
    """
    dts = np.diff(tvec)
    if not np.allclose(dts, dts[0], rtol=1e-6, atol=1e-12):
        raise ValueError("tvec must be uniformally sampled")
    dt=dts.mean()    #This is the sample rate uniformity test we have used frequently
    int_step=int(grid_spacing/dt)   #We calculate the index step based on the idea that tvec(i+1)=tvec(i)+dt
    grid=np.arange(int_step,len(tvec),int_step,dtype=int)  #we build the grid index: we just need this
    grid_diff=np.zeros(len(grid))   #We preallocate the space
    if len(grid)==0:
        raise ValueError("empty grid")  #we avoid this situation
    else:
        for i in range(len(grid)):  #now we have to cycle on the grid index. We take the points around the i point of the grid. If P_i is the i-th point of the grud then we take all of the points in [P_(i-1),P_(i+1)]
            if len(grid)==1:                #if the grid is made of only one point
                maskinter=range(0,len(trace))      #we take all of the points in the trace
            else:
                if i==0:                                  #first point: P_(-1):=trace[0] clearly
                    maskinter=range(0,grid[i+1])
                elif i==len(grid)-1:                              #P_(len(grid)):=trace[-1]
                    maskinter=range(grid[i-1],len(trace))
                else:
                    maskinter=range(grid[i-1],grid[i+1])     #in most of the cases we simply apply the rule above 
            if len(trace[maskinter])>0:
                grid_diff[i]=np.sum(trace[maskinter])   #if in the interval there is at least one point we sum all the values
            else:
                grid_diff[i]=np.nan   #else we put the sum to nan
        
    mask=np.isnan(grid_diff)   #here we search for the nans
    grid_diff=grid_diff[~mask]  #we eliminate the points
    absolute_grid_difference=np.sum(np.abs(grid_diff))   #then we sum all of the points in absolute values
    if not return_grid:
        return absolute_grid_difference 
    else:
        tgrid=tvec[grid]   #if needed we extract the time grid
        tgrid=tgrid[~mask]   #and we eliminate and eliminate the nans
        return absolute_grid_difference,tgrid,grid_diff   #we can also return the grid 


def Good_filter_index(Bessel_filtr_trace,original_trace,tvec,grid_spacing=0.5,N_m='auto',skin_param='auto',weight=100):
    """
    Filter quality index = distance from the original trace (measured on a grid)
    + penalty for spurious oscillations (based on the number of extrema).

    Parameters
    ----------
    bessel_filtered_trace : array_like
        Filtered trace.
    original_trace : array_like
        Original (unfiltered) trace.
    tvec : array_like
        Uniformly sampled time vector (same length as the traces).
    grid_spacing : float
        Spacing (s) used for the grid-based distance measure.
    N_m : {'auto', int}
        Expected number of extrema. If 'auto', it is estimated from the original trace.
    skin_param : float
        “Softness” parameter controlling the oscillation penalty (see Notes).
    weight : float
        Weight of the grid-based difference term relative to the oscillation penalty.

    Returns
    -------
    index : float
        Value of the index: lower is better.
    """
    diff=Bessel_filtr_trace-original_trace   #we calculate the difference between the trace and the filtered trace
    absgridsum=absolute_grid_sum(diff,tvec,grid_spacing=grid_spacing)   #and then the absolute grid sum of the difference
    indextr,_,_=extr_finder(Bessel_filtr_trace)   #then we take the number of extramnts in the filtered trace; the function is defined under
    dts = np.diff(tvec)     #This is the sample rate uniformity test we have used frequently
    if not np.allclose(dts, dts[0], rtol=1e-6, atol=1e-12):
        raise ValueError("tvec must be uniformally sampled")
    duration = float(tvec[-1] - tvec[0])      #we evaluate the duration of the trace
    if duration <= 0:   
        raise ValueError("tvec must be stricly increasing")   #routine check
    absgridsum=absgridsum/duration  #we normalize for the duration
    if N_m=='auto':   #we can also give the number of extremant manually: faster
        indextrraw,_,_=extr_finder(original_trace)   #or calculate it if necessary
        N_m=len(indextrraw)
    if isinstance(skin_param,str) and skin_param=='auto':   
        skin_param=5*N_m/100   #The oscillation penalty is mild at first and becomes sharply increasing; starting around 0.95 N_m it diverges, effectively forbidding solutions that approach or exceed this threshold.
    s=np.log((N_m/12)*skin_param)/np.log(7*(N_m-skin_param)/10)
    k=len(indextr)  #number of extremant in the filtered trace
    with np.errstate(over='ignore'):   #we might get an overflow warning, but we will deal with it
        val = 5.0 * (k - (N_m - skin_param))
        exp_term = np.exp(np.clip(val, -100.0, 700.0))  # no overflaw
    Nindex=k+exp_term+(1/skin_param)*k**s   #oscillatin index 
    index=Nindex+weight*absgridsum    #now we have defined an error with sum of the two parts
    return index

def optimize_filter(trace_to_filter,tvec,bounds,order=8,grid_spacing=0.5,weight=100,skin_param='auto',return_filtered=True):
    N_max=len(extr_finder(trace_to_filter)[0])
    """
    Selects the cutoff frequency (Bessel low-pass) that minimizes a quality index
    (`Good_filter_index`) and optionally returns the filtered signal.

    Parameters
    ----------
    trace_to_filter : array_like
        Signal to be filtered.
    bounds : tuple
        Search range for the cutoff frequency, given as (low, high) or 
        (low, high, step) in Hz.
    order : int
        Order of the digital Bessel filter.
    grid_spacing, weight, skin_param : see `Good_filter_index`.
    return_filtered : bool
        If True, also return the best filtered signal.
    tvec : array_like or None
        Time vector, used to infer the sampling frequency and required by
        `Good_filter_index`.

    Returns
    -------
    optfreq : float
        Optimal cutoff frequency.
    best_index : float
        Minimum value of the quality index.
    filtered : ndarray, optional
        Best filtered signal. Returned only if `return_filtered=True`.
    """
    if len(bounds)==2:  #in case the user don't specify the step: we use 1 as default
        cut_off=np.arange(bounds[0],bounds[1]+1,1)
    elif len(bounds)==3:
        cut_off=np.arange(bounds[0],bounds[1]+1,bounds[2])   #otherwise we use the selected step
    indexv=np.zeros(len(cut_off))      #vectors of the good_filter_indexes
    tvec = np.asarray(tvec, dtype=float)   #we need it to be a numpy array
    dts = np.diff(tvec)   #usual check
    if not np.allclose(dts, dts[0], rtol=1e-6, atol=1e-12):
        raise ValueError("tvec must be uniformally sampled")
    dt = float(dts[0])
    fs = 1 / dt   #sample freuqnecy
    for i,cutoff_freq in enumerate(cut_off):    
        # Normalize to Nyquist frequency (Wn = 2*fc/fs)
        Wn = 2 * cutoff_freq / fs    #this is the parameter for the cutoff frequency
        # validation
        if not (0.0 < Wn < 1.0):   #it needs to be in this between 0 and 1 due to the Nyquist theorem
            indexv[i] = np.inf   #if not we give infinite penality to this frequency
            continue
        sos = sp.signal.bessel(N=order, Wn=Wn, btype='low', analog=False, output='sos')   #we build the base data
       
        try:    #now we have 3 possibilities based on the funtioning of this sicpy funtion
            BesselFiltr_SC = sp.signal.sosfiltfilt(sos, trace_to_filter)  # zero-phase
        except ValueError:
            # more tollerant Fallback 
            try:
                BesselFiltr_SC = sp.signal.sosfiltfilt(sos, trace_to_filter, method='gust')
            except Exception:
                # ultimate fallback: forward-only (no zero phase, but also no crushes)
                BesselFiltr_SC = sp.signal.sosfilt(sos, trace_to_filter)
        try:
            indexv[i]=Good_filter_index(BesselFiltr_SC,trace_to_filter,tvec,N_m=N_max,grid_spacing=grid_spacing,weight=weight,skin_param=skin_param)  #we evaluate the index of the filter
        except Exception: 
            indexv[i] = np.inf   #any errors will be dealt with by putting the index to infinity
    optfreq=cut_off[indexv.argmin()]     #we take the cutoff frequency with the lowest index
    if return_filtered:  #in this case we also filter the signal and return it
        Wnopt = 2 * optfreq / fs   
        if not (0.0 < Wnopt < 1.0):
            indexv[i] = np.inf
            raise ValueError("Cutoff ottimale fuori banda digitale; rivedere bounds/fs.")
        sosopt = sp.signal.bessel(N=order, Wn=Wnopt, btype='low', analog=False, output='sos')
        try:
            BesselFiltr_SC = sp.signal.sosfiltfilt(sosopt, trace_to_filter)  # zero-phase
        except ValueError:
            try:
                BesselFiltr_SC = sp.signal.sosfiltfilt(sosopt, trace_to_filter, method='gust')
            except Exception:
                BesselFiltr_SC = sp.signal.sosfilt(sosopt, trace_to_filter)
        return optfreq,indexv.min(),BesselFiltr_SC
    else:   #or we just return index and cutoff frequecy
        return optfreq,indexv.min()





#This part is to optimize the driver filtering for the optimization routine:


def filter_grid(patched_trace,patched_tvec,t0,tf,bounds,optimize_frequency_bounds=(1,15),Green=Green_EDA,Npoints:tuple=(5,5),order=8,grid_spacing=0.5,weight=100,skin_param='auto'):
    

    """
Evaluates, on a parameter grid (tau_l, tau_v), the best cutoff frequency
for the Bessel filter of the deconvolved driver.

Parameters
----------
patched_trace : (N,) array_like
    Patched signal to be deconvolved.
patched_tvec : (N,) array_like
    Time vector (uniform sampling) corresponding to `patched_trace`.
t0, tf : float
    Limits of the patching window in seconds **within** `patched_tvec`.
    Index selection uses nearest-value search.
bounds : sequence or ndarray, shape (2, 2)
    IRF parameter limits: ((tau_l_min, tau_l_max), (tau_v_min, tau_v_max)).
optimize_frequency_bounds : tuple[int|float, int|float], default (1, 15)
    Integer range of cutoff frequencies (Hz) tested by `optimize_filter`.
Npoints : tuple[int, int], default (5, 5)
    Number of grid points (n_tau_l, n_tau_v).
order : int, default 8
    Bessel filter order used in `optimize_filter`.
grid_spacing : float, default 0.5
    Time spacing (s) of the grid used by `optimize_filter` for its internal metrics.
weight : float, default 100
    Weight of the "absolute grid sum" component in the filter quality index 
    (see your `Good_filter_index`).
skin_param : float or 'auto', default 'auto'
    "Skin/penalty" parameter passed to `Good_filter_index` (also accepts 'auto' if handled downstream).
Green : callable, keyword-only, default `Green_EDA`
    Impulse Response Function: `Green(t, tau_l, tau_v) -> array`. If None, uses `EDA.Green_EDA` if available.

Returns
-------
grid_dict : dict
    Dictionary with the following keys:
    
    - 'grid' : ndarray, shape (Npoints[0], Npoints[1], 3)
        For each (i, j): [tau_l, tau_v, optfreq].
    - 'order' : int
        Order used to compute the filter.
    - 'Green': func
        Green function used to compute de gird
    - 'grid_spacing': float
    - 'weight': float
    - 'skin_param': float
"""

    dts = np.diff(patched_tvec)   #the used test 
    if not np.allclose(dts, dts[0], rtol=1e-6, atol=1e-12):
        raise ValueError("`patched_tvec` must be uniformally sampled")  

    bounds = np.asarray(bounds, dtype=float)   #we want numpy arrays
    #input shape contol

    if bounds.shape != (2, 2):
        raise ValueError("`bounds` must be (2, 2) shaped: [[tau_l_min, tau_l_max],[tau_v_min, tau_v_max]].")
    tau_l_min, tau_l_max = bounds[0]   
    tau_v_min, tau_v_max = bounds[1]
    if tau_l_min >= tau_l_max or tau_v_min >= tau_v_max:   
        raise ValueError("`bounds` limits must satisfy min < max for both parameters.")
    
    if not (isinstance(Npoints, (tuple, list)) and len(Npoints) == 2):
        raise ValueError("`Npoints` must be a tuple/list (n_tau_l, n_tau_v).")
    nL, nV = int(Npoints[0]), int(Npoints[1])
    if nL <= 0 or nV <= 0:
        raise ValueError("`Npoints` values must be positive.")

    taul = np.linspace(tau_l_min, tau_l_max, nL)
    tauv = np.linspace(tau_v_min, tau_v_max, nV)   #we generate the tau vectors
    
    #spacegridx,spacegridy=np.meshgrid(tauv,taul)
    start,stop=best_index_finder(patched_tvec,t0,tf)
    if start > stop:
        start, stop = stop, start
    # we make sure that the stop index exists 
    stop = min(stop, patched_tvec.size - 1)
    tvec=patched_tvec[start:stop+1]-patched_tvec[start]    #this is the normal tvec
    gridval=np.zeros(shape=(Npoints[0],Npoints[1],3))    #we built the matrix. It's a N_1xN_2x3 matrix
    for i in range(len(taul)):
        for j in range(len(tauv)):   #we cycle on the fist 2 dimensions of the matrix
            x=(taul[i],tauv[j])   #the point in the tau spaces
            regdriver_patch=reg_deconvolution(patched_trace,Green,patched_tvec,*x,mode='continuous')  #we evaluate the deconvolution
            regdriver=regdriver_patch[start:stop+1]  #we are only intrested in the real trace deconvolution
            optfr,_=optimize_filter(regdriver,tvec,optimize_frequency_bounds,return_filtered=False,order=order,grid_spacing=grid_spacing,
                                            weight=weight,skin_param=skin_param)   #we evaluate the optimized index filter
            gridval[i,j]=(taul[i],tauv[j],optfr)  #and save it in the matrix
        
    return {'grid': gridval, #we return many infornation: the uer is not kept to remember all of the settings precedently set
            'order': order, 
            'Green': Green,
            'grid_spacing': grid_spacing,
            'weight': weight,
            'skin_param': skin_param
            }
            
    
        

def opt_frequency_reader(taul,tauv,grid):   #this function just reads the grid
    """
    Returns the optimal cutoff frequency at the grid point closest to (taul, tauv).
    
    Parameters
    ----------
    taul, tauv : float
        Target coordinates.
    grid : dict
        Output of `filter_grid`, key 'grid'; ndarray of shape (nL, nV, 3),
        where [..., 0] = tau_l, [..., 1] = tau_v, [..., 2] = optfreq.
    
    Returns
    -------
    optfreq : float
        The optimal cutoff frequency corresponding to the closest grid point.
    """
    mattest=grid[:,:,:2]-np.array([taul,tauv])    #we calculate the difference to have a differnce grid
    dist=np.sum(np.square(mattest),axis=2)   #we square it and sum it: it's a distance vector matrix from the 0
    indmin=np.unravel_index(np.argmin(dist,keepdims=True),dist.shape)   #we search for the lowest value of the norm of the vectors
    return grid[indmin].flatten()[-1]   #and then return the requested frequency 

            


def grid_based_filter(driver,tvec,grid_dict,taul,tauv,order='auto',return_index_and_cutoff=False):
        """
    Apply a Bessel low-pass whose cutoff is looked up from a parameter grid
    (produced by `filter_grid`) at the grid point closest to (taul, tauv).

    Parameters
    ----------
    trace : (N,) array_like
        Signal to filter (1D).
    tvec : (N,) array_like
        Time vector (uniformly sampled). Used to infer fs.
    grid_dict : dict
        Output from `filter_grid`. Must contain:
          - 'grid': ndarray (nL, nV, 3) where [...,0]=tau_l, [...,1]=tau_v, [...,2]=optfreq
          - 'order': int used when building the grid
          - 'Green': The green Function used to calculate the grid
          - 'grid_spacing': the grid spacing of the filter index used
          -  weight': the weight param of the filter index used
          - 'skin_param': the skin_param param of the filter index used
    taul, tauv : float
        Target (tau_l, tau_v) at which to read the cutoff.
    order : int or 'auto', default 'auto'
        Bessel filter order. If 'auto', uses `grid_dict['order']`.
    return_index_and_cutoff : bool, default False
        If True, also returns the quality index (Good_filter_index) and the cutoff used.
    Returns
    -------
    y : (N,) ndarray
        Zero-phase filtered signal (fallback to causal if needed).
    index, cutoff_freq : float, float, optional
        Returned only if `return_index_and_cutoff=True`.

    Notes
    -----
    Requires:
      - `opt_frequency_reader(taul, tauv, grid_dict)` available in the namespace.
      - `Good_filter_index(...)` if `return_index_and_cutoff=True`.
    """
        #low lwvwl controls
        trace = np.asarray(driver)
        if trace.ndim != 1:
            raise ValueError("`driver` must be 1D.")

        # fs: may be auto or given by the user
       
        if tvec.ndim != 1 or tvec.size != trace.size:
            raise ValueError("`tvec` must be 1D and have the same lenght of `trace`.")
        dts = np.diff(tvec)   #uniformity control
        if not np.allclose(dts, dts[0], rtol=1e-6, atol=1e-12):
            raise ValueError("`tvec` must be uniformally sampled")
        fs = float(1.0 / dts[0])
       
        if isinstance(order,str) and order=='auto':  #we can read the order of the filter direclty from the input
            order=grid_dict['order']
        grid=grid_dict['grid']
        cutoff_freq=opt_frequency_reader(taul,tauv,grid)  #we use the reader to estratc it from the grid
        Wn = 2 * cutoff_freq / fs    
        if not (0.0 < Wn < 1.0):
            raise ValueError(f"cutoff_freq out of range: fc={cutoff_freq} Hz, fs={fs} Hz ⇒ Wn={Wn:.3g}. "
                         "it must be 0 < 2*fc/fs < 1.")
        sos = sp.signal.bessel(N=order, Wn=Wn, btype='low', analog=False, output='sos')
        Besselfiltered_trace = sp.signal.sosfiltfilt(sos, trace)   #and then we filter
        
        if return_index_and_cutoff:    #and evaluate the index if needed
            grid_spacing=grid_dict['grid_spacing']
            skin_param=grid_dict['skin_param']
            weight=grid_dict['weight']
            index = Good_filter_index(
                Besselfiltered_trace, trace, tvec,
                grid_spacing=grid_spacing,
                N_m='auto',
                skin_param=skin_param,
                weight=weight
            )

            return Besselfiltered_trace,index,cutoff_freq
        else:  #or not
             return Besselfiltered_trace








#Ariver Dnalysis: extraction of phasic and tonic part




def extr_finder(trace):
    """
    This function finds local extrema (maxima and minima) in a one-dimensional signal.

    Parameters
    ----------
    trace : array_like
        One-dimensional signal to analyze.

    Returns
    -------
    extr_ind : list of int
        Indices of all critical points (local maxima or minima).
    max_ind : list of int
        Indices of local maxima.
    min_ind : list of int
        Indices of local minima.

    Notes
    -----
    - An extremum is detected when the sign of the first-difference derivative changes.
    - Plateaus (flat regions) may be classified as local minima.
    - Extrema at the signal boundaries are not considered.
    """
    dtrace = np.diff(trace)

    #OLD procedure. It's not optimal because of the cyclings required.

    # zero_ind = []
    # extr_ind=[]

    # # Trova i punti dove il segno della derivata cambia (massimi o minimi)
    # for i in range(len(dtrace) - 1):
    #     if dtrace[i] * dtrace[i + 1] <= 0:
    #         zero_ind.append(int(i))
    #         extr_ind.append(int(i+1))


    # max_ind = []
    # min_ind=[]
    # for ind in zero_ind:
    #     # Verifica se è un massimo locale
    #     if trace[ind] <= trace[ind + 1] >= trace[ind + 2]:
    #         max_ind.append(int(ind + 1))
    #     else:
    #         min_ind.append(int(ind+1))

    #Optimixed procedure: no cycle and just vectorisation

    diffshiftup=dtrace[1:]
    diffshiftdown=dtrace[:-1]
    prodvec=diffshiftup*diffshiftdown  #the relevant index is the down one
    zero_ind=np.array(np.nonzero(prodvec<=0),dtype=int)[0]  #index in prodvec where there is a 0==>we have to shift it since diff loses an index
    extr_ind=zero_ind+1

    #Now we identify which point is a maximum ad which a minum 
    points=trace[extr_ind]   #the extremants found
    pointsup=trace[extr_ind+1]  #points immediatly after the extremants
    pointsdown=trace[extr_ind-1]  #points immediatly before the extremats
    
    testup=points-pointsup     
    testdown=points-pointsdown
    maskmaxup=testup>=0
    maskmaxdown=testdown>=0
    totmask=maskmaxup*maskmaxdown   #In this mask the True value are given only to the maxima points

    max_ind=extr_ind[totmask]
    min_ind=extr_ind[~totmask]
   
    

    return extr_ind, max_ind, min_ind



#This function is made to find the relevant peaks

def rel_peaks_finder(trace,delta,toll=0,return_extremant_indiced=False):
    """
    Finds "relevant" local peaks in a one-dimensional signal, based on a minimum 
    amplitude difference (`delta`) compared to neighboring extrema.

    Parameters
    ----------
    trace : array_like
        One-dimensional signal to analyze.
    delta : float
        Minimum amplitude difference a peak must exceed with respect to its adjacent 
        minima (or the signal boundaries) to be considered relevant.
    toll : int, optional, default=0
        Tolerance for including nearby secondary peaks that do not fully meet the 
        `delta` criterion. If within `toll` extrema of a valid peak, they are 
        considered relevant as well.
    return_extremant_indiced : bool, optional, default=False
        If True, also returns all extrema indices (maxima and minima) detected 
        by `extr_finder`.

    Returns
    -------
    relevant : list of int
        Indices of relevant local peaks.
    extr_ind : list of int, optional
        Indices of all extrema (maxima and minima) in the signal. Returned only if 
        `return_extremant_indiced=True`.
    maxind : list of int, optional
        Indices of local maxima in the signal. Returned only if 
        `return_extremant_indiced=True`.
    minind : list of int, optional
        Indices of local minima in the signal. Returned only if 
        `return_extremant_indiced=True`.

    Notes
    -----
    - The function uses `extr_finder` to detect local maxima and minima.
    - A peak is considered relevant if it exceeds `delta` compared to both 
    neighboring minima (or compared to signal edges for the first/last extrema).
    - The `toll` parameter allows capturing secondary peaks that are close to 
    relevant ones and exceed the threshold on at least one side.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.array([0, 1, 0, 2, 0, 1, 0])
    >>> relevant, extr_ind, maxind, minind = relevant_peaks_finder(
    ...     x, delta=0.5, return_extremant_indiced=True
    ... )
    >>> relevant
    [1, 3, 5]
    """
    relevant=np.array([])    #we define an empty array to be filled with the index of the relevant peaks
    extr_ind,maxind,minind=extr_finder(trace) #we extract the indices of the extremant
    
    if toll==0: #this is the only section needed
        minuse=np.asarray(minind,dtype=int)
        if extr_ind[0]==maxind[0]: #first is a max
            minuse=np.insert(minuse,0,0)
        if extr_ind[-1]==maxind[-1]: #last is a max
            minuse=np.insert(minuse,len(minuse),len(trace)-1)
        mindown=minuse[:-1]
        minup=minuse[1:]
        upcond=trace[maxind]-trace[minup]>delta
        downcond=trace[maxind]-trace[mindown]>delta
        centralcond=upcond*downcond
        relevant=maxind[centralcond]
    if toll>0:  #in this case we use this approach
        minuse=np.asarray(minind,dtype=int)
        if extr_ind[0]==maxind[0]: #first is a max
            minuse=np.insert(minuse,0,0)
        if extr_ind[-1]==maxind[-1]: #last is a max
            minuse=np.insert(minuse,len(minuse),len(trace)-1)
        mindown=minuse[:-1]
        minup=minuse[1:]
        upcond=trace[maxind]-trace[minup]>delta
        downcond=trace[maxind]-trace[mindown]>delta
        centralcond=upcond*downcond    #the central ones
        relevant=maxind[centralcond]
        for max in maxind[downcond]:  #we take only the the maxima respecting the down condition
            if max not in relevant: #if already taken we don't need to check this peak
                ind_in_maxind=np.nonzero(maxind==max)[0][0]  #index of max in maxind: since max is in maxind we don't need a robust code and this is faster
                ind_to_sum=np.arange(1,min(len(maxind),toll+1))  #we sum up to this: if we can go up to toll we go; otherwise we stop at the last maximum
                summed_indices=ind_to_sum+ind_in_maxind #the maxima we need to check
                mask=np.isin(maxind[summed_indices],maxind[upcond])  #we check whether those respects the up condition(already evaluated)
                if any(mask): #if we have at least one true
                    ind_of_first_true=np.argmax(mask)  #index of first True
                    ind_for_appending=ind_of_first_true+1 #if it's 0, then we have to append the one after max and so on
                    peaks_to_append=maxind[ind_in_maxind:ind_in_maxind+ind_for_appending+1]
                    relevant=np.concatenate((relevant,peaks_to_append))
    relevant=np.sort(relevant)   
    if return_extremant_indiced:
        return relevant,extr_ind,maxind,minind
    else:
        return relevant






#This funcion also identifies a boolean mask containing the relevant peaks point. Those are the points going from the minimu before to the one after a relevant peak.

#Auxiliar function for the main function

def add_section(start,stop,mask):
    for i in range(start,stop):
        if 0<i<len(mask)-1:
            mask[i]=True


def relevant_peaks_mask(trace,delta,toll=0,include_mins=True,return_mins=False):  
    """
    Identifies relevant peaks in a signal and builds a boolean mask
    highlighting the significant regions around those peaks.

    Parameters
    ----------
    trace : array_like
        One-dimensional signal to analyze.
    delta : float
        Minimum amplitude threshold to consider a peak as relevant
        (difference between local maximum and local minimum).
    toll : int, optional
        Maximum number of consecutive peaks to tolerate when they do not fully
        meet the threshold criterion. Default = 0.
    include_mins : bool, optional
        If True, include minima in the mask. Default = True.
    return_mins : bool, optional
        If True, include minima in the output (for optimization efficiency). Default = False.

    Returns
    -------
    relevant : list of int
        Indices of the relevant peaks detected in the signal.
    mask : ndarray of bool
        Boolean mask with the same length as `trace`, True over sections considered
        significant (around relevant peaks) and False elsewhere.

    Notes
    -----
    - The function uses `extr_finder` to obtain the local extrema of the signal.
    - Sections marked as True in the mask are obtained by expanding the region
    around the selected peaks:
    * Central expansion: between the previous and the next minimum.
    * Forward/backward expansion: as long as the amplitude between peaks exceeds `delta`.
    """
    if len(trace) < 3:   #In this case we prefer not to interrupt the program.
        return [], np.zeros_like(trace, dtype=bool)
    mask=np.zeros(len(trace),dtype=bool)  #we pre-allocate a all False vector
    relevant,extr_ind,_,minind=rel_peaks_finder(trace,delta,toll=toll,return_extremant_indiced=True)  #we find the relevant peaks
    relevant_set = set(relevant)   #faster for routine check
    #We use a cycle here because it's very hard to vectorialise this process without complicating excessively the code
    for i, h in enumerate(extr_ind):
        if h in relevant_set:   #we only work with the relevant peaks
            ind_h_in_rel=np.nonzero(relevant==h)[0][0] #index of h in relevant. since h is in relevant we don't need a robust code: this is faster
            #central expansion
            if i>0 and i<len(extr_ind)-1:  #case h is not the fist extrament or the last one: those case must be treated separatly
                startc=extr_ind[i-1]   #the minimum before
                stopc=extr_ind[i+1]    #the minimum after
            elif i==0:   #first extremant
                startc=int(0)    #we take trace[0] as minimum before
                stopc=extr_ind[i+1]
            else :    #last extrament
                startc=extr_ind[i-1]
                stopc=len(trace)-1   #we use trace[-1] as last minimum
            add_section(startc,stopc+1,mask)   #we add the sections

            #forward expansion
            j=i+2  #the maximum after h 
            if ind_h_in_rel+1<len(relevant)-1:    #if it's not the last relevant index
                stopfor=relevant[ind_h_in_rel+1]   #this says that we will stop if we get to the next relevant index
            elif i<len(extr_ind)-1:  #if it's not the last extremant but the last relevant
                stopfor=minind[-1]   #if it's the last relevant peak we will stop if we get to the last minimum 
            while j+1<len(extr_ind)-1 and  extr_ind[j]<stopfor:   #this checks that the cycling is possible (we have at least a maximumm afetr h) and that, if present, they resepct the condition above
                if trace[extr_ind[j]]-trace[extr_ind[j+1]]>delta:   #if the j th peak respects the forward condition (peak-right_min>delta)
                    add_section(extr_ind[j-1],extr_ind[j+1]+1,mask)  #we add the points to the relevant set
                    j+=2  #we check the following peak
                else:   #if the forward condition is not respected
                    break  #we stop
            #backward expansion
            j=i-2  #this is the maximum before h
            if ind_h_in_rel-1>=0:   #if it's not the first relevant peak
                stopback=relevant[ind_h_in_rel-1]  #we will stop there
            else:
                stopback=minind[0]   #we sopt at the first minimum
            while j>=1 and extr_ind[j]>stopback:    #if is at least 1 (so we can use j=0 if the last estremant is a minimum)
                if trace[extr_ind[j]]-trace[extr_ind[j-1]]>delta:  #if we have the back condition
                    add_section(extr_ind[j-1],extr_ind[j+1]+1,mask)  #we add the points
                    j-=2    #and check the minima before
                else:
                    break  #if it's not true we stop
    if not include_mins:
        #Old code:
        #mask[minind]=False   #The problem with this was that it is faster, but also includes minima we don't want 

        #New code: fixing for undesired minima and vectorialised: it's faster

        # I have to consider the minima, but I want the minima not to be on the rising or descending side of a great maximum
        #We start by searching for the minima indices in the extr_ind vectors
        ind_of_mins_in_extr_ind_raw=best_index_finder(extr_ind,*minind) #we must use best_index since it can deal with multi target problems
        ind_of_mins_in_extr_ind_center=np.copy(ind_of_mins_in_extr_ind_raw)

        #now to check this we must consider the max before and after a minimum, so if we start and stop with a minimum we must check them separatly
        if ind_of_mins_in_extr_ind_raw[0]==0: #if tra trace starts with a minimum
            back_cond_first=trace[0]-trace[extr_ind[0]]>delta
            for_con_first=trace[extr_ind[1]]-trace[extr_ind[0]]>delta
            ind_of_mins_in_extr_ind_center=ind_of_mins_in_extr_ind_raw[1:]   

        if ind_of_mins_in_extr_ind_raw[-1]==len(extr_ind)-1: #if ends end with a minimum
            for_cond_last=trace[-1]-trace[extr_ind[-1]]>delta
            back_cond_last=trace[extr_ind[-2]]-trace[extr_ind[-1]]>delta
            ind_of_mins_in_extr_ind_center=ind_of_mins_in_extr_ind_center[:-1]   

        #now the maximum before is the index-1

        ind_of_maxs_bef_in_extr_ind_center=ind_of_mins_in_extr_ind_center-1

        #the maximum afetr is the index+1
        ind_of_maxs_af_in_extr_ind_center=ind_of_mins_in_extr_ind_center+1

        #conditions for(wards) and back(wards)

        mask_in_ind_of_mins_back=trace[extr_ind[ind_of_maxs_bef_in_extr_ind_center]]-trace[extr_ind[ind_of_mins_in_extr_ind_center]]>delta  #the maximum before is higher then the minimum under exam with greater than a delta differnce
        mask_in_ind_of_mins_for=trace[extr_ind[ind_of_maxs_af_in_extr_ind_center]]-trace[extr_ind[ind_of_mins_in_extr_ind_center]]>delta    #the maximum after is higher then the minimum under exam with greater than a delta differnce
        if ind_of_mins_in_extr_ind_raw[0]==0: #if starts with a minimum
            mask_in_ind_of_mins_for=np.insert(mask_in_ind_of_mins_for,0,for_con_first)
            mask_in_ind_of_mins_back=np.insert(mask_in_ind_of_mins_back,0,back_cond_first)

        if ind_of_mins_in_extr_ind_raw[-1]==len(extr_ind)-1: #if ends end with a minimum
            mask_in_ind_of_mins_for=np.insert(mask_in_ind_of_mins_for,len(mask_in_ind_of_mins_for),for_cond_last)
            mask_in_ind_of_mins_back=np.insert(mask_in_ind_of_mins_back,len(mask_in_ind_of_mins_back),back_cond_last)


        #NOW we have to check because there may be some cases to keep a minimum. We built the negative mask
        #left checking: decsending part of a maximum
        #We have to check the last minimum separatly

        mask_in_ind_of_mins_back_shift=mask_in_ind_of_mins_back[1:]   #to go left we need the back cond
        if ind_of_mins_in_extr_ind_raw[-1]==len(extr_ind)-1: #if ends end with a minimum we can not say anithing so the condition is False
            mask_in_ind_of_mins_back_shift=np.insert(mask_in_ind_of_mins_back_shift,len(mask_in_ind_of_mins_back_shift),False)
        else:   #if it ends with a max
            back_cond_last_point=trace[extr_ind[-1]]-trace[-1]>delta   #we see if the last point respect the back condition.
            mask_in_ind_of_mins_back_shift=np.insert(mask_in_ind_of_mins_back_shift,len(mask_in_ind_of_mins_back_shift),back_cond_last_point)



        mask_in_ind_of_mins_left=mask_in_ind_of_mins_back*mask_in_ind_of_mins_back_shift*(~mask_in_ind_of_mins_for)  #if the min under analysis has the back, the min after has the back, and the minimum ander analysis hasn't the forwad: it's True

        #right checking: same but on the right; it's the rising part of a relevant peak
        mask_in_ind_of_mins_for_shift=mask_in_ind_of_mins_for[:-1]   #to go right we need the for cond
        if ind_of_mins_in_extr_ind_raw[0]==0: #if it starts with a minimum we can not say anithing so the condition is False
            mask_in_ind_of_mins_for_shift=np.insert(mask_in_ind_of_mins_for_shift,0,False)
        else:   #if it starts with a max
            for_cond_last_point=trace[extr_ind[0]]-trace[0]>delta   #we see if the first point respect the for condition.
            mask_in_ind_of_mins_for_shift=np.insert(mask_in_ind_of_mins_for_shift,0,for_cond_last_point)



        mask_in_ind_of_mins_right=mask_in_ind_of_mins_for*mask_in_ind_of_mins_for_shift*(~mask_in_ind_of_mins_back)   #if the min under analysis has the for, the min after has the for, and the minimum ander analysis hasn't the baxk: it's True

        mask_in_ind_of_mins_oscill=mask_in_ind_of_mins_right + mask_in_ind_of_mins_left  #acts like an or
        selected_mins=extr_ind[ind_of_mins_in_extr_ind_raw[~mask_in_ind_of_mins_oscill]]   #We need the all-min vector
        mask[selected_mins]=False

    if return_mins:
        return relevant,mask,minind
    else:
        return relevant,mask

#Function that builds the Interpolation grid

def Interp_grid(trace,Interpeak_mask,tvec,grid_spacing=5,correct_for_mins_duplication=False,minima_indices=None):   #questa funzione fa il suo dovere
    """
    Builds a regular time grid and, for each grid node, computes the average value
    of the signal in adjacent windows using only the points marked True by a mask
    (e.g., “inter-peak” portions).

    Parameters
    ----------
    trace : array_like, shape (N,)
        Uniformly sampled signal.
    Interpeak_mask : array_like of bool, shape (N,)
        Boolean mask (True = sample usable for interpolation). Must have the same
        length as `trace`.
    tvec : array_like, shape (N,)
        Monotonically increasing, uniformly spaced time vector.
    grid_spacing : float, optional
        Grid spacing in seconds. Grid nodes are placed at multiples of
        `grid_spacing` (excluding the very start) up to just before the end.
        Default is 5.
    correct_for_mins_duplication : bool, optional
        If True, enable correction for duplicated minima in the interpolation grid.
        Default is False.
    minima_index : array_like of int or None, optional
        Indices of minima to use for the duplication-correction logic. If None,
        they are computed internally (less efficient during optimization). Default is None.

    Returns
    -------
    tgrid : ndarray, shape (M,)
        Grid node times for which an average could be computed.
    points_to_interpolate : ndarray, shape (M,)
        Window-averaged signal values around each grid node, computed using only
        samples where `Interpeak_mask` is True.

    Notes
    -----
    - The window associated with node i is [grid[i-1], grid[i+1]]. At the edges,
    [tvec[0], grid[1]] or [grid[-2], tvec[-1]] is used.
    - If a window contains no True samples in the mask, that node is discarded
    (NaN is produced and removed before returning).
    - Uniform sampling is assumed: `np.diff(tvec)` must be constant.

    Examples
    --------
    >>> import numpy as np
    >>> t = np.linspace(0, 20, 201)
    >>> x = np.sin(t) + 0.1 * np.random.randn(t.size)
    >>> mask = x < 0.5   # e.g., keep only sub-threshold values
    >>> tg, yi = Interp_grid(x, mask, t, grid_spacing=2)
    >>> tg.shape == yi.shape
    True
    """





    dts = np.diff(tvec)
    if not np.allclose(dts, dts[0], rtol=1e-6, atol=1e-12):   #this is the usual sample uniformity control
        raise ValueError("tvec deve essere uniformemente campionato.")
    dt = float(dts[0])
    fs =1/ dt
    Iterpgrid=[i for i in range(int(grid_spacing*fs),len(tvec),int(grid_spacing*fs))]  #grid point mask
    if len(Iterpgrid)==0:
        raise ValueError('Interpolation grid is empty; check grid_spacing or Interpeak_mask')  #we check whther we can procede
    tgrid=tvec[Iterpgrid]  #we build the time grid
    point_to_inter=np.zeros(len(Iterpgrid))  #space preallocation

    for i in range(len(Iterpgrid)): #we have to build the grid y values
        if i==0:   #if it's the first point the area of summation starts from 0
            maskinter=range(0,Iterpgrid[i+1])
        elif i==len(Iterpgrid)-1:   #or ends with the last trace point if we area dealing with the last point 
            maskinter=range(Iterpgrid[i-1],len(trace))
        else:   
            maskinter=range(Iterpgrid[i-1],Iterpgrid[i+1])   #we mediate all the points in from the point before to the one after: that is the value of the y
        if len(trace[maskinter][Interpeak_mask[maskinter]])>0:   #if we have points to mediate
            point_to_inter[i]=np.mean(trace[maskinter][Interpeak_mask[maskinter]])  #we are taking the points that are inside the reagion for the i-th point and that are flagged by the interpreak mask 

        else:
            point_to_inter[i]=np.nan   #if we have no point: the value is nan
    
    mask=np.isnan(point_to_inter)   #and we procede eliminating the nan
    tgrid=tgrid[~mask]   #now we have the t values of the grid
    point_to_inter=point_to_inter[~mask]   # and the y's

    #When the minima have been included in the interpeak musk there is very common phenomena called 'minima duplication', occuring when a minimum is isolated and duplicated by the grid because two points of the grid have it in their respective window.
    # This part corrects the output to avoid such a duplication
    if correct_for_mins_duplication:   
        difftgrid=np.diff(tgrid)
        if minima_indices is None:              #ottimizzazione
            _,_,mins=extr_finder(trace)
        else: 
            mins=minima_indices
        minspos=tvec[mins]
        index_of_mins_in_tgrid=best_index_finder(tgrid,*minspos,mode='only close points',toll=1.5*grid_spacing,ignore_length_warning=True)
        detached_forw_ind=np.nonzero(difftgrid>1.5*grid_spacing)[0] #poits that have no immidiate grid point follower.
        detached_back_ind=np.nonzero(difftgrid>1.5*grid_spacing)[0]+1 #poits that have no immidiate grid point predecessor.
        det_for_use=detached_forw_ind[1:]  #we don't need the first forward and the last backward and will check them later
        det_back_use=detached_back_ind[:-1]  
        mask_in_det_interest=(det_for_use-det_back_use==1)*(point_to_inter[det_for_use]-point_to_inter[det_back_use]==0)   #close and equal: duplication of the same point 
        det_for_use_flag=det_for_use[mask_in_det_interest]   #we flag the forwards
        if len(detached_forw_ind)>0 and len(detached_back_ind)>0:


            if detached_forw_ind[0]==1 and point_to_inter[1]-point_to_inter[0]==0:  #==1 means it's the secondo point, so that there could be a duplicated min before it
                det_for_use_flag.insert(int(1),0)    #we flag the forwards
            
            if detached_back_ind[-1]<len(tgrid)-1: #it's not the last point: there could be a duplicated min after
                if point_to_inter[detached_back_ind[-1]+1]-point_to_inter[detached_back_ind[-1]]==0: #they are the same 
                    det_for_use_flag.append(detached_back_ind[-1]+1)   #and we flag the forward point
            
            if len(det_for_use_flag)>0:  #now we check wether there are poits to be popped out

                #Now we tile the index of the mins 2xlen(det_for_use_flag) and do the same we did in best index finder: we want to eliminate the furthest from the minimum 
                min_index_matrix=np.tile(index_of_mins_in_tgrid,(2*len(det_for_use_flag),1))  #the min index in tgrid is the best index to approximate the minimum in tgrid: the closest point of the duplication is the one with the same index in the grid
                tot_vec_flag=np.concatenate((det_for_use_flag-1,det_for_use_flag))   #back_flag-forw_flag; the back flag is just (for-flag-1)
                test_mat=min_index_matrix-np.reshape(tot_vec_flag,(len(tot_vec_flag),1)) 
                mask_mat=test_mat!=0  #true only where there is a non 0 element: evry 0 is a False
                non_zero_rows=mask_mat.all(axis=1)   #I take only the rows where there are no falses
                index_to_pop=tot_vec_flag[non_zero_rows]  
                tgrid=np.delete(tgrid,index_to_pop)   #we eliminate those from the grid
                point_to_inter=np.delete(point_to_inter,index_to_pop)
        
            
    return tgrid,point_to_inter


#This function returns the tonic_driver interpolation function


def Tonic_driver_extractor(trgid,point_to_inter):   
    """
    Creates an interpolating function (tonic driver) from discrete points.

    Parameters
    ----------
    tgrid : array_like, shape (N,)
        X-coordinates of known points (typically times on a regular grid).
    points_to_interpolate : array_like, shape (N,)
        Y-values at the known points (e.g., grid averages or driver values).

    Returns
    -------
    tonic_driver_f : callable
        A continuous interpolating function that, given an array of x-values,
        returns the interpolated outputs. Implemented with cubic interpolation
        (``kind='cubic'``) and extrapolates outside the range of `tgrid`.

    Notes
    -----
    - Typical implementation uses ``scipy.interpolate.interp1d`` with
    ``kind='cubic'`` and ``fill_value='extrapolate'``.
    - `tgrid` must be strictly increasing and of the same length as
    `points_to_interpolate`.

    Examples
    --------
    >>> import numpy as np
    >>> tgrid = np.array([0.0, 5.0, 10.0])
    >>> y = np.array([1.0, 2.5, 2.0])
    >>> f = Tonic_driver_extractor(tgrid, y)
    >>> f([2.5, 7.5])
    array([1.5..., 2.3...])  # interpolated values
    """
   #This is written so that the user is not required to know how to use interpolate.interp1d from scipy
    if len(point_to_inter)<4:  #we need at least 4 points to interpolate a sp cubic line
        raise ValueError('not enough poits to interplate a cubic sp line')
    Tonic_driver_f=sp.interpolate.interp1d(trgid,point_to_inter,kind='cubic',fill_value='extrapolate')
    return Tonic_driver_f



#-----------------------------------------------------------------------------------------------------------------------------------------------
##Sezione di ottimizzazione dei parametri tau1 e tau2 


#indistinctness


def indistinctness(tvec,phasic_driver,trash_hold=5/100):

    """
    Somma dei quadrati delle durate dei tratti sopra soglia, normalizzata
    per la durata totale.

    - Soglia: max(phasic_driver) * trash_hold ==> È il percentuale
    - Durata segmento: definita con indici [start, end]
    """
    totdur = float(tvec[-1] - tvec[0])
    if totdur <= 0:
        return 0.0

    dts = np.diff(tvec)
    if not np.allclose(dts, dts[0], rtol=1e-6, atol=1e-12):
        raise ValueError("tvec deve essere uniformemente campionato.")
    dt = float(dts[0])
    fs =1/ dt
    upper_mask=np.array(phasic_driver>np.max(phasic_driver)*trash_hold,dtype=float)
    #ora per ricreare loro funzione, bisogna separare le sezioni continue
    startpoints=np.where(np.diff(upper_mask)>0)[0]+1 #perchè il diff li mette in dietro di 1
    endpoints=np.where(np.diff(upper_mask)<0)[0]  
    if (startpoints[0]>endpoints[0] and startpoints[-1]<endpoints[-1]):   #ovvero si parte già sopra la soglia, ma si finisce normale
        startpoints = np.insert(startpoints, 0, 0)  #metto come primo start point proprio 0
    elif (startpoints[0]<endpoints[0] and startpoints[-1]>endpoints[-1]): #qui finisco con uno start point: l'end è dopo la fine della finistra
        endpoints = np.append(endpoints, len(upper_mask)-1)  #metto come primo start point proprio l'ultimo punto
    elif (startpoints[0]>endpoints[0] and startpoints[-1]>endpoints[-1]): #si parte e si finisce sopra soglia
         startpoints = np.insert(startpoints, 0, 0) 
         endpoints = np.append(endpoints, len(upper_mask)-1)   #aggiungo entrambi

    indist=np.sum(np.square((np.array(endpoints)-np.array(startpoints))/fs))/totdur
    return indist

#totale: indist+alpha*negativity


def error_extimator(tvec,phasic_driver,trash_hold=5/100,alpha=6):
    """
    Calcola un indice di errore combinando due contributi:
    (1) l'indistinctness del segnale fasiсo e 
    (2) la penalità dovuta a valori negativi del segnale.

    Parameters
    ----------
    tvec : array_like
        Vettore dei tempi, deve essere 1D e uniformemente campionato.
    phasic_driver : array_like
        Segnale fasico da analizzare, di uguale lunghezza a `tvec`.
    trash_hold : float, optional
        Soglia relativa (rispetto al massimo del segnale) per il calcolo 
        dell'indistinctness. Default = 0.05 (5%).
    alpha : float, optional
        Peso moltiplicativo per il contributo RMS dei valori negativi.
        Default = 6.

    Returns
    -------
    error : float
        Indice di errore combinato, dato da:

        error = indistinctness(tvec, phasic_driver, trash_hold) 
                + alpha * RMS(negativi)

        dove RMS(negativi) è la radice della media dei quadrati dei valori
        negativi di `phasic_driver`.

    Notes
    -----
    - L'indistinctness misura la frammentazione/indistinguibilità dei picchi
      sopra soglia nel segnale fasico.
    - La penalità RMS sui valori negativi serve a scoraggiare risultati
      non fisiologici (valori sotto zero).
    """

    neg_vals = phasic_driver[phasic_driver < 0]
    if neg_vals.size > 0:
        neg = np.sqrt(np.mean(neg_vals**2))
    else:
        neg = 0.0
    return indistinctness(tvec,phasic_driver,trash_hold=trash_hold)+alpha*neg







#Qui una funzione per ottimizzare


def cost_function_builder(patched_trace,patched_tvec,t0,tf,grid_info=None,guard=0,epsilon=None,relevant_threshold=0.2,toll=0,
                          include_mins='auto',grid_spacing=5,filter_driver=True,Green=None,correct_for_mins_duplication=True):
    """
    Crea una cost-function per ottimizzare (tau_l, tau_v).

    Parametri
    ---------
    patched_trace : (N,) array
        Segnale patchato.
    patched_tvec : (N,) array
        Vettore tempi (campionamento uniforme) del segnale patchato.
    t0, tf : float
        Estremi della finestra utile (secondi). Si usa [t0+guard, tf-guard].
    grid_info : ndarray; default=None
        Dizionario prodotto da `filter_grid`. Non necessario nel caso non si dovesse filtrare il driver
    guard : float, default 0.0
        Margine escluso ai bordi della finestra.
    epsilon: float, default=None
        Variabile di robustezza di regdriver
    include_mins: boolean or 'auto, default='auto'
        Indica a relevant_peaks_mask se considerare o no i minimi nella masxhera dei picchi rilevanti. Se in modalità 'auto' 
        parte da True e controlla se esiste un buco nella griglia maggiore di 1/3 della launghezza totale del segnale. Se ciò si verifica 
        passa in modalità False e dimezza la spaziatura della griglia di interpolazione
    relevant_threshold : float, default 0.2
        Soglia per i picchi rilevanti.
    toll : int, default 0
        Tolleranza per accorpare picchi vicini.
    grid_spacing : float, default 5.0
        Spaziatura (s) per `Interp_grid`.
    filter_driver: Boolean; default=True
        Se True il Driver viene filtrato prima di essere trattato
    Green: funzione IRF; default=None
        Se filterdriver=False qui si può inserire che funzione di green si intende usare per estrarre i driver

    Ritorna
    -------
    cost : callable
        Funzione `cost(x)` con `x=(tau_l, tau_v)` che restituisce lo scalare da minimizzare.
        Note
    ----
    La pipeline interna è:
      1) deconvoluzione regolarizzata su tutto il segnale patchato
      2) crop su [t0+guard, tf-guard]
      3) filtro Bessel con cutoff letto da `gridval` (via `grid_based_filter`)
      4) rilevazione picchi rilevanti -> regioni inter-picco
      5) interpolazione tonic (cubic) sulle regioni inter-picco
      6) separazione Phasic = driver_filtrato - tonic
      7) errore = error_extimator(t, Phasic)
    """
     #controlli base
    if not filter_driver and Green==None:
        raise ValueError('Green function needed if filter_driver=False')
    if filter_driver and grid_info==None:
        raise ValueError('Grid info needed if filter_driver=True')
    if patched_trace.ndim != 1 or patched_tvec.ndim != 1 or patched_trace.size != patched_tvec.size:
        raise ValueError("`patched_trace` e `patched_tvec` devono essere 1D e della stessa lunghezza.")
    dts = np.diff(patched_tvec)
    if not np.allclose(dts, dts[0], rtol=1e-6, atol=1e-12):
        raise ValueError("`patched_tvec` deve essere uniformemente campionato.")
    if not np.isfinite([t0, tf]).all():
        raise ValueError("t0 e tf devono essere finiti.")
    if t0 >= tf:
        raise ValueError("Richiesto t0 < tf.")
    if guard < 0:
        raise ValueError("`guard` deve essere >= 0.")

    start,stop = best_index_finder(patched_tvec,t0+guard,tf-guard)
    if start == stop:
        raise ValueError("Finestra vuota: aumenta (tf - t0) o riduci `guard`.")
    if start > stop:
        start, stop = stop, start
    def cost(x):
            # 1) deconvoluzione sull'INTERO segnale PATCHATO
            if filter_driver:
                Green=grid_info['Green']
            regdriver_patch=reg_deconvolution(patched_trace,Green,patched_tvec,*x,mode='continuous',epsilon=epsilon)
            #2) cropping dei vettori t e driver alla finestra originale
            tvec=patched_tvec[start:stop+1]-patched_tvec[start]
            regdriver=regdriver_patch[start:stop+1]
            # 4) filtro "grid-based"
            if filter_driver:
                BesselFiltr_driver=grid_based_filter(regdriver,tvec,grid_info,*x)
            else: 
                BesselFiltr_driver= regdriver  #non filtro
            #5) Peak finder
            if isinstance(include_mins,str) and include_mins=='auto':
                _,mask=relevant_peaks_mask(BesselFiltr_driver,relevant_threshold,toll=toll,include_mins=True)   
                interpack=~mask
                tgrid,point_to_inter=Interp_grid(BesselFiltr_driver,interpack,tvec,grid_spacing=grid_spacing,correct_for_mins_duplication=correct_for_mins_duplication)
                if any(np.diff(tgrid)>(tf-t0)/3):  #se c'è un salto maggiore di un terzo della traccia escludo i minimi e dimezzo il grid_spacing per precisione. Potrebbe fare danni
                    _,mask,mins=relevant_peaks_mask(BesselFiltr_driver,relevant_threshold,toll=toll,include_mins=False,return_mins=True)   
                    interpack=~mask
                    tgrid,point_to_inter=Interp_grid(BesselFiltr_driver,interpack,tvec,grid_spacing=grid_spacing/2,correct_for_mins_duplication=correct_for_mins_duplication,minima_indices=mins)
            else:
                if not include_mins:  #if mins are included in the interpeak mask
                    _,mask,mins=relevant_peaks_mask(BesselFiltr_driver,relevant_threshold,toll=toll,include_mins=include_mins,return_mins=True)   
                    interpack=~mask
                    tgrid,point_to_inter=Interp_grid(BesselFiltr_driver,interpack,tvec,grid_spacing=grid_spacing,correct_for_mins_duplication=correct_for_mins_duplication,minima_indices=mins)
                else:
                 _,mask=relevant_peaks_mask(BesselFiltr_driver,relevant_threshold,toll=toll,include_mins=include_mins)   
                interpack=~mask
                tgrid,point_to_inter=Interp_grid(BesselFiltr_driver,interpack,tvec,grid_spacing=grid_spacing)

             #6)tonic and phasic driver extractor
            tornic_driverf=Tonic_driver_extractor(tgrid,point_to_inter)
            Phasic_driver=BesselFiltr_driver-tornic_driverf(tvec)   
            err=error_extimator(tvec,Phasic_driver)
            return err
    return cost


def optimization_routine(cost_function,bounds,N_points=10,return_minmatrix=False,progress_report=True):
    """
    Multi-start bound-constrained minimization.

    Avvia N_points ottimizzazioni locali di `cost_function(x)` da punti iniziali
    random uniformi dentro `bounds` e restituisce il migliore.

    Parameters
    ----------
    cost_function : callable
        Funzione da minimizzare. Deve accettare un vettore 1D `x` e restituire
        uno scalare (float).
    bounds : sequence of (low, high)
        Limiti (inclusivi) per ciascun parametro, es. [(0,1), (0,1)].
    N_points : int, default 10
        Numero di partenze casuali (multi-start).
    return_minmatrix : bool, default False
        Se True, restituisce anche tutti gli ottimi locali trovati e i relativi
        valori di costo.
    progress_report: bool, default=True
    Returns
    -------
    optres: Dict contenente:
     'otpimal param': coppia ottimale di parametri (tau_l,tau_v) in questo ordine
     'oprimal error': errore della coppia ottimale
     se return_minmat=Trure: 'minima matrix': matrice dei minimi locali trovati ad ogni ciclo
    """
    startpointl=np.random.uniform(bounds[0][0],bounds[0][1],N_points)
    startpointv=np.random.uniform(bounds[1][0],bounds[1][1],N_points)
    startpoints=np.stack((startpointl,startpointv),axis=1)
    optvec=np.zeros(shape=startpoints.shape)
    funcval=np.zeros(N_points)
    for i in range(len(startpoints)):
        point=startpoints[i,:]
        optimal=sp.optimize.minimize(cost_function,point,bounds=bounds)
        optvec[i,:]=optimal.x
        funcval[i]=cost_function(optimal.x)  #faccio così perchè optimal.fun a volte sbaglia: non saprei dire perchè ma l'ho notato
        if progress_report:
            print(f'Computed {i+1} iteration of {N_points}.\nStarting point={point}, minimum found is {optimal.x} with a cost of {funcval[i]}')
    indoptimal=np.argmin(funcval)
    optimalparam=optvec[indoptimal,:]
    if return_minmatrix:
        minmat=np.zeros(shape=(len(optvec),3))
        minmat[:,:2]=optvec
        minmat[:,2]=funcval
        optres={'optimal param':np.sort(optimalparam)[::-1],'optimal error':funcval[indoptimal],'minima matrix':minmat}
        return optres
    else:
        optres={'optimal param':np.sort(optimalparam)[::-1],'optimal error':funcval[indoptimal]}
    return optres

    



#Qui invece un metodo analogo, ma definito a partire da una classe: Vecchia e da evitare


class GreenOptimizer:
    def __init__(self,trace,tvec,Green,**Kwargs):
        self.trace=trace
        self.tvec=tvec
        self.Green=Green
        self.user_selections=Kwargs

    def cost_function(self,param):
        order_driver = self.user_selections.get('order_driver', 8)
        cutoff_freq_driver = self.user_selections.get('driver_filter_cutoff', 5)
        delta = self.user_selections.get('delta__rpr', 0.2)
        toll_rel_peacks = self.user_selections.get('toll_rel_peacks', 0)
        trash_hold_c = self.user_selections.get('trash_hold_optimization', 5/100)
        alpha_c = self.user_selections.get('alpha_optimization', 6)
        oscillation_costant=self.user_selections.get('oscillation_costant',10)
        trash_hold_ROI=self.user_selections.get(' trash_hold_ROI',0.005)
        dur_min=self.user_selections.get('dur_min',15)
        if 'tintr' in self.user_selections and 'regdriverintr' in self.user_selections:   #consigliato per velocità
            regdriverintr=self.user_selections.get('regdriverintr')
            tintr=self.user_selections.get('tintr')
        else:
            tintr,regdriverintr,meanerr=Roi_finder(self.trace,self.tvec,self.Green,*param,oscillation_costant=oscillation_costant,trash_hold_ROI=trash_hold_ROI,dur_min=dur_min)

       

        fs = int(1 / np.diff(self.tvec)[0])
        Wn_driver = 2 * cutoff_freq_driver / fs

        sos = sp.signal.bessel(N=order_driver, Wn=Wn_driver, btype='low', analog=False, output='sos')
        BesselFiltr_driverintr = sp.signal.sosfiltfilt(sos, regdriverintr)

        rel, mask = relevant_peaks_mask(BesselFiltr_driverintr, delta, toll=toll_rel_peacks)

        interpack = ~mask
        tgrid, point_to_inter = Interp_grid(BesselFiltr_driverintr, interpack, tintr)
        tonic_driver = Tonic_driver_extractor(tgrid, point_to_inter)
        Phasic_driver = BesselFiltr_driverintr - tonic_driver(tintr)

        cost = error_extimator(tintr, Phasic_driver, trash_hold=trash_hold_c, alpha=alpha_c)
        return cost
        


    def optimize(self,initial_guess=(2,4),bounds=((0,10),(0,10))):
        res=sp.optimize.minimize(self.cost_function, initial_guess,bounds=bounds)
        return res





# Varie funzioni ausiliarie

def couple_sorting(x, y, descending=False):
    """
    Sort two arrays (x, y) in parallel according to the order of x.

    Parameters
    ----------
    x : array-like
        Reference array used to determine sorting order.
    y : array-like
        Array whose elements are reordered following x.
    descending : bool, optional
        If True (default), sorts in ascending order; otherwise descending.

    Returns
    -------
    x_sorted : ndarray
        Sorted version of x.
    y_sorted : list or ndarray
        Reordered version of y, matching the order of x.

    Examples
    --------
    >>> x = [5, 2, 9]
    >>> y = ['a', 'b', 'c']
    >>> couple_sorting(x, y)
    (array([9, 5, 2]), ['c', 'a', 'b'])
    """
    x = np.asarray(x)
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")

    # get sorting indices
    indices = np.argsort(x)
    if descending:
        indices = indices[::-1]  #all of the indices, but step is -1

    # reorder x
    x_sorted = x[indices]
    try:    #if y is a numeric vector
        y_sorted = np.asarray(y)[indices]
    except Exception:    #in case it's not a numeric array
        y_sorted = [y[i] for i in indices]

    return x_sorted, y_sorted

def best_index_finder(vec,*args,toll='auto',return_vec='best',mode='strict',ignore_length_warning=False):
    """
    Find indices in a 1D pool vector corresponding to one or more target values.

    For each target value, the function searches for the closest element
    in `vec` or, alternatively, for all elements within a given tolerance.

    Parameters
    ----------
    vec : array_like
        One-dimensional array representing the pool of available values.
    *args : float
        One or more target values to be matched against `vec`.
    toll : float or {'auto'}, optional
        Tolerance for matching.
        If 'auto', the tolerance is set to the mean absolute difference
        between consecutive elements of `vec`.
    return_vec : {'best', 'all'}, optional
        Controls the type of output:
        - 'best' (default): return the index of the closest value in `vec`
          for each target.
        - 'all': return all indices in `vec` whose values are within the
          specified tolerance from each target.
    mode : {'strict', 'only close points', 'loose'}, optional
        Matching policy when `return_vec='best'`:
        - 'strict': raise a ValueError if the closest point is farther than
          `toll` from any target.
        - 'only close points': discard targets whose closest point is
          farther than `toll`.
        - 'loose': always return the closest point, regardless of distance.

    Returns
    -------
    int or ndarray or dict
        If `return_vec='best'`:
        - a single integer index if one target is provided,
        - a NumPy array of indices if multiple targets are provided.

        If `return_vec='all'`:
        - for a single target, a NumPy array of all matching indices,
        - for multiple targets, a dictionary mapping each target index
          (``target:i``) to a NumPy array of matching indices in `vec`.

    Raises
    ------
    ValueError
        If input dimensions are invalid, an unknown mode is specified,
        or if `mode='strict'` and at least one target has no match within
        the specified tolerance.

    Notes
    -----
    - The function operates only on one-dimensional arrays.
    - Broadcasting is used internally to efficiently compute distances
      between pool values and multiple targets.
    - When `mode='only close points'`, the correspondence between input
      targets and returned indices may be reduced, as non-matching targets
      are omitted.
    - No sorting of `vec` is performed; tolerance estimation with
      ``toll='auto'`` assumes approximately uniform spacing.

    Examples
    --------
    >>> vec = np.array([0.0, 0.1, 0.2, 0.3])
    >>> best_index_finder(vec, 0.12)
    1

    >>> best_index_finder(vec, 0.12, 0.28)
    array([1, 3])

    >>> best_index_finder(vec, 0.12, return_vec='all', toll=0.05)
    array([1])

    >>> best_index_finder(vec, 0.12, 0.28, return_vec='all', toll=0.05)
    {'target:0': array([1]), 'target:1': array([3])}
    """
    args=np.asarray(args)
    if isinstance(vec,(list,tuple)):    #we need to operate with arrays
        vec=np.asarray(vec)
    if mode not in ['loose','strict','only close points']:
        raise ValueError('undefined tollerance mode selected; check for a typo')
    if vec.ndim != 1:
        raise ValueError("the pool vector and the targets array must be one-dimensional.")
    if isinstance(toll,str) and toll=='auto':
        toll=np.mean(np.abs(np.diff(vec)))
    if len(vec)<len(args) and ignore_length_warning:
        print('Warning best_index_finder: len(target vector)>len(pool vector)')
    if len(args)==0 or len(vec)==0:
        raise ValueError('pool vector and targets array must have at least one element')
    if isinstance(return_vec,str) and return_vec=='best':
        if len(args)>1:
            indvec=np.zeros(len(args),dtype=int)
            diffmat=np.abs(vec[None, :] - args[:, None])
            indvec=np.argmin(diffmat,axis=1)
            if isinstance(mode,str) and mode=='only close points':
                indvec=np.delete(indvec,np.nonzero(np.abs(vec[indvec]-args)>toll)[0])
            if isinstance(mode,str) and mode=='strict':
                if len(np.nonzero(np.abs(vec[indvec]-args)>toll)[0])>0:
                    raise ValueError(f'target poits {np.nonzero(np.abs(vec[indvec]-args)>toll)[0]} not close enough to any point in the pool vector')
            return indvec

        else:
            try: 
                return np.nonzero(vec==args[0])[0][0]
            except:
                if args[0]>np.max(vec)+toll or args[0]<np.min(vec)-toll:
                        raise ValueError(f'target point {args[0]} is not present in the pool vector')
                elif (isinstance(mode,str) and mode=='strict'):
                        if np.min(np.abs(vec-args[0]))>toll:
                            raise ValueError(f'target point {args[0]} is not close enough to any point in the pool vector')
                        else:
                            return np.argmin(np.abs(vec-args[0]))
                elif isinstance(mode,str) and mode=='loose':
                    return np.argmin(np.abs(vec-args[0]))
    elif isinstance(return_vec,str) and return_vec=='all':
        if len(args)>1:
            diffmat=np.abs(vec[None, :] - args[:, None])
            indvec=np.nonzero(diffmat<=toll)
            res={}
            for i in range(len(args)):
                key=f'target:{i}'
                index=np.nonzero(indvec[0]==i)[0]
                res.update({key:indvec[1][index]})
            return res

        else:
            return np.nonzero(np.abs(vec-args[0])<=toll)[0]


#Costruzioni di tracce esempio

def Gauss(x,mu,sigma):                                      
    expon=-(x-mu)**2/(2*sigma**2)
    return 1/np.sqrt(2*np.pi*sigma**2)*np.exp(expon)



def test_simulator(tmin,tmax,fs,Ngauss=None,signal_type='EDA trace',Green_parameters=None,mode='random',sigma_lims=None,sizes_lims=None,custom_centers=None,custom_sigmas=None,custom_sizes=None,Green=Green_EDA,return_driver=False):
    """
    Generate synthetic test signals for EDA analysis: EDA trace, driver,
    or idealized phasic driver.

    Parameters
    ----------
    tmin : float
        Start time of the simulation (seconds).
    tmax : float
        End time of the simulation (seconds).
    fs : float
        Sampling frequency (Hz).
    Ngauss : int
        Number of Gaussian pulses to simulate (driver events). Required if mode='random' and defaul=None
    signal_type : {'EDA trace', 'driver', 'phasic driver'}, optional
        Type of signal to generate:
        - 'EDA trace' : full skin conductance trace (driver convolved with Green's function).
        - 'driver' : synthetic driver signal (sum of Gaussian impulses).
        - 'phasic driver' : phasic component of the driver obtained by subtracting
          an interpolated tonic baseline.
        Default is 'EDA trace'.
    Green_parameters : tuple(float, float), optional
        Parameters (tau_l, tau_v) of the EDA Green’s function. Required if
        `signal_type='EDA trace'`.
    mode : {'random', 'custom'}, optional
        How Gaussian parameters are generated:
        - 'random' : centers, widths (sigmas), and amplitudes (sizes) are drawn
          uniformly within the specified bounds.
        - 'custom' : values are taken from `custom_centers`, `custom_sigmas`,
          `custom_sizes`.
        Default is 'random'.
    sigma_lims : tuple(float, float), optional
        Lower and upper bounds for Gaussian widths (sigmas). Required if `mode='random'`.
    sizes_lims : tuple(float, float), optional
        Lower and upper bounds for Gaussian amplitudes. Required if `mode='random'`.
    custom_centers : array-like of float, optional
        Centers of Gaussians (time values). Required if `mode='custom'`.
    custom_sigmas : array-like of float, optional
        Gaussian widths. Required if `mode='custom'`.
    custom_sizes : array-like of float, optional
        Gaussian amplitudes. Required if `mode='custom'`.
    Green : callable, optional
        Green’s function generator for the EDA model, e.g. `Green_EDA`.
    return_driver : bool, optional
        If True and `signal_type='EDA trace'`, also return the underlying driver
        signal in addition to the convolved trace.

    Returns
    -------
    res : dict
        Dictionary containing the generated signals and corresponding time vectors.
        Keys depend on `signal_type`:
        - If 'driver' :
          {'driver': ndarray, 'driver time': ndarray}
        - If 'phasic driver' :
          {'phasic driver': ndarray, 'driver time': ndarray}
        - If 'EDA trace' and return_driver=False :
          {'EDA trace': ndarray, 'trace time': ndarray}
        - If 'EDA trace' and return_driver=True :
          {'EDA trace': ndarray, 'driver': ndarray,
           'trace time': ndarray, 'driver time': ndarray}
        - If 'mode'=random : 
          {'centers':centers,'sigmas':sigmas,'sizes':sizes} is also included in the simulation result

    Raises
    ------
    ValueError
        - If `signal_type` is not recognized.
        - If `mode` is not recognized.
        - If required bounds (`sigma_lims`, `sizes_lims`) are missing for `mode='random'`.
        - If required custom arrays are missing for `mode='custom'`.
        - If `Green_parameters` is missing when `signal_type='EDA trace'`.
        - If `Ngauss=None` and `mode='random'`

    Notes
    -----
    - Driver is simulated as a sum of Gaussian pulses.
    - For 'EDA trace', the driver is convolved with Green’s function to produce
      a realistic SC signal.
    - For 'phasic driver', a tonic baseline is interpolated between non-peak
      segments and subtracted from the driver.
    - The function extends the simulation window backwards (by ~5*tau_l)
      when generating 'EDA trace' to avoid artificial zero onset.

    Examples
    --------
    >>> # Generate a synthetic EDA trace
    >>> res = test_simulator(0, 60, fs=10, Ngauss=5,
    ...                      signal_type='EDA trace',
    ...                      Green_parameters=(1.5, 3.0))
    >>> res.keys()
    dict_keys(['EDA trace', 'trace time'])

    >>> # Generate only the driver
    >>> res = test_simulator(0, 30, fs=10, Ngauss=5,
    ...                      signal_type='driver',
    ...                      sigma_lims=(0.5, 1.0),
    ...                      sizes_lims=(0.1, 0.5))

    >>> # Generate an EDA trace but also return its driver
    >>> res = test_simulator(0, 30, fs=10, Ngauss=5,
    ...                      signal_type='EDA trace',
    ...                      Green_parameters=(1.5, 3.0),
    ...                      sigma_lims=(0.5, 1.0),
    ...                      sizes_lims=(0.1, 0.5),
    ...                      return_driver=True)
    """
   
   
    
    if signal_type not in ['EDA trace','driver','phasic driver']:
        raise ValueError('undefined signal_type selected')   
    if Green_parameters==None and  signal_type=='EDA trace':
        raise ValueError('Green parameters required for signal_type==EDA trace')
    if isinstance(signal_type,str) and signal_type=='EDA trace':
        t0=tmin-5*Green_parameters[0]    #lo allungo alla fine così da non avere sembre 0 all'inizio (esiste una traccia prima come nella realtà)
    else:
        t0=tmin
    tvec=np.arange(t0,tmax+1/fs,1/fs)
    if mode not in ['random','custom']:
        raise ValueError('unrecognised mode selected')
    if isinstance(mode,str) and mode=='random':
        if Ngauss==None:
            raise ValueError('Numer og Gaussian to sum required for random generation mode')
        if sigma_lims==None or sizes_lims==None:
           raise ValueError('bounds required for random mode')
        centers=np.random.uniform(tvec[0],tvec[-1],Ngauss)
        sigmas=np.random.uniform(sigma_lims[0],sigma_lims[1],Ngauss)
        sizes=np.random.uniform(sizes_lims[0],sizes_lims[1],Ngauss)
    elif isinstance(mode,str) and mode=='custom':
        if (custom_centers is None or custom_sigmas is None) or custom_sizes is None:  #is is better then == because, in case of arrays, array==None is bolean array, whereas array is None is false if Array is not None
            raise ValueError('custom parameters needed for custom mode')
        centers=custom_centers
        sigmas=custom_sigmas
        sizes=custom_sizes

    trace=np.zeros(len(tvec))
    for param in zip(centers,sigmas,sizes):
        trace=trace+param[2]*Gauss(tvec,param[0],param[1])  
    
    if isinstance(signal_type,str) and signal_type=='driver':
        res={'driver':trace,'driver time':tvec}
    
    #come driver va già bene. se invece lo volessi far diventare un fasico (ideale) allora:
    if isinstance(signal_type,str) and signal_type=='phasic driver':
        _,mask=relevant_peaks_mask(trace,np.max(sizes)/5,include_mins=False)
        interpeaks=~mask
        tgrid,ptoin=Interp_grid(trace,interpeaks,tvec,0.5)
        baseline=Tonic_driver_extractor(tgrid,ptoin)
        trace=np.abs(trace-baseline(tvec))
        res={'phasic driver':trace,'driver time':tvec}
    
    if isinstance(signal_type,str) and signal_type=='EDA trace':      #faccio la convoluzione di quello completo: ora è una traccia
        if Green_parameters==None:
            raise ValueError('parameters (taul,tauv) needed to produce an EDA trace signal type')
        trace_conv=convolution(trace,Green(tvec,*Green_parameters),mode='scaled',veca=tvec)
        indtimin=best_index_finder(tvec,tmin)
        trace_conv=trace_conv[indtimin:]
        if return_driver:
            tvec_trace=tvec[indtimin:]
            res={'EDA trace': trace_conv, 'driver':trace,'trace time':tvec_trace,'driver time':tvec}
        else: 
            tvec=tvec[indtimin:]
            res={'EDA trace':trace_conv, 'trace time':tvec}
    
    if isinstance(mode,str) and mode=='random':
        res.update({'centers':centers,'sigmas':sigmas,'sizes':sizes})   #aggiungo al dizionario
    
    return res


def txt_file_writer(filename,names_of_arrays,*arrays,digit_of_precision='all',mode='f',date=True,log_file=None,delimiter='\t',auto_ordering=True):
    """
    Write multiple arrays as aligned columns into a text file, with optional 
    padding, precision control, and metadata.

    This function takes a set of arrays (possibly with different lengths), 
    pads them with NaNs up to the maximum length, and writes them as 
    tabular columns into a text file. NaN values are written as empty cells 
    to keep columns aligned. A header row with column names is included, 
    and optional metadata (date/time and description) can be written.

    Parameters
    ----------
    filename : str
        Path to the output text file.
    names_of_arrays : sequence of str
        List of column names (one name per array).
    *arrays : array-like
        Arrays to be written as columns. Arrays may have different lengths; 
        shorter arrays will be padded with NaN (rendered as empty cells).
    digit_of_precision : int or 'all', optional
        Number of digits for numeric formatting. If 'all' (default), 
        17 significant digits are written (full float64 precision).
    mode : {'f', 'g', 'e'}, optional
        Format mode for numeric output:
        - 'f': fixed-point notation (default)
        - 'g': significant digits
        - 'e': scientific notation
        If `digit_of_precision='all'`, 'g' is enforced.
    date : bool, optional
        If True (default), write current date and time at the beginning of the file.
    log_file : str or None, optional
        Optional descriptive text to include in the file header. Default is None.
    delimiter : str, optional
        Column separator string. Default is a tab ('\\t').
    auto_ordering: bool {True}
        if set on 'True' it will write the arrays in decrasing order in length; if set on 'False' it will respect the names_of_arrays oder
    Returns
    -------
    bool
        True if writing was successful.

    Notes
    -----
    - All arrays are cast to float before writing, to support NaN padding.
    - NaN values are rendered as empty cells, preserving table alignment.
    - Useful for exporting data tables with columns of unequal length.
    - Couple sorting function needed in the same module

    Examples
    --------
    >>> import numpy as np
    >>> a = np.array([1.2345, 2.3456, 3.4567])
    >>> b = np.array([10, 20])
    >>> txt_file_writer("output.txt", ["col1", "col2"], a, b,
    ...                 digit_of_precision=4, mode='f')
    # Produces a file:
    # date and hour: 2025-10-04 10:00:00.123456
    #
    # col1    col2
    #
    # 1.2345  10.0000
    # 2.3456  20.0000
    # 3.4567
    """
    if len(names_of_arrays) != len(arrays):
        raise ValueError("names_of_arrays must cover all of the arrays")
    if isinstance(digit_of_precision,str) and  digit_of_precision== 'all':
        digit_of_precision = 17
        mode = 'g'
    
    if mode not in ('f', 'g', 'e'):
        raise ValueError("mode must be one of those options {'f','g','e'}.")
    fmt = f"{digit_of_precision}{mode}"
    len_of_input=np.array([len(x) for x in arrays])
    if auto_ordering:
        _,arrays=couple_sorting(len_of_input,arrays,descending=True)
        _,names_of_arrays=couple_sorting(len_of_input,names_of_arrays,descending=True)



    with open(filename,'w',encoding='utf-8') as file:
        if date:
            file.write(f'date and hour: {datetime.now()}\n')
        if isinstance(log_file,str):
            file.write('\nData description: '+log_file+'\n')
        if date or log_file:
                file.write('\n')
        for i,x in enumerate(names_of_arrays):
            if i==0:
                file.write(x)
            else:
                file.write(delimiter+x)
        file.write('\n\n')
        newarrays=[]
        for arr in arrays:
            len_pad=np.max(len_of_input)-len(arr)
            arr=np.asarray(arr,dtype=float)
            arr=np.pad(arr,(0,len_pad),mode='constant',constant_values=np.nan)
            newarrays.append(arr)
        

        for arrvec in zip(*newarrays):
            for i,y in enumerate(arrvec):
                if not np.isnan(y):
                    if i==0:
                        file.write(f'{y:.{fmt}}')
                    else:
                        file.write(f'{delimiter}{y:.{fmt}}')
                else:
                        file.write(delimiter+'\n',)
            file.write('\n')


    return True




#This function realize the plots asked by the user


def visualizer(trace,tvec,visualisation_choice,param=None,show_plot=True,Green=Green_EDA,epsilon=None,d='auto',atol_patcher=1e-10,trace_filter_order=None,
               driver_filter_order=None,trace_cutoff_frequency=None,driver_cutoff_frequency=None,delta=None,toll=0,include_mins=True,
               Interpolation_grid_spacing=5,correct_for_mins_duplication=True,filter_trace=False,filter_driver=False,markers=None,
               write_file=False,filename=None,digit_of_precision='all',mode='f',date=True,log_file=None,delimiter='\t',exclude=None):
    
    """
    Visualize and/or return objects derived from an EDA signal: patching,
    regularized deconvolution (driver), filtering, tonic/phasic separation,
    relevant peaks/masks, and tonic interpolation grid.

    Parameters
    ----------
    trace : array-like, shape (N,)
        Input EDA signal (Skin Conductance).
    tvec : array-like, shape (N,)
        Time vector (s). Must be uniformly sampled.
    visualisation_choice : sequence of str
        Objects to compute/plot. Supported values:
        {'trace', 'filtered trace', 'patched trace',
         'driver', 'filtered driver', 'patched driver',
         'tonic driver', 'phasic driver',
         'relevant peaks', 'relevant mask', 'interpeak mask',
         'interpolation grid',
         'phasic relevant peaks', 'phasic relevant mask',
         'markers'}.
        Can contain one or more elements.
    param : tuple(float, float) or None, optional
        (tau_l, tau_v) for driver deconvolution. Required if any
        driver-related element is requested (driver/tonic/phasic,
        masks or interpolation grid).
    show_plot : bool, optional
        If True, create matplotlib plots. Default is True.
    Green : callable, optional
        Green’s function of the EDA model (e.g. `EDA.Green_EDA`).
    epsilon : float or None, optional
        Regularization parameter for `EDA.reg_deconvolution`.
    d : {'auto', ...} or float, optional
        Parameter for `EDA.patcher` (threshold/distance).
    atol_patcher : float, optional
        Absolute tolerance for the patcher. Default 1e-10.
    trace_filter_order : int or None, optional
        Bessel filter order for the trace. Required if
        'filtered trace' is requested or `filter_trace=True`.
    driver_filter_order : int or None, optional
        Bessel filter order for the driver. Required if
        'filtered driver' is requested or `filter_driver=True`.
    trace_cutoff_frequency : float or None, optional
        Cutoff frequency (Hz) for the trace filter.
    driver_cutoff_frequency : float or None, optional
        Cutoff frequency (Hz) for the driver filter.
    delta : float or None, optional
        Threshold for relevant peak detection in the driver. Required by:
        'relevant peaks/mask', 'interpeak mask', 'interpolation grid',
        'tonic driver', 'phasic driver', 'phasic relevant peaks/mask'.
    toll : float, optional
        Additional tolerance for peak detection.
    include_mins : bool, optional
        If True, also include minima in relevant masks. Default is True.
    Interpolation_grid_spacing : int, optional
        Step (in samples) for tonic interpolation grid. Default 5.
    correct_for_mins_duplication: bool, optional
        If True enables the correction for minima duplication
    filter_trace : bool, optional
        If True, apply zero-phase Bessel filter to the trace
        (with fallback if needed).
    filter_driver : bool, optional
        If True, apply zero-phase Bessel filter to the driver
        (with fallback if needed).
    markers : array-like of float, optional
        Time values (s) of vertical markers (required if 'markers' is included).
    write_file: bool, False
        If true the data plotted will be written in a txt file. In the case of relevant peaks the function by default will save the index, the time positions and the heights of the peaks 
    filename: str, None
        name of the file to write
    digit_of_precision: int, 'all'
    mode=str, 'f'
    date=bool, True.
        If true the date will be written in the file
    log_file: str, None
        if not None it will be written in the file header
    delimiter=str, '\t'
        delimiter in the file
    exclude: list of str; defaul =None
        list of datas not to be saved in the file


    Returns
    -------
    Vectors : dict
        Dictionary with computed arrays, depending on `visualisation_choice`. Possible keys:
        - 'time' : ndarray, tvec
        - 'trace' : ndarray
        - 'filtered trace' : ndarray
        - 'patched time' : ndarray
        - 'patched trace' : ndarray
        - 't0', 'tf' : start/end of valid segment (from patcher)
        - 'driver' : ndarray
        - 'filtered driver' : ndarray
        - 'patched driver' : ndarray
        - 'tonic driver' : ndarray
        - 'phasic driver' : ndarray
        - 'relevant mask' : boolean ndarray
        - 'relevant peaks index' : ndarray
        - 'relevant peaks times' : ndarray
        - 'relevant peaks heights' : ndarray
        - 'interpeak mask' : boolean ndarray
        - 'time grid' : ndarray
        - 'Point to interpolate' : ndarray
        - 'phasic relevant mask' : boolean ndarray
        - 'phasic relevant peaks index' : ndarray
        - 'phasic relevant peaks times' : ndarray
        - 'phasic relevant peaks heights' : ndarray
        - 'markers' : ndarray

    Raises
    ------
    ValueError
        - `tvec` is not uniformly sampled.
        - Unrecognized element in `visualisation_choice`.
        - `param` missing or not length 2 when driver-related elements are requested.
        - Filtering requested without order/cutoff frequency.
        - Driver analysis/masks/grid requested without `delta`.
        - 'markers' requested but `markers` is empty.
        - Driver-related masks/grid requested without including
          at least one of {'driver', 'filtered driver', 'patched driver'}.
        - “phasic relevant …” requested without including 'phasic driver'.
        - Normalized cutoff frequencies Wn/Wn_dr outside (0, 1).

    Notes
    -----
    - Filtering is implemented with SOS (`sosfiltfilt` zero-phase, fallback to `sosfilt`).
    - Tonic component is estimated on an interpolation grid over inter-peak segments.
    - If only 'patched driver' is displayed, masks/peaks are recomputed on the patched driver
      and may differ from those on the filtered driver (warnings are printed).
    - Dependencies: `numpy`, `scipy.signal`, `matplotlib.pyplot`, EDA module with:
      `patcher`, `reg_deconvolution`, `best_index_finder`, `relevant_peaks_mask`,
      `rel_peaks_finder`, `Interp_grid`, `Tonic_driver_extractor`, `Green_EDA`.

    Examples
    --------
    >>> # Simple trace
    >>> V = visualizer(trace, tvec, ['trace'])
    >>> # Filtered driver with tonic and phasic components
    >>> tau_l, tau_v = 1.2, 2.5
    >>> V = visualizer(trace, tvec,
    ...                ['filtered driver', 'tonic driver', 'phasic driver'],
    ...                param=(tau_l, tau_v),
    ...                driver_filter_order=3, driver_cutoff_frequency=1.0,
    ...                delta=0.05, Interpolation_grid_spacing=5)
    >>> # Patching + driver + markers
    >>> V = visualizer(trace, tvec, ['patched trace', 'patched driver', 'markers'],
    ...                param=(tau_l, tau_v), markers=[12.0, 34.5])
    """





    trace=np.asarray(trace)
    tvec=np.asarray(tvec)
    if markers is None:   #inizializzazione
        markers = []
    dts = np.diff(tvec)
    if not np.allclose(dts, dts[0], rtol=1e-6, atol=1e-12):
        raise ValueError("tvec deve essere uniformemente campionato.")
    dt = float(dts[0])
    fs = 1 / dt
    #CONTROLLI
    if not all(x in ['trace','filtered trace','patched trace','driver','filtered driver','patched driver','tonic driver','phasic driver',
                     'interpolation grid','relevant peaks','relevant mask','interpeak mask','phasic relevant peaks','phasic relevant mask','markers'] for x in visualisation_choice):
        raise ValueError('unrecognised object in the visualisation_choice array')
    if any('driver' in x for x in visualisation_choice):
        if param is None or len(param) != 2:     #Controllo param
            raise ValueError("param must be a (tau_l, tau_v) tuple or array")
    if 'filtered trace' in visualisation_choice or filter_trace:
        if trace_filter_order==None or trace_cutoff_frequency==None:
            raise ValueError('trace filter order and trace cutoff frequency required for trace filtering')
    if 'filtered driver' in visualisation_choice or (filter_driver and 'driver' in visualisation_choice):
        if (driver_filter_order==None or driver_cutoff_frequency==None):
            raise ValueError('driver filter order and driver cutoff frequency required for driver filtering')
    if any(x in ['tonic driver','phasic driver','relevant peaks','relevant mask','interpeak mask','interpolation grid'] for x in visualisation_choice):
        if delta==None:
            raise ValueError('delta is required if driver analisys is perormed')
    if 'markers' in visualisation_choice and len(markers)==0:
        raise ValueError('Markers vector required if markers are to be visualised')
    if any(x in visualisation_choice for x in ['relevant peaks','relevant mask','interpeak mask','interpolation grid']) and not any(x in visualisation_choice for x in ['driver','filtered driver','patched driver']): #se chiedo accessori del driver completo senza driver: fail
        raise ValueError("It's impossible to visualize complete driver-related objects withouth showing the complete driver")
    if ('phasic relevant peaks' in visualisation_choice or 'phasic relevant mask' in visualisation_choice) and 'phasic driver' not in visualisation_choice:
        raise ValueError('impossible to show the phasic driver relevant peaks or mask without the phasic driver')

    if 'filtered trace' in visualisation_choice or filter_trace:
        Wn = 2 * trace_cutoff_frequency / fs    #è un controllo necessario da fare, ma in questo caso se il segnale lo rispettava prima, un passa basso non crea problemi
        # Get filter in second-order sections (recommended for stability)   #consigli che ho trovato chiedendo all'AI
        # validazione
        if not (0.0 < Wn < 1.0):
            raise ValueError('2 * trace_frequency_cutoff/fs must be in [0,1]')
        sos = sp.signal.bessel(N=trace_filter_order, Wn=Wn, btype='low', analog=False, output='sos')
        # filtra con fallback se padlen è troppo grande
        try:
            BesselFiltr_SC = sp.signal.sosfiltfilt(sos, trace)  # zero-phase
        except ValueError:
            # Fallback più tollerante
            try:
                BesselFiltr_SC = sp.signal.sosfiltfilt(sos, trace, method='gust')
            except Exception:
                # Ultimo fallback: forward-only (perde fase zero, ma evita crash)
                BesselFiltr_SC = sp.signal.sosfilt(sos, trace)
                print('Warning: non zero phase present in the filter')
    
    if filter_trace:
        trace_use=BesselFiltr_SC           #trace_use è quella che si usa se non sono specificati assieme 'trace' e 'filtered trace'
    else:
        trace_use=trace
    if any(x in visualisation_choice for x in ['patched trace','driver','patched driver','filtered driver','tonic driver','phasic driver']):
        tpatch,tracepatch,t0,tf=patcher(trace_use,tvec,d,atol=atol_patcher)
    if any(x in visualisation_choice for x in ['driver','interpolation grid','relevant peaks','relevant mask','interpeak mask',
                                               'phasic relevant peaks','phasic relevant mask','patched driver','filtered driver','tonic driver','phasic driver']):
        regdriverpatch=reg_deconvolution(tracepatch,Green,tpatch,*param,mode='continuous',epsilon=epsilon)
        start,stop=best_index_finder(tpatch,t0,tf)
        regdriver=regdriverpatch[start:stop+1]
        if filter_driver or 'filtered driver' in visualisation_choice:
            Wn_dr = 2 * driver_cutoff_frequency / fs    #è un controllo necessario da fare, ma in questo caso se il segnale lo rispettava prima, un passa basso non crea problemi
            # Get filter in second-order sections (recommended for stability)   #consigli che ho trovato chiedendo all'AI
            # validazione
            if not (0.0 < Wn_dr < 1.0):
                raise ValueError('2 * trace_frequency_cutoff/fs must be in [0,1]')
            sos = sp.signal.bessel(N=driver_filter_order, Wn=Wn_dr, btype='low', analog=False, output='sos')
            # filtra con fallback se padlen è troppo grande
            try:
                BesselFiltr_driver = sp.signal.sosfiltfilt(sos, regdriver)  # zero-phase
            except ValueError:
                # Fallback più tollerante
                try:
                    BesselFiltr_driver = sp.signal.sosfiltfilt(sos, regdriver, method='gust')
                except Exception:
                    # Ultimo fallback: forward-only (perde fase zero, ma evita crash)
                    BesselFiltr_driver = sp.signal.sosfilt(sos, regdriver)
                    print('Warning: non zero phase present in the filter')
        if filter_driver:
            driver_use=BesselFiltr_driver    #driver_use È quello che si userà se non sono specificati assieme 'driver' e 'filtered driver'
        else:
            driver_use=regdriver
    if any(x in visualisation_choice for x in ['interpolation grid','relevant peaks','relevant mask','interpeak mask',
                                               'phasic relevant peaks','phasic relevant mask','tonic driver','phasic driver']):
        rel,peak_mask=relevant_peaks_mask(driver_use,delta,toll=toll,include_mins=include_mins)
        Interp_mask=~peak_mask
        tgrid,Point_to_interpolate=Interp_grid(driver_use,Interp_mask,tvec,grid_spacing=Interpolation_grid_spacing,correct_for_mins_duplication=correct_for_mins_duplication)
        tonic_driver_f=Tonic_driver_extractor(tgrid,Point_to_interpolate)
        tonic_driver=tonic_driver_f(tvec)
    if 'phasic driver' in visualisation_choice:
        Phasic_driver=driver_use-tonic_driver
        if 'phasic relevant peaks' in visualisation_choice and 'phasic relevant mask' not in visualisation_choice:
            phasic_relevant_peaks=rel_peaks_finder(Phasic_driver,delta,toll=toll)
        if 'phasic relevant mask' in visualisation_choice:
            phasic_relevant_peaks,phasic_relevant_mask=relevant_peaks_mask(Phasic_driver,delta,toll=toll)
    #Ora i vettori da restituire e i grafici
    Vectors={}
    trace_visualisation=[]
    driver_visualisation=[]
    markpres='markers' in visualisation_choice  #boleano sulla presenza dei marker. Così non mi serve più lavorare con tutto visualisation_choice
    for x in visualisation_choice:
        if 'trace' in x:
            trace_visualisation.append(x)
        else:
            driver_visualisation.append(x)
    if show_plot:
        title_string_trace='EDA'
        for i,x in enumerate(trace_visualisation):
            if i<len(trace_visualisation)-2:
                title_string_trace+=' '+x+','
            elif i==len(trace_visualisation)-2:
                title_string_trace+=' '+x+' and'
            else:
                title_string_trace+=' '+x

        title_string_driver='extracted'
        for i,x in enumerate(driver_visualisation):
            if i<len(driver_visualisation)-2:
                title_string_driver+=' '+x+','
            elif i==len(driver_visualisation)-2:
                title_string_driver+=' '+x+' and'
            else:
                title_string_driver+=' '+x
    
    # Ora possiamo occuparci delle due parti separatamente. prepariamo i grafici se show_plot=True

        if not (len(trace_visualisation)>0 and len(driver_visualisation)>0):  #se non ci sono entrambe
            if len(driver_visualisation)==0: #se non ci sono driver
                fig,axtr=plt.subplots(figsize=(13,5))   #una sola figura
                axtr.set_title(title_string_trace,fontsize=14)
                axtr.grid()
                axtr.set_xlabel('time [s]',fontsize=14)
                axtr.set_ylabel(r'SC [$\mu S$]',fontsize=14)
            elif len(trace_visualisation)==0:
                fig,axdr=plt.subplots(figsize=(13,5))   #se non c'è nessuna traccia
                axdr.set_title(title_string_driver,fontsize=14)
                axdr.grid()
                axdr.set_xlabel('time [s]',fontsize=14)
                axdr.set_ylabel(r'Driver [$\mu S$]',fontsize=14)
        else:   
            fig,(axtr,axdr)=plt.subplots(1,2,figsize=(13,5))  #altrimenti 2
            axtr.set_title(title_string_trace,fontsize=14)
            axdr.set_title(title_string_driver,fontsize=14)
            axtr.grid()
            axdr.grid()
            axtr.set_xlabel('time [s]',fontsize=14)
            axdr.set_xlabel('time [s]',fontsize=14)
            axtr.set_ylabel(r'SC [$\mu S$]',fontsize=14)
            axdr.set_ylabel(r'Driver [$\mu S$]',fontsize=14)

    #cominciamo a gestire uno per uno i plot
    #Traccia
    if len(trace_visualisation)>0:    #se abbiamo delle tracce
        if 'trace' in trace_visualisation and 'filtered trace' in trace_visualisation:  #se ci sono sia trace che filtered trace
            Vectors.update({'time':tvec,'trace':trace,'filtered trace':BesselFiltr_SC})
            if show_plot:
                axtr.plot(tvec,trace,label='trace',lw=3)   #plotto trace
                axtr.plot(tvec,BesselFiltr_SC,'--',label='filtered trace',lw=2)  #plotto la filtered
        elif 'trace' in trace_visualisation:   #se c'è trace e not il filtrato
            Vectors.update({'time':tvec,'trace':trace})
            if show_plot:
                axtr.plot(tvec,trace_use,label='trace',lw=3)    #uso trace_use
        elif 'filtered trace' in trace_visualisation:  #se c'è solo filterd trace
            Vectors.update({'time':tvec,'filtered trace':BesselFiltr_SC})
            if show_plot:
                axtr.plot(tvec,BesselFiltr_SC,label='filtered trace',lw=3)    #plotto la filtered
        if 'patched trace' in trace_visualisation: #questa non ha bisogno di casi separati
            Vectors.update({'patched time': tpatch,'patched trace':tracepatch,'t0':t0,'tf':tf})
            if show_plot:
                axtr.plot(tpatch,tracepatch,lw=2,label='patched trace')
        if markpres:   #e marker
            if show_plot:
                for j,t in enumerate(markers):
                    if j==0:
                        axtr.axvline(t,label='markers',ls=':')
                    else:
                        axtr.axvline(t,ls=':')
        if show_plot:
            axtr.legend(fontsize=12)
        
    
    if len(driver_visualisation)>0:   #se abbiamo dei driver: (prima parte identica)
        shift_condition='patched driver' in driver_visualisation and not any(x in driver_visualisation for x in ['driver','filtered driver']) # se plotto solo questo come driver shifto tutte le maskere perchè ci si adattino
        shift=0  #lo inizializzo
        if 'driver' in driver_visualisation and 'filtered driver' in driver_visualisation:  #se ci sono sia driver che filtered driver
            Vectors.update({'time':tvec,'driver':regdriver,'filtered driver':BesselFiltr_driver})
            if show_plot:
                axdr.plot(tvec,regdriver,label='driver',lw=3)   #plotto trace
                axdr.plot(tvec,BesselFiltr_driver,'--',label='filtered driver',lw=2)  #plotto la filtered
        elif 'driver' in driver_visualisation:   #se c'è driver e not il filtrato
            Vectors.update({'time':tvec,'driver':driver_use})
            if show_plot:
                axdr.plot(tvec,driver_use,label='driver',lw=3)    #uso driver_use
        elif 'filtered driver' in driver_visualisation:  #se c'è solo filterd driver
            Vectors.update({'time':tvec,'filtered driver':BesselFiltr_driver})
            if show_plot:
                axdr.plot(tvec,BesselFiltr_driver,label='filtered driver',lw=3)    #plotto la filtered
        if 'patched driver' in driver_visualisation: #questa non ha bisogno di casi separati
            Vectors.update({'patched time': tpatch,'patched driver':regdriverpatch,'t0':t0,'tf':tf})
            if show_plot:
                axdr.plot(tpatch,regdriverpatch,lw=2,label='patched driver')
        if markpres:   #e marker
            if show_plot:
                for j,t in enumerate(markers):
                    if j==0:
                        axdr.axvline(t,label='markers',ls=':')
                    else:
                        axdr.axvline(t,ls=':')
        if 'tonic driver' in driver_visualisation:
            Vectors.update({'time': tvec,'tonic driver':tonic_driver})
            if show_plot:
                axdr.plot(tvec,tonic_driver,lw=2,label='tonic driver')
        if 'phasic driver' in driver_visualisation:
            Vectors.update({'time': tvec,'phasic driver':Phasic_driver})
            if show_plot:
                axdr.plot(tvec,Phasic_driver,lw=2,label='phasic driver')
        if 'relevant mask' in driver_visualisation:
            Vectors.update({'relevant mask':peak_mask})
            if shift_condition:
                _,peak_mask=relevant_peaks_mask(regdriverpatch,delta,toll)
                Vectors.update({'relevant mask':peak_mask})
                print('Warning: patched driver is never filtered so this mask might be different from the actual driver one if filtered')
            if show_plot:
                t_plot=tvec
                driver_plot=driver_use
                if shift_condition:
                    t_plot=tpatch
                    driver_plot=regdriverpatch
                axdr.plot(t_plot[peak_mask],driver_plot[peak_mask],'*',label='relevant peaks mask')
        if 'relevant peaks' in driver_visualisation:
            Vectors.update({'relevant peaks index':rel})
            Vectors.update({'relevant peaks times':tvec[rel]})
            Vectors.update({'relevant peaks heights':driver_use[rel]})
            if shift_condition:
                rel=rel_peaks_finder(regdriverpatch,delta,toll)
                Vectors.update({'relevant peaks index':rel})
                Vectors.update({'relevant peaks times':tpatch[rel]})
                Vectors.update({'relevant peaks heights':regdriverpatch[rel]})
                print('Warning: patched driver is never filtered so those peaks might be different from the actual driver ones if filtered')
            if show_plot:
                t_plot=tvec
                driver_plot=driver_use
                if shift_condition:
                    t_plot=tpatch
                    driver_plot=regdriverpatch
                axdr.plot(t_plot[rel],driver_plot[rel],'d',label='relevant peaks')
        if 'phasic relevant mask' in driver_visualisation:
            Vectors.update({'phasic relevant mask':phasic_relevant_mask})
            if show_plot:
                axdr.plot(tvec[phasic_relevant_mask],Phasic_driver[phasic_relevant_mask],'*',label='phasic driver relevant mask')
        if 'phasic relevant peaks' in driver_visualisation:
            Vectors.update({'phasic relevant peaks index':phasic_relevant_peaks})
            Vectors.update({'phasic relevant peaks times':tvec[phasic_relevant_peaks]})
            Vectors.update({'phasic relevant peaks heights':Phasic_driver[phasic_relevant_peaks]})
            if show_plot:
                axdr.plot(tvec[phasic_relevant_peaks],Phasic_driver[phasic_relevant_peaks],'d',label='phasic driver relevant peaks')
        if 'interpeak mask' in driver_visualisation:
            Vectors.update({'interpeak mask':Interp_mask})
            if shift_condition:
                _,peak_mask=relevant_peaks_mask(driver_use,delta,toll)
                Interp_mask=~peak_mask
                Vectors.update({'interpeak mask':Interp_mask})
            if show_plot:
                t_plot=tvec
                driver_plot=driver_use
                if shift_condition:
                    t_plot=tpatch
                    driver_plot=regdriverpatch
                    print('Warning: patched driver is never filtered so this peaks might be different from the actual driver one if filtered')
                axdr.plot(t_plot[Interp_mask],driver_plot[Interp_mask],'s',label='Interpeaks mask')
        if 'interpolation grid' in driver_visualisation:
            if shift_condition:
                shift=t0
                print('Warning: patched driver is never filtered and the Interpolation grid is always computed on the filtered driver if the command is given')
            Vectors.update({'time grid':tgrid+shift,'Point to interpolate':Point_to_interpolate})
            if show_plot:
                axdr.plot(tgrid+shift,Point_to_interpolate,'o',label='Interpolation grid')
        if show_plot:
            axdr.legend(fontsize=12)
        
    if markpres:
        Vectors.update({'markers':markers})  #If present we add the markers
    if show_plot:
        plt.show()

    if write_file:
        if filename is None:
            raise ValueError('insert a filename to save the datas')
        if exclude is None:
            to_save=list(Vectors.keys())
        to_save = list(set(Vectors.keys()) - set(exclude))
        to_save_array=[Vectors[k] for k in to_save]
        
        txt_file_writer(filename,to_save,*to_save_array,
                        digit_of_precision=digit_of_precision,mode=mode,
                        date=date,log_file=log_file,delimiter=delimiter)
    return Vectors



def Tonic_trace(tvec,tonic_driver,param,Green=Green_EDA,fidelity_level=0.99,twarm_up='auto'):
    """
    Reconstruct the tonic EDA trace by convolving a tonic driver with a Green function.

    Parameters
    ----------
    tvec : array_like
        Uniformly sampled time vector associated with `tonic_driver`.
    tonic_driver : array_like
        Tonic driver values to be converted into the tonic trace.
    param : sequence of float
        Parameters passed to `Green` (typically the two EDA time constants).
    Green : callable, optional
        Impulse response function used for the reconstruction. It must accept
        the signature ``Green(t, *param)``. Default: `Green_EDA`.
    fidelity_level : float, optional
        Fraction of the Green response mass that must be included before the
        returned trace is considered reliable. Must be smaller than 1.
        Default: 0.99.
    twarm_up : {'auto', None} or float, optional
        Controls how the initial convolution transient is handled:
        - 'auto': discards the initial part needed to reach `fidelity_level`;
        - None: returns the whole trace and reports the time at which the
          fidelity threshold is reached;
        - float: uses a custom warm-up duration in seconds.

    Returns
    -------
    dict
        Dictionary with:
        - 'tonic trace': reconstructed tonic trace;
        - 'time': time vector associated with the returned trace;
        - 't_fidelity': first time at which the requested fidelity is reached,
          or None if it is already satisfied at the beginning of the output.

    Raises
    ------
    ValueError
        If `fidelity_level >= 1`, if `tvec` is not uniformly sampled, if the
        input lengths are inconsistent, or if the requested warm-up exceeds the
        available signal duration.
    """
    if fidelity_level>=1:
        raise ValueError('fidelity level must be less then 1')
    gamma=-np.log(1-fidelity_level)

    tvec=np.asarray(tvec, dtype=float)
    tonic_driver=np.asarray(tonic_driver, dtype=float)
    if tvec.ndim != 1 or tonic_driver.ndim != 1:
        raise ValueError('tvec and tonic_driver must be one-dimensional arrays')
    if len(tvec) != len(tonic_driver):
        raise ValueError('tvec and tonic_driver must have the same length')
    if len(tvec) < 2:
        raise ValueError('at least two samples are required')

    dts = np.diff(tvec)
    if not np.allclose(dts, dts[0], rtol=1e-6, atol=1e-12):
        raise ValueError("tvec deve essere uniformemente campionato.")
    tl=float(np.max(param))
    tvec_use=tvec-tvec[0]
    if isinstance(twarm_up,str) and twarm_up=='auto':
        t_0_convolution=gamma*tl
        if t_0_convolution>tvec_use[-1]:
            raise ValueError('the fidelity level is too high for the time convolution required')
        t_0_ind=best_index_finder(tvec,t_0_convolution)
        t_return=tvec[t_0_ind:]
        tfidelity=t_return[0]
    elif isinstance(twarm_up,(int,float)):   #dico io quanto dura il tempo di warm up
        twarm_up=float(twarm_up)
        t_0_convolution=twarm_up
        if t_0_convolution>tvec_use[-1]:
            raise ValueError('the twarm_up is longer then the time vector')
        t_return=tvec
        tfidelity=gamma*tl-t_0_convolution
        if tfidelity<=0:
            tfidelity = None
        else:
            tfidelity += tvec[0]
    elif twarm_up is None:
        t_0_convolution=0
        t_return=tvec
        tfidelity=gamma*tl+tvec[0]
        if tfidelity>t_return[-1]:
            raise ValueError('the fidelity level is too high for the time convolution required')
        
    green_kernel = Green(tvec_use, *param)
    tonic_trace=convolution(tonic_driver, green_kernel, mode='scaled', veca=tvec_use)
    tonic_out=tonic_trace[len(tonic_trace)-len(t_return):]
    out={'tonic trace':tonic_out,'time':t_return,'t_fidelity':tfidelity}
    return out

































#Control section


if __name__ == '__main__':  # True only if module is run as a Python script
    assert Green_EDA(np.array([0]),1,1)==1
    assert Green_EDA(0,1,1)==1
    assert Green_EDA(0.0,1,1)==1






#Ciao <3
