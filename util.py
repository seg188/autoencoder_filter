import h5py
import numpy as np
import numpy.ma as ma
from matplotlib import pyplot as plt
from tqdm import tqdm 
from scipy.optimize import curve_fit
import numpy.lib.recfunctions as rfn
from tqdm import tqdm 
import matplotlib
from sklearn.cluster import HDBSCAN, DBSCAN
from matplotlib.colors import LogNorm
import os
from dereference import get_event_hits_packets

def unique_to_channel_id(unique):
    return (unique % 100)

def unique_to_chip_id(unique):
    return ((unique// 100) % 1000)

def unique_to_io_channel(unique):
    return ((unique//(100*1000)) % 1000)

def unique_to_io_group(unique):
    return ((unique // (100*1000*1000)) % 1000)

def unique_chip_id(d):
    return ((d['io_group'].astype(int)*1000+d['io_channel'].astype(int))*1000 \
            + d['chip_id'].astype(int))*100

def unique_chip_id_scalar(io_group, io_channel, chip_id):
    return ((io_group*1000+io_channel)*1000 \
            + chip_id)*100

def get_translated_chip(chip, translation):
    iog = unique_to_io_group(chip)
    ioch = unique_to_io_channel(chip)
    ch = unique_to_chip_id(chip)
    return unique_chip_id_scalar(iog, ioch, ch+translation)
    
def unique_channel_id(d):
    return ((d['io_group'].astype(int)*1000+d['io_channel'].astype(int))*1000 \
            + d['chip_id'].astype(int))*100 + d['channel_id'].astype(int)

# map of channel id

chan_id_map=np.array([
    [4,  3,  2,  0,  63, 61, 60, 59],
    [5,  7,  6,  1,  62, 56, 57, 58],
    [11, 9,  8,  10, 52, 54, 55, 53],
    [15, 13, 12, 14, 48, 50, 51, 49],
    [19, 17, 18, 16, 44, 46, 45, 47],
    [21, 23, 22, 20, 42, 40, 41, 43],
    [26, 25, 24, 30, 33, 39, 38, 37],
    [27, 28, 29, 31, 32, 34, 35, 36]])

# Construct inverse map:

channel_to_idx = np.array([ (-1, -1) ]*64)

for i in range(8):
    for j in range(8):
        channel_to_idx[ chan_id_map[i, j] ] = (i, j)


bad_indices=[]
for chan in (6, 7, 24):
    i, j = channel_to_idx[chan]
    for t_i in [0, 8, 16]:
        for t_j in [0, 8, 16]:
            bad_indices.append( (i+t_i, j+t_j) )

def get_training_data(hits):
    
    event_data = []
    event_data_hit_id = []

    hit_ids = hits['id']

    ##mask hits not in module 2
    mod2mask = np.logical_or(hits['io_group']==5, hits['io_group']==6)
    
    if np.sum(mod2mask)<5: 
        return None, None
    
    hits=hits[mod2mask]
    un = unique_channel_id(hits)

    # Also generate a map that maps each hit to [training_sample_n, i, j, k] relevant for filtering
    
    min_t = np.min(hits['ts_pps'])
    max_t = 26 * 100 + min_t
    bins = np.linspace(min_t, max_t, 101)
    
    un_chip = (un//100)*100
    
    for chip in set(un_chip):
    
        # get data from this chip and all adject chips
        this_chip_mask =  un_chip==chip
        chid =  unique_to_chip_id(chip)
        
        if np.sum(this_chip_mask)<5: continue

        i_training_entry = len(event_data)
    
        chip_hits = hits[this_chip_mask]
    
        # channel time series data
        data = np.zeros( (24, 24, 100) )
        data_hit_id = np.zeros( (24, 24, 100) )

        for t_i in [-1, 0, 1]:
            for t_j in [-1, 0, 1]:

                # Get Adjacnet hit data
                trans = t_i*10 + t_j
                tchip = get_translated_chip(chip, trans)
                mask = un_chip==tchip
                
                if np.sum(mask)==0: continue
            
                chip_hits = hits[mask]
    
                for chan in range(64):
                    chan_hits = chip_hits[chip_hits['channel_id']==chan]
                    dig = np.digitize(chan_hits['ts_pps'], bins)
    
                    i, j = channel_to_idx[chan]
    
                    for k in range(100):
                        m = dig==k
                        
                        if np.sum(m)==0: continue
                        qsum = np.sum( chan_hits['Q'].data[ m ] )
                        data[i + 8*(t_i + 1), j + 8*(t_j + 1), k] = qsum if ~np.isnan(qsum) else 0

                        if t_i==0 and t_j==0:
                            # we are on the chip of interest, lets fill the map!
                            index_from_id = np.argwhere(chan_hits['id'].data[ m ][0] == hit_ids)[0]
                            data_hit_id[i + 8*(t_i + 1), j + 8*(t_j + 1), k] = index_from_id

        event_data.append(data)
        event_data_hit_id.append(  data_hit_id  )

    if len(event_data)==0: return None, None
        
    return event_data, event_data_hit_id
    
