"""Study constants and portable data locations. Set environment before importing training modules."""
import os,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import generate_binary_structure
ROOT=Path(__file__).resolve().parents[2]
DATA=Path(os.environ.get('BLOOMWATCH_DATA','data'))
IMAGES=DATA/'images'
MANIFESTS=ROOT/'manifests'
OUT=Path(os.environ.get('BLOOMWATCH_OUT','runs'))
DEVICE=torch.device(os.environ.get('BLOOMWATCH_DEVICE') or ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'))
BAND_POSITIONS=(1,2,5,6,7,8)
N_BANDS=6
PATCH_SIZE=32
CROPS_PER_SCENE=8
BATCH_SIZE=32
LEARNING_RATE=3e-4
MODEL_PROB_CUTOFF=0.50
NORM_SEED=42
SCREEN_SEED=42
SIM_SEED=20261120
LAKES=['clear_lake','dianchi_lake','northern_lake_okeechobee','northern_taihu','western_lake_erie']
LOSS_FAMILY={'per_lake':'BCE+Dice','yearwise':'BCE+Dice','leave_one_lake_out':'BCE'}
METHODS={'Baseline':(False,False,False),'H2':(False,True,False),'H3':(False,True,True)}
CONDITIONS={'dense':(None,None),'sparse0.001':('sparse',.001),'sparse0.01':('sparse',.01),'noise0.005':('noise',.005),'noise0.01':('noise',.01),'coarse5':('coarse',5),'few0.2':('few',.2)}
one_pixel=generate_binary_structure(2,1)
def log(*args): print(time.strftime('%H:%M:%S'),*args,flush=True)
