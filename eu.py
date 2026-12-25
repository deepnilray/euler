# shared helpers for reading the public Euclid DR1 HATS catalogues
import sys,os,time,numpy as np,pandas as pd,healpy as hp,pyarrow.fs as pf,pyarrow.parquet as pq,pyarrow as pa
from scipy.spatial import cKDTree
R='nasa-irsa-euclid-dr1/contributed/dr1/hats/reformatted_catalogs/'
def ds(c): return f'{R}{c}/euclid_dr1_reformatted_catalogs_{c}-hats/dataset/'
fs=pf.S3FileSystem(anonymous=True,region='us-east-1',request_timeout=40,connect_timeout=10)
def xyz(ra,de): a,d=np.radians(np.asarray(ra,float)),np.radians(np.asarray(de,float)); return np.c_[np.cos(d)*np.cos(a),np.cos(d)*np.sin(a),np.sin(d)]
AS=np.pi/180/3600
