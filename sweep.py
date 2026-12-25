# every Euclid wide object: galaxy hosts (VIS<21) and every catalogued object (VIS<24) inside 3x the host outline.
# inside 1x = signal region, 1.5-3x = built-in luck region. usage: sweep.py shard nshard [nmax]
import sys; sys.path.insert(0,'.'); from eu import *; pa.set_cpu_count(2)
CC=['object_id','ra','dec','vis_det','flux_segmentation','flux_vis_psf','flux_vis_1fwhm_aper','flux_vis_2fwhm_aper','flux_y_templfit','flux_j_templfit','flux_h_templfit','point_like_prob','spurious_flag','mumax_minus_mag','segmentation_area','position_angle','ellipticity','gaia_id','tileid']
OUT='out/'; c='mer_catalogue_wide_survey'
def mag(f): return 23.9-2.5*np.log10(np.where(f>0,f,np.nan))
def do(j):
    f=f'{ds(c)}Norder={j.Norder}/Dir={j.Dir}/Npix={j.Npix}/part0.snappy.parquet'; o=f'{OUT}{j.Norder}_{j.Npix}'
    if os.path.exists(o+'.pq'): return 0,0,0
    for k in range(6):
        try:
            P=pq.ParquetFile(fs.open_input_file(f),pre_buffer=True); L=[]
            for g in range(P.metadata.num_row_groups):
                t=P.read_row_group(g,columns=CC).to_pandas(); t['m']=mag(t.flux_segmentation.values).astype('f4'); L.append(t[(t.spurious_flag==0)&(t.vis_det==1)&(t.m<24)].drop(columns=['spurious_flag','vis_det','flux_segmentation']))
            n=P.metadata.num_rows; break
        except Exception as e:
            err=repr(e)[:200]; time.sleep(2+k)
    else: print('BAD',j.Norder,j.Npix,err,flush=True); return -1,0,0
    t=pd.concat(L,ignore_index=True); del L
    q=np.clip(1-t.ellipticity.values,.15,1); R=np.sqrt(t.segmentation_area.values/np.pi/q)*.1; pl=t.point_like_prob.fillna(0).values; star=(t.gaia_id.notna()&(t.gaia_id>0)&(t.mumax_minus_mag<-1.5)).values|(pl>.5)
    h=np.where((t.m<21)&(R>1)&~star)[0]; V=xyz(t.ra,t.dec); T=cKDTree(V); O=[pd.DataFrame(dict(h=np.zeros(0,int),c=np.zeros(0,int),d=np.zeros(0,'f4'),e=np.zeros(0,'f4')))]
    for lo,hi in ((1,2),(2,3),(3,5),(5,8),(8,15),(15,30),(30,np.inf)):
        i=h[(R[h]>=lo)&(R[h]<hi)]
        if not len(i): continue
        M=cKDTree(V[i]).sparse_distance_matrix(T,3*R[i].max()*AS,output_type='coo_matrix'); a,b=i[M.row],M.col; k=a!=b; a,b=a[k],b[k]
        dx=((t.ra.values[b]-t.ra.values[a]+180)%360-180)*np.cos(np.radians(t.dec.values[a]))*3600; dy=(t.dec.values[b]-t.dec.values[a])*3600; pa_=np.radians(t.position_angle.values[a]+0.); x=dx*np.sin(pa_)+dy*np.cos(pa_); y=dx*np.cos(pa_)-dy*np.sin(pa_); e=np.hypot(x,y/q[a])/R[a]; k=(e<3)&(t.m.values[b]>t.m.values[a]); O.append(pd.DataFrame(dict(h=a[k],c=b[k],d=np.hypot(dx,dy)[k].astype('f4'),e=e[k].astype('f4'))))
    p=pd.concat(O,ignore_index=True); n_h=len(h); t['R']=R.astype('f4'); t=t.astype({x:'f4' for x in CC if x.startswith('flux') and x in t})
    hh=t.iloc[h]; ed=np.zeros(len(h),bool)
    for w in range(64):
        s=3*hh.R.values/3600; de=np.clip(hh.dec.values+s*np.sin(w*np.pi/32),-90,90); ed|=hp.ang2pix(2**j.Norder,hh.ra.values+s*np.cos(w*np.pi/32)/np.cos(np.radians(hh.dec.values)),de,nest=True,lonlat=True)!=j.Npix
    H=t.loc[p.h,['object_id','ra','dec','m','R','ellipticity','position_angle','mumax_minus_mag']].add_prefix('h_').reset_index(drop=True); C_=t.loc[p.c].drop(columns=['segmentation_area','position_angle']).reset_index(drop=True); D=pd.concat([p[['d','e']],H,C_],axis=1)
    hh.loc[ed,['object_id','ra','dec','m','R']].to_parquet(o+'_edge.pq'); np.save(o+'_n.npy',np.array([n,len(t),n_h,ed.sum()]+[((hh.m>=a)&(hh.m<a+1)).sum() for a in range(12,21)])); D.to_parquet(o+'.tmp'); os.rename(o+'.tmp',o+'.pq'); return n,n_h,len(D)
if __name__=='__main__':
    os.makedirs('out',exist_ok=True)
    s,N=int(sys.argv[1]),int(sys.argv[2]); J=list(pd.read_csv(f'data/pi_{c}.csv').sample(frac=1,random_state=7).itertuples())[s::N]
    if len(sys.argv)>3: J=J[:int(sys.argv[3])]
    t0=time.time(); A=np.zeros(3)
    for i,j in enumerate(J): A+=do(j); print(i+1,len(J),A.astype(int).tolist(),round(time.time()-t0),flush=True)
    left=[1 for j in J if not os.path.exists(f'{OUT}{j.Norder}_{j.Npix}.pq')]; print('DONE' if not left else f'MISSING {len(left)}'); sys.exit(bool(left))
