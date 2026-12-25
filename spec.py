import sys,os,time,pickle,warnings,numpy as np,pandas as pd,pyarrow as pa,pyarrow.fs as pf,pyarrow.parquet as pq; from multiprocessing import Pool; from scipy.ndimage import gaussian_filter1d as gf
from threadpoolctl import threadpool_limits
warnings.filterwarnings('ignore')
W=11900+13.4*np.arange(531); X=(W-15400)/3200; P=np.polynomial.legendre.legvander(X,7)
c=np.load('data/t.npz'); G,C=c['G'],c['C']; Cs=gf(C,220,mode='nearest')
for _ in range(6): u=np.minimum(C,Cs*1.03); Cs=gf(u,160,mode='nearest')
L=C/Cs-1
Z=np.exp(np.arange(np.log(1.02),np.log(5.3),.0012))-1; lw=np.log(W); TZ=np.array([np.interp(lw-np.log1p(z),G,L,left=0,right=0) for z in Z])
WC=np.arange(12400,18550,20.); NW=[(l,s) for s in (12,20,32) for l in WC]; TN=np.array([np.exp(-.5*((W-l)/s)**2) for l,s in NW]); BW=[(l,s) for s in (70,120,180,260) for l in WC[::2]]; TB=np.array([np.exp(-.5*((W-l)/s)**2) for l,s in BW]); SP=np.arange(12500,18500,40.); TS=np.array([1/(1+np.exp(-(W-l)/40)) for l in SP]); TS=np.r_[TS,-TS]; BX=np.array([1.*((W>a)&(W<a+d)) for d in (300,600,1000) for a in range(12300,18300,100)]); BX=np.r_[BX,-BX]
def scan(T,Q,yr,w,cont):
    T1,T2=CA[id(T)]; g=(w*cont); M=np.c_[g*yr,Q*g[:,None]].astype('f4'); R=(T1@M).astype(float); b=R[:,0]; full=(T2@(g*g).astype('f4')).astype(float); n=full-(R[:,1:]**2).sum(1)
    good=(n>.03*full)&(n>0); a=np.where(good,b/np.where(good,n,1),0); return np.where(good&(a>0),b*b/np.where(good,n,1),0),a
CA={id(T):(T.astype('f4'),(T*T).astype('f4')) for T in (TZ,TN,TB,TS,BX)}
def one(s,v,m,n,full):
    k=(v>0)&(n>0)&((m&5)==0)&(W>12300)&(W<18600)&np.isfinite(s)
    if k.sum()<200: return None
    k&=np.convolve(k,np.ones(7),'same')>=6; med=np.median(s[k]) if k.any() else 0
    if k.sum()<200: return None
    v=np.where(k,v,1)
    for it in range(2):
        w=np.where(k,1/np.sqrt(np.abs(v)+(.04*med)**2),0); Q,_=np.linalg.qr(P*w[:,None]); y=np.where(k,s,0)*w; cf=Q@(Q.T@y); yr=y-cf; cont=np.where(w>0,cf/np.where(w>0,w,1),0)
        if it==0:
            q=yr; nb=np.maximum(np.abs(np.roll(q,1)),np.abs(np.roll(q,-1))); k=k&~((np.abs(q)>8)&(nb<.3*np.abs(q)))
    sg=np.median(np.abs(np.diff(y[k])))*1.4826/np.sqrt(2); sg=max(sg,1); yr=yr/sg; wn=w/sg; c2=np.maximum(cont,.15*abs(med)+1e-12)
    d,a=scan(TZ,Q,yr,wn,c2); j=d.argmax()
    if d[j]<25 and not full: return None
    far=np.abs(np.log1p(Z)-np.log1p(Z[j]))>.02; j2=(d*far).argmax()
    dn,an=scan(TN,Q,yr,wn,1.); i=dn.argmax(); db,ab=scan(TB,Q,yr,wn,1.); h=db.argmax()
    ds=scan(TS,Q,yr,wn,1.)[0].max(); dx=scan(BX,Q,yr,wn,1.)[0].max()
    mz=TZ[j]>.25; g=k&mz; cov=g.sum()/max(((W>12000)&(W<18800)&mz).sum(),1)
    return [k.sum(),sg,med,np.median(cont[k]*wn[k]),d[j],Z[j],a[j],d[j2],Z[j2],dn[i],*NW[i],db[h],*BW[h],ab[h]*BW[h][1]*2.507/max(np.interp(BW[h][0],W,cont),1e-12),(yr**2).sum(),float((np.abs(yr)>5).sum()),ds,dx,cov,int(mz.sum())]
N=['npix','sg','med','csnr','dq','zq','aq','dq2','zq2','dn','ln','sn','db','lb','sb','ewb','chi0','n5','ds','dx','cov','nmz']; FE=['npix','sg','csnr','dq','zq','aq','dn','sn','db','sb','ds','dx','cov','nmz','n5']; RA=['dq2','dn','db','ds','dx','chi0']
C0='sir_combined_spectra_v2'; R=f'nasa-irsa-euclid-dr1/contributed/dr1/hats/reformatted_catalogs/{C0}/euclid_dr1_reformatted_catalogs_{C0}-hats/'; CO=['object_id','ra_obj','dec_obj','lrange']+[f'spectrum.{x}.list.element' for x in ('signal','var','mask','ndith')]; KEEP,SPEC,CTRL=.8,.98,1/2000
MODEL=pickle.load(open('data/m.pkl','rb'))
def fs(): return pf.S3FileSystem(anonymous=True,region='us-east-1',connect_timeout=15,request_timeout=60)
def mat(st,x,t):
    a=st.field(x); a=a.combine_chunks() if isinstance(a,pa.ChunkedArray) else a; o=a.offsets.to_numpy(); return np.diff(o),o,a.values.to_numpy(zero_copy_only=False).astype(t)
def group(o,n,g):
    P=pq.ParquetFile(fs().open_input_file(f'{R}dataset/Norder={o}/Dir={n//10000*10000}/Npix={n}/part0.snappy.parquet'),pre_buffer=True); t=P.read_row_group(g,columns=CO).combine_chunks()
    st=t['spectrum'].chunk(0) if t.num_rows else None
    if st is None: return 0,0,None
    A={x:mat(st,x,ty) for x,ty in (('signal','f8'),('var','f8'),('mask','i8'),('ndith','f8'))}; le=A['signal'][0]
    for x in A: assert (A[x][0]==le).all()
    use=np.flatnonzero((le==531)&st.is_valid().to_numpy(zero_copy_only=False)); full=np.random.default_rng([int(o),int(n),int(g)]).random(len(le))<CTRL; rows=[];ix=[]
    for i in use:
        r=one(*[A[x][2][A[x][1][i]:A[x][1][i]+531] for x in ('signal','var','mask','ndith')],full[i])
        if r is not None: rows.append(r); ix.append(i)
    if not rows: return len(le),len(use),None
    ix=np.array(ix); d=pd.DataFrame(rows,columns=N).astype('f8'); X=d[FE].copy()
    for a in RA: X['r_'+a]=d[a]/d.dq.clip(1)
    d['p']=MODEL.predict_proba(X.replace([np.inf,-np.inf],np.nan))[:,1]; d['ctrl']=full[ix]; q=t.select(['object_id','ra_obj','dec_obj']).take(pa.array(ix)).to_pandas(); d=pd.concat([q,d.astype({c:'f4' for c in N+['p']})],axis=1)
    sc=np.where(np.abs(d.med)>0,np.abs(d.med),1.); hi=(d.p>SPEC).values; cl=lambda y:np.clip(np.nan_to_num(y,nan=0,posinf=0,neginf=0),-6e4,6e4).astype('f2')
    get=lambda x,i:A[x][2][A[x][1][i]:A[x][1][i]+531]
    d['sig']=[cl(get('signal',i)/sc[k]) if hi[k] else None for k,i in enumerate(ix)]; d['err']=[cl(np.sqrt(np.clip(get('var',i),0,None))/sc[k])*((get('ndith',i)>0)&((get('mask',i)&5)==0)) if hi[k] else None for k,i in enumerate(ix)]
    return len(le),len(use),d[(d.p>KEEP)|d.ctrl].reset_index(drop=True)
def part(a):
    try: return _part(a)
    except Exception as e: return a[0],a[1],0,0,0,'part '+type(e).__name__
def _part(a):
    o,n,want=a; L=[];tot=use=0;t0=time.time()
    with threadpool_limits(1):
        for i in range(8):
            try: m=pq.ParquetFile(fs().open_input_file(f'{R}dataset/Norder={o}/Dir={n//10000*10000}/Npix={n}/part0.snappy.parquet')).metadata; break
            except Exception as e: er=e; time.sleep(3+4*i)
        else: return o,n,0,0,0,'meta '+type(er).__name__
        for g in range(m.num_row_groups):
            for i in range(8):
                try: r=group(o,n,g); break
                except OSError as e: er=e; time.sleep(3+4*i)
                except Exception as e: return o,n,tot,use,0,'group '+type(e).__name__
            else: return o,n,tot,use,0,'read '+type(er).__name__
            tot+=r[0]; use+=r[1]
            if r[2] is not None: L.append(r[2])
    d=pd.concat(L,ignore_index=True) if L else pd.DataFrame()
    if len(d): d.to_parquet(f'out/{o}_{n}.pq.t',compression='zstd'); os.rename(f'out/{o}_{n}.pq.t',f'out/{o}_{n}.pq')
    return o,n,tot,use,len(d),'' if tot==want else f'rows {tot} {want}'
if __name__=='__main__':
    k,S=int(sys.argv[1]),int(sys.argv[2]); os.makedirs('out',exist_ok=True); G=pd.read_csv('data/pi_spec.csv').sort_values(['num_rows','Norder','Npix'],ascending=False).reset_index(drop=True); b=np.arange(len(G)); r=b//S; s=np.where(r%2==0,b%S,S-1-b%S); G=G[s==k]
    if len(sys.argv)>3: G=G.tail(int(sys.argv[3]))
    J=[(int(a),int(c),int(q)) for a,c,q in G[['Norder','Npix','num_rows']].values]; t=time.time(); L=[]
    with Pool(4) as p:
        for x in p.imap_unordered(part,J): L.append(x); print(len(L),len(J),round(time.time()-t),x[5],flush=True)
    D=pd.DataFrame(L,columns=['Norder','Npix','rows','used','kept','err']); D.to_csv(f'out/log_{k}.csv',index=False); bad=(D.err!='').sum(); print('done',len(D),'rows',D.rows.sum(),'bad',bad,'sec',round(time.time()-t)); sys.exit(1 if bad else 0)
