import sys; sys.path.insert(0,'.')
import urllib.request,urllib.parse,shutil; from eu import *; from astropy.io import fits; from astropy.wcs import WCS; from scipy import ndimage as nd; from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
CAT='mer_catalogue_wide_survey'; URL='https://nasa-irsa-euclid-dr1.s3.amazonaws.com/dr1/MER/'; PX=.1
NUC=2.5; SMIN=5.; KEEP=(80,30,30); HALF=9; EIN,ERING=1.,(1.5,2.); FAKE_EVERY=4; RCAP=60.; EPERUJY=1.4e4
QMIN,WLO,WHI=.5,.7,1.4
COLS=['object_id','ra','dec','vis_det','flux_segmentation','point_like_prob','spurious_flag','mumax_minus_mag','segmentation_area','position_angle','ellipticity','gaia_id','tileid']
def retry(f,n=6):
    for k in range(n):
        try: return f()
        except Exception as e: err=e; time.sleep(2+2*k)
    raise err
def part(o,n):
    f=f'{ds(CAT)}Norder={o}/Dir={n//10000*10000}/Npix={n}/part0.snappy.parquet'
    def go():
        P=pq.ParquetFile(fs.open_input_file(f),pre_buffer=True); L=[]
        for g in range(P.metadata.num_row_groups):
            t=P.read_row_group(g,columns=COLS).to_pandas(); fl=t.flux_segmentation.values; t['m']=(23.9-2.5*np.log10(np.where(fl>0,fl,np.nan))).astype('f4'); L.append(t[(t.spurious_flag==0)&(t.vis_det==1)&(t.m<25)])
        t=pd.concat(L,ignore_index=True); t['q']=np.clip(1-t.ellipticity,.15,1); t['R']=np.sqrt(t.segmentation_area/np.pi/t.q)*PX
        star=(t.gaia_id.notna()&(t.gaia_id>0)&(t.mumax_minus_mag<-1.5))|(t.point_like_prob.fillna(0)>.5); t['host']=(t.m<21)&(t.R>1)&~star; t['tileid']=t.tileid.astype('int64')
        return t[['object_id','ra','dec','m','q','R','position_angle','host','tileid']]
    return retry(go)
def fetch(key,dst,size=None,n=8):
    u=URL+urllib.parse.quote(key)
    if size is None: size=int(retry(lambda:urllib.request.urlopen(urllib.request.Request(u,method='HEAD'),timeout=60)).headers['Content-Length'])
    with open(dst,'wb') as f: f.truncate(size)
    e=np.linspace(0,size,n*4+1).astype(int)
    def g(i):
        def go():
            with urllib.request.urlopen(urllib.request.Request(u,headers={'Range':f'bytes={e[i]}-{e[i+1]-1}'}),timeout=120) as r: b=r.read()
            if len(b)!=e[i+1]-e[i]: raise IOError('short')
            with open(dst,'r+b') as f: f.seek(e[i]); f.write(b)
        retry(go)
    with ThreadPoolExecutor(n) as p: list(p.map(g,range(n*4)))
def psfs(fn):
    h=fits.open(fn); I=h[1].data.astype('f4'); t=h[2].data; s=h[1].header['STMPSIZE']//2; c=s-HALF
    X=np.rint(np.c_[t['x_center'],t['y_center']]).astype(int)-1; P=np.stack([I[y-s:y+s+1,x-s:x+s+1] for x,y in X]) ; ok=np.isfinite(P).all((1,2))&(P.sum((1,2))>0); P=P[ok]
    P=P/P.sum((1,2))[:,None,None]; P=P[:,c:2*s+1-c,c:2*s+1-c]; return np.c_[t['x'],t['y']][ok]-1,P,np.asarray(t['FWHM'])[ok]
yy,xx=np.mgrid[-HALF:HALF+1,-HALF:HALF+1]; rr=np.hypot(xx,yy); DISC=rr<=HALF
def kern(P):
    B=np.stack([np.ones_like(rr),xx,yy,xx*xx,yy*yy,xx*yy])[:,DISC]; w=P[DISC]; c=np.linalg.lstsq(B.T,w,rcond=None)[0]; k=np.zeros_like(P); k[DISC]=w-c@B; return k/(k*P).sum()
def shift(P,dx,dy): return nd.shift(P,(dy,dx),order=3,mode='constant')
def model(im,ea,mask,pa_ang):
    e=np.concatenate([np.arange(0,8,1.),np.geomspace(8,max(ea.max()+1,9),int(np.log(max(ea.max()+1,9)/8)/.09)+2)]); b=np.digitize(ea,e)-1; n=len(e)-1; v=np.where(mask,np.nan,im); o=np.argsort(b,axis=None,kind='stable'); bs=b.ravel()[o]; vs=v.ravel()[o]; ps=pa_ang.ravel()[o]; ix=np.searchsorted(bs,np.arange(n+1)); med=np.full(n,np.nan); C=np.zeros((n,4))
    for i in range(n):
        z=vs[ix[i]:ix[i+1]]; g=np.isfinite(z)
        if g.sum()<1: continue
        z=z[g]; p=ps[ix[i]:ix[i+1]][g]; med[i]=np.median(z)
        if len(z)>=40:
            y=z-med[i]; s=1.4826*np.median(abs(y-np.median(y)))+1e-12; k=abs(y)<2.5*s
            if k.sum()>=30: A=np.c_[np.cos(p),np.sin(p),np.cos(2*p),np.sin(2*p)][k]; C[i]=np.linalg.solve(A.T@A+1e-3*np.eye(4)*len(A),A.T@y[k])
    g=np.isfinite(med)
    if g.sum()<2: return np.zeros_like(im)
    c=.5*(e[1:]+e[:-1]); c[0]=0; f=lambda y:np.interp(ea,c[g],y[g]); return f(med)+f(C[:,0])*np.cos(pa_ang)+f(C[:,1])*np.sin(pa_ang)+f(C[:,2])*np.cos(2*pa_ang)+f(C[:,3])*np.sin(2*pa_ang)
def find(im,ea,ang,mask,bad,r0,R,K,Kw,P):
    res=im-model(im,ea,mask,ang); res[bad]=0; F=nd.convolve(res,K[::-1,::-1],mode='constant'); W=nd.convolve(res,Kw[::-1,::-1],mode='constant')
    ok=~bad&~mask; ed=np.unique(np.concatenate([[0,6],np.geomspace(6,max(ea.max()+1,7),10)[1:]])); c,s=[],[]
    for a,b in zip(ed[:-1],ed[1:]):
        z=F[(ea>=a)&(ea<b)&ok]
        if len(z)>=50: c.append(.5*(a+b)); s.append(1.4826*np.median(abs(z-np.median(z))))
    if not c: return None
    s=np.array(s); s=np.maximum(s,np.min(s[-3:])); S=F/np.interp(ea,c,s); e=ea/R; k=(S==nd.maximum_filter(S,5))&(S>SMIN)&~bad&(r0>NUC)&(e<ERING[1]); y,x=np.nonzero(k)
    H,Wd=im.shape; g=(x>=HALF)&(y>=HALF)&(x<Wd-HALF)&(y<H-HALF); y,x=y[g],x[g]; o=[]
    for Y,X in zip(y,x):
        f=F[Y-1:Y+2,X-1:X+2]; dn=lambda a,b,c_:np.clip(.5*(a-c_)/(a-2*b+c_-1e-30),-.6,.6); dx,dy=dn(f[1,0],f[1,1],f[1,2]),dn(f[0,1],f[1,1],f[2,1])
        p=shift(P,dx,dy)[DISC]; d=res[Y-HALF:Y+HALF+1,X-HALF:X+HALF+1][DISC]; A=np.c_[p,np.ones(p.size),xx[DISC],yy[DISC]]; core=rr[DISC]<5; a=np.linalg.lstsq(A[core],d[core],rcond=None)[0]; q=1-((d-A@a)[core]**2).sum()/max(((d[core]-d[core].mean())**2).sum(),1e-30)
        o.append((X+dx,Y+dy,F[Y,X],S[Y,X],a[0],q,W[Y,X]/F[Y,X],e[Y,X]))
    return np.array(o).reshape(-1,8)
G={}
def host(i):
    h=G['H'][i]; oid,X,Y,m,q,R,th=h; Rp=R/PX; half=min(int(min(2.1*Rp,max(1.3*Rp,RCAP/PX))+HALF+6),1800); im=G['im']; ny,nx=im.shape; xi,yi=int(round(X)),int(round(Y)); x0,x1,y0,y1=max(xi-half,0),min(xi+half+1,nx),max(yi-half,0),min(yi+half+1,ny)
    if x1-x0<25 or y1-y0<25: return i,0,None,None
    v=np.asarray(im[y0:y1,x0:x1],'f8')*G['zp']; bad=~np.isfinite(v)|(v==0); 
    if bad.mean()>.5: return i,1,None,None
    v[bad]=0; cx,cy=X-x0,Y-y0; ys,xs=np.indices(v.shape)
    s_,c_=np.sin(th),np.cos(th); cx0,cy0=cx,cy
    def geom(v):
        cx,cy=cx0,cy0; sm=nd.gaussian_filter(v,1.); lim=max(3.,.05*Rp); w=np.where(np.hypot(xs-cx,ys-cy)<=lim,sm,-np.inf); Yp,Xp=np.unravel_index(np.argmax(w),w.shape); sl=np.s_[max(Yp-2,0):Yp+3,max(Xp-2,0):Xp+3]; box=sm[sl]; wt=np.clip(box-box.min(),0,None)
        if wt.sum()>0: cx,cy=(wt*xs[sl]).sum()/wt.sum(),(wt*ys[sl]).sum()/wt.sum()
        dE,dN=-(xs-cx),ys-cy; u=dE*s_+dN*c_; w=dE*c_-dN*s_; return cx,cy,np.hypot(u,w/q),np.arctan2(w/q,u),np.hypot(xs-cx,ys-cy)
    def outer(v,cx,cy,ea):
        t=(ea>.45*Rp)&(ea<.55*Rp)&~mask; lv=np.median(v[t]) if t.sum()>5 else np.nan; ox=oy=0.
        if not (np.isfinite(lv) and lv>0): return np.nan,np.nan
        f1=np.where(~mask,np.clip(v,0,lv),lv)
        for _ in range(4):
            dE2,dN2=-(xs-cx-ox),ys-cy-oy; f2=f1*(np.hypot(dE2*s_+dN2*c_,(dE2*c_-dN2*s_)/q)<.8*Rp); S=f2.sum(); ox,oy=2*(f2*(xs-cx)).sum()/S-ox,2*(f2*(ys-cy)).sum()/S-oy
            if not np.hypot(ox,oy)<=Rp: return np.nan,np.nan
        return -ox*PX,oy*PX
    cx,cy,ea,ang,r0=geom(v)
    mask=bad.copy(); N=G['N']; near=G['T'].query_ball_point((X,Y),1.5*half+30/PX)
    for j in near:
        if N[j,0]==oid: continue
        a,b,mm,qq,rp,t2=N[j,1:7]; a-=x0; b-=y0
        if a<-rp or b<-rp or a>v.shape[1]+rp or b>v.shape[0]+rp: continue
        rad=max(rp,4.); xa,xb,ya,yb=int(max(a-rad-1,0)),int(max(min(a+rad+2,v.shape[1]),0)),int(max(b-rad-1,0)),int(max(min(b+rad+2,v.shape[0]),0)); e_,n_=-(xs[ya:yb,xa:xb]-a),ys[ya:yb,xa:xb]-b; mask[ya:yb,xa:xb]|=np.hypot(e_*np.sin(t2)+n_*np.cos(t2),(e_*np.cos(t2)-n_*np.sin(t2))/qq)<rad
    k=np.argpartition(((G['PXY']-(X,Y))**2).sum(1),5)[:5]; P=np.median(G['P'][k],0); P=P/P[DISC].sum()*np.median(G['P'][k][:,DISC].sum(1)); K=kern(P); Kw=kern(nd.gaussian_filter(P,1.)); Kw=Kw/(Kw*P).sum()
    D=find(v,ea,ang,mask,bad,r0,Rp,K,Kw,P)
    if D is None: return i,2,None,None
    D=D[(D[:,5]>QMIN)&(D[:,6]>WLO)&(D[:,6]<WHI)]; zn=np.digitize(D[:,7],(EIN,ERING[0])); n1,n2=int((zn==0).sum()),int((zn==2).sum()); D=np.concatenate([D[zn==a][np.argsort(-D[zn==a][:,3])][:KEEP[a]] for a in range(3)])
    out=[]
    for d in D:
        px,py=d[0]+x0,d[1]+y0; dj,j=G['T'].query((px,py)); own=np.hypot(d[0]-cx,d[1]-cy); c=N[j]; ins=mask[int(round(d[1])),int(round(d[0]))]; out.append((i,px,py,*d[2:],own*PX,n1,n2,(c[0] if c[0]!=oid else -1),dj*PX,c[3],ins))
    fk=None
    if i%FAKE_EVERY==0:
        g=np.random.default_rng(int(G['ID'][int(oid)])%(2**63)); rE=np.sqrt(g.uniform()); t=g.uniform(0,2*np.pi); fu,fw=rE*Rp*np.cos(t),rE*Rp*np.sin(t)*q; fE,fN=fu*s_+fw*c_,fu*c_-fw*s_; fx,fy=cx-fE,cy+fN; mg=g.uniform(20.5,25.5); fl=10**(.4*(23.9-mg)); ix,iy=int(round(fx)),int(round(fy))
        if HALF<=ix<v.shape[1]-HALF and HALF<=iy<v.shape[0]-HALF:
            z=v.copy(); a=fl*np.clip(shift(P,fx-ix,fy-iy),0,None); a=a+np.sqrt(a/EPERUJY)*g.normal(size=a.shape); z[iy-HALF:iy+HALF+1,ix-HALF:ix+HALF+1]+=a; gx,gy,ea_,an_,r0_=geom(z); Z=find(z,ea_,an_,mask,bad,r0_,Rp,K,Kw,P); fE_,fN_=outer(z,gx,gy,ea_); hit=np.full(8,np.nan)
            if Z is not None and len(Z):
                dd=np.hypot(Z[:,0]-fx,Z[:,1]-fy); j=dd.argmin()
                if dd[j]<1.5: hit=Z[j]
            old=len(D) and np.hypot(D[:,0]-fx,D[:,1]-fy).min()<3; fk=(i,rE,np.hypot(fx-cx,fy-cy)*PX,mg,*hit[2:7],bool(old),bool(mask[iy,ix]),np.hypot(gx-fx,gy-fy)*PX,fE_,fN_)
    oE,oN=outer(v,cx,cy,ea)
    ic,jc=int(round(cy)),int(round(cx)); d=v[max(ic-HALF,0):ic+HALF+1,max(jc-HALF,0):jc+HALF+1]; pf=pq_=np.nan
    if d.shape==P.shape:
        p=shift(P,cx-jc,cy-ic)[DISC]; core=rr[DISC]<4; A=np.c_[p,np.ones(p.size),xx[DISC],yy[DISC]][core]; dd=d[DISC][core]; a=np.linalg.lstsq(A,dd,rcond=None)[0]; pf=a[0]; pq_=1-((dd-A@a)**2).sum()/max(((dd-dd.mean())**2).sum(),1e-30)
    hrow=(i,cx+x0,cy+y0,oE,oN,pf,pq_,mask[(ea<Rp)].mean(),n1,n2,int(((ea<EIN*Rp)&(r0>NUC)&~mask).sum()),int(((ea>ERING[0]*Rp)&(ea<ERING[1]*Rp)&~mask).sum()))
    return i,3,out,fk,hrow
def chunk(a):
    r=[]
    for i in range(*a):
        try: r.append(host(i))
        except Exception as e: r.append((i,-1,repr(e)[:120],None))
    return r
def tile(t,row,parts,cache,work,out,nproc=4):
    t0=time.time(); f1,f2=f'{work}/v{t}.fits',f'{work}/p{t}.fits'; C=pd.concat([cache(o,n) for o,n in parts],ignore_index=True)
    with fits.open(f1,memmap=True) as hd: h=hd[0].header; off=hd[0]._data_offset
    im=np.memmap(f1,'>f4','r',off,(h['NAXIS2'],h['NAXIS1'])); w=WCS(h); s=np.cos(np.radians(h['CRVAL2'])); k=(abs(C.dec-h['CRVAL2'])<.35)&(abs((C.ra-h['CRVAL1']+180)%360-180)*max(s,.02)<.35); C=C[k].reset_index(drop=True); X,Y=w.all_world2pix(C.ra.values,C.dec.values,0); th=np.radians(C.position_angle.values)
    G['N']=np.c_[C.object_id.values.astype('f8')*0+np.arange(len(C)),X,Y,C.m.values,C.q.values,C.R.values/PX,th]; G['ID']=C.object_id.values; G['T']=cKDTree(np.c_[X,Y]); hi=np.nonzero(C.host.values&(C.tileid.values==t))[0]; hi=hi[np.argsort(-C.R.values[hi])]; G['H']=[(j,X[j],Y[j],C.m.values[j],C.q.values[j],C.R.values[j],th[j]) for j in hi]; G['im']=im; G['zp']=10**(.4*(23.9-h['MAGZERO'])); G['PXY'],G['P'],fw=psfs(f2)
    n=len(hi); B=[(a,min(a+16,n)) for a in range(0,n,16)]
    if nproc>1:
        import multiprocessing as mp
        with ProcessPoolExecutor(nproc,mp_context=mp.get_context('fork')) as p: R=[x for c in p.map(chunk,B) for x in c]
    else: R=[x for b in B for x in chunk(b)]
    st=np.bincount([x[1]+1 for x in R],minlength=5); L=[r for x in R if x[1]==3 for r in x[2]]; Fk=[x[3] for x in R if x[1]==3 and x[3] is not None]; HR=pd.DataFrame([x[4] for x in R if x[1]==3],columns=['i','nx','ny','offE','offN','npsf','nq','fmask','nin','nout','ain','aout']); ids=C.object_id.values
    D=pd.DataFrame(L,columns=['i','x','y','f','snr','fpsf','r2','wid','e','d','nin','nout','cj','cd','cm','inmask']); j=hi[D.i.values.astype(int)] if n else []; ra,de=w.all_pix2world(D.x.values,D.y.values,0) if len(D) else ([],[]); D.insert(0,'ra',ra); D.insert(1,'dec',de); D['host_id']=ids[j]; D['cat_id']=np.where((D.cj>=0)&(D.cd<.5),ids[D.cj.values.astype(int)],0) if len(D) else 0
    for c in ('m','R','q','ra','dec'): D['h_'+c]=C[c].values[j]
    D['mag']=23.9-2.5*np.log10(D.fpsf.clip(lower=1e-9)); D=D.drop(columns=['i','x','y','cj','f','nin','nout','h_m','h_R','h_q','h_ra','h_dec'])
    for c in D.columns: 
        if D[c].dtype=='f8' and c not in('ra','dec','h_ra','h_dec'): D[c]=D[c].astype('f4')
    Fk=pd.DataFrame(Fk,columns=['i','e','d','mag','f','snr','fpsf','r2','wid','old','inmask','dnuc','offE','offN']); j=hi[Fk.i.values.astype(int)] if len(Fk) else []
    for c in ('m','R','q'): Fk['h_'+c]=C[c].values[j]
    j=hi[HR.i.values.astype(int)] if len(HR) else []; HR.insert(0,'host_id',ids[j]); HR=HR.astype({c:'f4' for c in HR.columns if c not in('host_id',)}).drop(columns='i')
    for c in ('m','R','q'): HR[c]=C[c].values[j]
    HR.to_parquet(f'{out}/{t}_h.pq',compression='zstd')
    Fk['tile']=t; D.to_parquet(f'{out}/{t}.pq',compression='zstd'); Fk.drop(columns='i').to_parquet(f'{out}/{t}_fk.pq',compression='zstd'); np.save(f'{out}/{t}_n.npy',np.r_[t,n,st,len(D),len(Fk)]); bad=[x[2] for x in R if x[1]==-1][:1]; return n,st.tolist(),len(D),round(time.time()-t0,1),bad
def main():
    s,N=int(sys.argv[1]),int(sys.argv[2]); T=pd.read_csv('data/tiles.csv').sort_values('tileid').reset_index(drop=True); M=pd.read_csv('data/tile_part.csv'); PT={k:list(zip(g.Norder,g.Npix)) for k,g in M.groupby('tileid')}
    if len(sys.argv)>3 and sys.argv[3]!='all': T=T[T.tileid.isin([int(x) for x in sys.argv[3].split(',')])]
    else: c=T.n.cumsum()+400*np.arange(len(T)); T=T[(c*N//(c.iloc[-1]+1))==s]
    T=list(T.itertuples()); os.makedirs('out',exist_ok=True); work='work'; os.makedirs(work,exist_ok=True); from functools import lru_cache; cache=lru_cache(8)(part); t0=time.time(); left=[]
    def get(r):
        try: fetch(r.vis,f'{work}/v{r.tileid}.fits',int(r.size)); fetch(r.psf,f'{work}/p{r.tileid}.fits',n=2); return True
        except Exception as e: print('BAD',r.tileid,type(e).__name__,flush=True); return False
    for again in (0,1):
        if again: T=[r for r in T if r.tileid in left]; left=[]; time.sleep(60 if T else 0)
        with ThreadPoolExecutor(1) as ex:
            nx=ex.submit(get,T[0]) if T else None
            for i,r in enumerate(T):
                ok=nx.result(); nx=ex.submit(get,T[i+1]) if i+1<len(T) else None
                try:
                    if not ok: raise IOError('download')
                    a=tile(r.tileid,r,PT[r.tileid],cache,work,'out'); print(i+1,len(T),*a[:4],round(time.time()-t0),flush=True)
                    if a[1][0]>0.01*max(a[0],100): raise RuntimeError('host failures')
                except Exception as e: left.append(r.tileid); print('FAIL',r.tileid,type(e).__name__,flush=True)
                for f in (f'{work}/v{r.tileid}.fits',f'{work}/p{r.tileid}.fits'):
                    if os.path.exists(f): os.remove(f)
    print('DONE' if not left else f'MISSING {left}'); sys.exit(bool(left))
if __name__=='__main__': main()
