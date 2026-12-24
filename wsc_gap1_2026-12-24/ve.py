import csv,numpy as np,collections as C
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.family':'Segoe UI','font.size':10,'text.color':'#191919','axes.labelcolor':'#666666','xtick.color':'#666666','ytick.color':'#666666','axes.edgecolor':'#c2c2c2','axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e7e7e7','grid.linewidth':.8,'axes.axisbelow':True,'axes.titlesize':10.5,'axes.titlelocation':'left','legend.frameon':False})
BL,OR='#257de0','#f47230'
S=[('resnet','sgd'),('vqc','sgd'),('vqc','adam'),('free','adam'),('mlp','sgd'),('mlp','adam')]
N={'resnet':'ResNet-32','vqc':'VQC SU(4)','free':'Free 4x4','mlp':'MLP'}
nm=lambda k:f'{N[k[0]]}, {k[1]}'
pg=list(csv.DictReader(open('A/pg_summary.csv'))); G={(r['model'],r['optimizer'],r['memory_per_class']):r for r in pg}
z=np.load('A/matrices.npz')
M=lambda k,m,a:np.stack([z[f'{k[0]}_{k[1]}_{m}_{s}_{a}'] for s in range(3)])
def save(f,n): f.savefig('fig/'+n,dpi=170,bbox_inches='tight',facecolor='white'); plt.close(f)
f,ax=plt.subplots(1,2,figsize=(10,3.8),sharey=True,sharex=True)
for a,m in zip(ax,('0','300')):
    for i,k in enumerate(S):
        r=G[k+(m,)]; mu,lo,hi=[float(r[c]) for c in ('pg_late_mean','pg_late_ci_low','pg_late_ci_high')]
        clip=hi>12
        a.plot([max(lo,-6),min(hi,12)],[i,i],color=BL,lw=2,solid_capstyle='round'); a.plot(mu,i,'o',color=BL,ms=8,mec='white',mew=1.5)
        a.text(12.4,i,f'{mu:+.2f}'+(f'\nCI [{lo:.0f}; {hi:.0f}]' if clip else ''),va='center',fontsize=9)
    a.axvline(0,color='#c2c2c2',lw=1); a.axvline(3,color='#666666',lw=1.2); a.text(3.15,-.72,'ngưỡng 3',fontsize=8.5,color='#666666')
    a.set_title('Không ảnh cũ' if m=='0' else '300 ảnh mỗi lớp cũ',pad=14); a.set_xlim(-6,12); a.set_xlabel('PG trung bình task 2–4 (điểm %)'); a.grid(axis='y',visible=False)
ax[0].set_yticks(range(6),[nm(k) for k in S]); ax[0].set_ylim(5.6,-.6); f.subplots_adjust(wspace=.3)
f.suptitle('PG = accuracy task mới của mạng khởi tạo lại trừ mạng train tiếp (3 seed, CI 95%)',x=.125,y=1.06,ha='left',fontsize=12); save(f,'1_pg.png')
f,ax=plt.subplots(2,6,figsize=(14,4.8),sharex=True,sharey='row')
for i,m in enumerate(('0','300')):
    for a,k in zip(ax[i],S):
        for arm,c,l in (('cont',BL,'train tiếp'),('reinit',OR,'khởi tạo lại')):
            d=np.array([np.diag(x) for x in M(k,m,arm)]); a.plot(d.mean(0),color=c,lw=2,marker='o',ms=5,label=l,ls='-' if arm=='cont' else (0,(4,2)))
            for s in d: a.plot(s,'o',ms=2.5,color=c,alpha=.45)
        if i==0: a.set_title(nm(k))
        else: a.set_xlabel('task'); a.set_xticks(range(5))
    ax[i,0].set_ylabel(('Không ảnh cũ' if m=='0' else '300 ảnh/lớp')+'\na(t,t) test %')
h,l=ax[0,0].get_legend_handles_labels(); f.legend(h,l,loc='upper right',ncol=2,bbox_to_anchor=(.9,1.02)); f.suptitle('Accuracy task mới a(t,t): đường = TB 3 seed, chấm nhỏ = từng seed',x=.125,y=1,ha='left',fontsize=12); save(f,'2_task_moi.png')
cm=LinearSegmentedColormap.from_list('b',['#f4f9ff','#cce3fd','#84b9f3','#338ced','#1b64be','#0e3d7e'])
f,ax=plt.subplots(1,6,figsize=(15,3))
for a,k in zip(ax,S):
    x=M(k,'300','cont').mean(0); im=a.imshow(x,vmin=0,vmax=100,cmap=cm); a.grid(False); a.set_title(nm(k)); a.set_xticks(range(5)); a.set_yticks(range(5)); a.set_xlabel('test trên task j')
    for i in range(5):
        for j in range(i+1): a.text(j,i,f'{x[i,j]:.0f}',ha='center',va='center',fontsize=9,color='white' if x[i,j]>55 else '#191919')
ax[0].set_ylabel('sau khi học task i'); f.colorbar(im,ax=ax,shrink=.75,pad=.01,label='test %')
f.suptitle('a(i,j) nhánh train tiếp, 300 ảnh mỗi lớp cũ (TB 3 seed)',x=.125,y=1.02,ha='left',fontsize=12); save(f,'3_heatmap_m300.png')
F={(r['model'],r['optimizer'],r['memory_per_class'],r['arm'],int(r['task'])):r for r in csv.DictReader(open('A/fisher_summary.csv')) if r['probe']=='cur' and r['when']=='after'}
f,ax=plt.subplots(4,6,figsize=(14,8.6),sharex=True)
for i,(c,t) in enumerate((('weight_l2_backbone','‖θ‖ mạch'),('weight_l2_head','‖θ‖ head'),('fisher_tr_backbone','Tr(F) mạch'),('fisher_tr_head','Tr(F) head'))):
    for a,k in zip(ax[i],S):
        for arm,co,l in (('cont',BL,'train tiếp'),('reinit',OR,'khởi tạo lại')):
            a.plot([float(F[k+('300',arm,t2)][c+'_rel']) for t2 in range(5)],color=co,lw=2,marker='o',ms=4,label=l,ls='-' if arm=='cont' else (0,(4,2)))
        if i==0:a.set_title(nm(k))
        if i<2:a.set_ylim(bottom=0)
        else:
            from matplotlib.ticker import LogLocator,FuncFormatter,NullFormatter
            a.set_yscale('log');a.yaxis.set_major_locator(LogLocator(subs=(1,2,5)));a.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'));a.yaxis.set_minor_formatter(NullFormatter())
        if i==3:a.set_xlabel('task');a.set_xticks(range(5))
    ax[i,0].set_ylabel(t+' (so với task 0)')
f.subplots_adjust(wspace=.35); h,l=ax[0,0].get_legend_handles_labels(); f.legend(h,l,loc='upper right',ncol=2,bbox_to_anchor=(.9,.96)); f.suptitle('Chuẩn trọng số và vết Fisher sau mỗi task, 300 ảnh mỗi lớp cũ (TB 3 seed)',x=.125,y=.945,ha='left',fontsize=12); save(f,'4_trong_so_fisher_m300.png')
d=C.defaultdict(list)
for r in csv.DictReader(open('B/summary_dormant.csv')):
    if r['when']=='after': d[(r['run'],int(r['task']))].append((int(r['channels']),float(r['dormant_tau0.1'])))
f,a=plt.subplots(figsize=(6,3.6))
for run,c,l in (('run1',BL,'không ảnh cũ'),('run2',OR,'300 ảnh mỗi lớp cũ')):
    y=[100*sum(n*v for n,v in d[(run,t)])/sum(n for n,_ in d[(run,t)]) for t in range(5)]; print(run,y)
    a.plot(y,color=c,lw=2,marker='o',ms=7,mec='white'); a.text(4.1,y[-1],f'{l}: {y[-1]:.1f}%'.replace('.',','),va='center')
a.set_xticks(range(5)); a.set_xlim(-.1,5.7); a.set_ylim(0,17); a.set_xlabel('sau task'); a.set_ylabel('% kênh dormant (τ = 0,1)'); a.set_title('ResNet-32: kênh dormant tăng khi không có ảnh cũ (1 seed)',fontsize=12); save(f,'5_dormant_resnet.png')
