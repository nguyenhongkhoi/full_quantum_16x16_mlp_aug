import sys,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Segoe UI','font.size':10.5,'text.color':'#191919','axes.labelcolor':'#666666','xtick.color':'#666666','ytick.color':'#666666','axes.edgecolor':'#c2c2c2','axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e7e7e7','axes.axisbelow':True,'axes.titlelocation':'left','axes.titlesize':11.5,'legend.frameon':False})
z=np.load(sys.argv[1])
# mau theo model, net theo optimizer
S=[('resnet','sgd','ResNet-32, sgd','#257de0','-','o'),('vqc','adam','VQC SU(4), adam','#f47230','-','s'),('vqc','sgd','VQC SU(4), sgd','#f47230',(0,(4,2)),'s'),('free','adam','Cổng tự do, adam','#00b894','-','^'),('mlp','adam','MLP, adam','#6a4ce2','-','D'),('mlp','sgd','MLP, sgd','#6a4ce2',(0,(4,2)),'D')]
M=lambda m,o,mem:np.stack([z[f'{m}_{o}_{mem}_{s}_cont'] for s in range(3)])
def line(a,x,y,s,**k): a.plot(x,y,color=s[3],ls=s[4],marker=s[5],lw=2,ms=6,mec='white',mew=.8,label=s[2],**k)
def fin(f,axs,n,t,top):
    h,l=axs[0].get_legend_handles_labels(); f.suptitle(t,x=.06,y=top+.085,ha='left',fontsize=13); f.legend(h,l,loc='upper left',bbox_to_anchor=(.05,top+.045),ncol=6,handlelength=4,columnspacing=1.2,fontsize=10)
    f.savefig('fig/'+n,dpi=170,bbox_inches='tight',facecolor='white'); plt.close(f)
f,ax=plt.subplots(1,2,figsize=(13,5),sharey=True); f.subplots_adjust(left=.06,right=.98,top=.80,wspace=.06)
for a,mem,t in zip(ax,('0','300'),('Không ảnh cũ','300 ảnh mỗi lớp cũ')):
    for s in S:
        d=np.array([np.diag(x) for x in M(s[0],s[1],mem)]); line(a,range(5),d.mean(0),s)
    a.set_title(t); a.set_xticks(range(5)); a.set_xlabel('task vừa học (t)')
ax[0].set_ylabel('test % trên task vừa học, a(t,t)')
fin(f,ax,'6_task_moi_chung_model.png','Accuracy trên task vừa học, mạng train tiếp (TB 3 seed)',.88)
f,ax=plt.subplots(2,3,figsize=(13,7.6),sharex=True,sharey=True); f.subplots_adjust(left=.06,right=.98,top=.86,wspace=.06,hspace=.2); ax=ax.ravel()
for j in range(6):
    for s in S:
        d=M(s[0],s[1],'300').mean(0)
        if j<5: line(ax[j],range(j,5),d[j:,j],s)
        else: line(ax[j],range(5),[d[i,:i+1].mean() for i in range(5)],s)
    ax[j].set_title(f'Task {j}' if j<5 else 'Trung bình các task đã học'); ax[j].set_xticks(range(5)); ax[j].set_ylim(0,102)
    if j>2: ax[j].set_xlabel('sau khi học xong task')
    if j%3==0: ax[j].set_ylabel('test %')
fin(f,ax,'7_tung_task_chung_model_m300.png','Accuracy của từng task theo thời gian, 300 ảnh mỗi lớp cũ (TB 3 seed)',.9)
