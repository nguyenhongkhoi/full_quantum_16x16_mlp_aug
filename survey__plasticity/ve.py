# Ve lai cac phep do cua Chen & Zhang (arXiv:2511.17228v2) tu run cua minh. Chay: python ve.py
import os, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
os.chdir(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({'font.family':'Segoe UI','font.size':11,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#c3c2b7','text.color':'#0b0b0b','axes.labelcolor':'#52514e','xtick.color':'#52514e','ytick.color':'#52514e'})
G=[('vqc','adam','Mạch SU(4) + head','#2a78d6','o'),('free','adam','Mạch cổng tự do + head','#eb6834','s'),('mlp','adam','MLP','#1baf7a','^'),('resnet','sgd','ResNet-32 (SGD)','#eda100','D')]
def fig(name,title,yl,curves,xs,log=False,ylim=None,ncol=2):
    f,a=plt.subplots(figsize=(9.4,5.5))
    for x,y,l,c,m,ls in curves: a.plot(x,y,color=c,marker=m,ls=ls,lw=2,ms=8,mec=c if ls=='--' else 'white',mfc='white' if ls=='--' else c,mew=1.5,label=l)
    if log: a.set_yscale('log')
    if ylim: a.set_ylim(*ylim)
    a.set_xticks(xs); a.set_xlabel('Task số'); a.set_ylabel(yl); a.set_title(title,fontsize=12.5,pad=12)
    a.grid(axis='y',color='#e1e0d9',lw=.8); a.set_axisbelow(True); a.tick_params(length=0)
    a.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncol=ncol,frameon=False)
    for e in('png','pdf'): f.savefig(f'{name}.{e}',dpi=170,bbox_inches='tight',facecolor='white')
    plt.close(f)
    print(name); [print('  ',l,np.round(np.asarray(y,float),2)) for _,y,l,*_ in curves]
R=pd.read_csv('du_lieu/runs.csv'); F=pd.read_csv('du_lieu/fisher_summary.csv'); X=range(1,6)
R=R[(R.memory_per_class==0)&(R.arm=='cont')]; F=F[(F.memory_per_class==0)&(F.arm=='cont')&(F.probe=='task0')&(F.when=='after')].sort_values('task')
sub='Fashion-MNIST 5 task × 2 lớp, không ảnh cũ, TB 3 seed'
def fs(col): return [(X,F[(F.model==m)&(F.optimizer==o)][col].values/F[(F.model==m)&(F.optimizer==o)][col].values[0],l,c,k,'-') for m,o,l,c,k in G]
fig('1_accuracy_task_moi','Accuracy task mới, đo ngay sau khi học (như Hình 1b của bài)\n'+sub,'Accuracy test (%)',[(X,[R[(R.model==m)&(R.optimizer==o)][f'new_acc_t{t}'].mean() for t in range(5)],l,c,k,'-') for m,o,l,c,k in G],X,ylim=(0,102))
fig('2_chuan_trong_so_mach','Chuẩn trọng số phần thân (mạch / lớp ẩn), chia cho giá trị sau task 1 (như Hình 1e)\n'+sub,'‖θ‖ thân, tương đối',fs('weight_l2_backbone'),X)
fig('3_chuan_trong_so_head','Chuẩn trọng số head tuyến tính, chia cho giá trị sau task 1 (bài chưa đo riêng)\n'+sub,'‖θ‖ head, tương đối',fs('weight_l2_head'),X)
fig('4_chuan_gradient','Chuẩn gradient trên 64 ảnh cố định của task 1, chia cho giá trị sau task 1 (như Hình 1d)\n'+sub,'Chuẩn gradient tương đối (thang log)',fs('grad_l2_all'),X,log=True)
fig('5_fisher','Vết Fisher trên 64 ảnh cố định của task 1, chia cho giá trị sau task 1 (như Hình 2c)\n'+sub,'Tr(FIM) tương đối (thang log)',fs('fisher_tr_all'),X,log=True)
N=pd.read_csv('du_lieu/norm_s1_cnn.csv'); N=N[~N.tensor.str.contains('running_')]
N['part']=np.where(N.tensor.str.startswith(('projections','head')),'head','body')
W=np.sqrt(N.groupby(['model','part','task']).sq_norm.sum()); cs=[];ac=[]
for m,l,c,k in [('s1','S1 (9.389 tham số)','#2a78d6','o'),('cnn','CNN (9.378 tham số)','#eb6834','s')]:
    for p,pl,ls in [('body','thân','-'),('head','head','--')]:
        w=W[m][p]; cs.append((w.index,w.values/w.values[0],f'{l}: {pl}',c,k,ls))
    A=pd.read_csv(f'du_lieu/matrix_{m}.csv'); d=A[A.after_task==A.angle_task]; ac.append((d.after_task,100*d.val_acc,l,c,k,'-'))
s2=f'Fashion-MNIST xoay, 1.500 ảnh mới mỗi task, không ảnh cũ, 1 seed; S1 đang chạy, mới tới task {W["s1"]["body"].index.max()}'
fig('6_s1_cnn_accuracy_task_moi','S1 và CNN: accuracy task mới, đo ngay sau khi học\n'+s2,'Accuracy (%), 1.000 ảnh giữ riêng',ac,range(1,22),ylim=(60,95))
fig('7_s1_cnn_chuan_trong_so','S1 và CNN: chuẩn trọng số, chia cho giá trị ở checkpoint task 1\n'+s2,'‖θ‖ tương đối',cs,range(1,22))
