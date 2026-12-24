import csv, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
A=np.full((22,22),np.nan)
for r in csv.DictReader(open('matrix_cnn.csv',encoding='utf-8-sig')): A[int(r['after_task']),int(r['angle_task'])]=100*float(r['val_acc'])
ang=[0,98.79,128.73,108.5,98.08,76.26,116.26,78.77,160.52,173.46,69.02,142.51,95.2,102.25,166.61,12.79,15.68,3.64,149.87,140.07,156.6]
x=np.arange(1,22); new=np.array([A[t,t] for t in x]); avg=np.array([np.nanmean(A[t,1:t+1]) for t in x]); fin=A[21,1:]
assert not np.isnan(new).any() and not np.isnan(fin).any()
plt.rcParams.update({'font.family':'Segoe UI','font.size':11,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#c3c2b7','text.color':'#0b0b0b','axes.labelcolor':'#52514e','xtick.color':'#52514e','ytick.color':'#52514e'})
f,a=plt.subplots(figsize=(11,5.8))
for y,c,m,ls,l in [(new,'#2a78d6','o','-','Task đó, đo ngay sau khi học xong'),(avg,'#eb6834','s','-','Trung bình các task đã học tới lúc đó'),(fin,'#1baf7a','^','--','Task đó, đo sau khi học hết 21 task')]:
    a.plot(x,y,color=c,marker=m,ls=ls,lw=2,ms=8,mec='white',mew=1.3,label=l,clip_on=False)
a.set_ylim(0,100); a.set_yticks(range(0,101,10)); a.set_xlim(.5,21.5); a.set_xticks(x); a.set_xticklabels([f'{t}\n{g:.0f}°' for t,g in zip(x,ang)],fontsize=9.5)
a.grid(axis='y',color='#e1e0d9',lw=.8); a.set_axisbelow(True); a.tick_params(length=0)
a.set_xlabel('Task số / góc xoay'); a.set_ylabel('Accuracy (%)')
a.set_title('CNN 9.378 tham số, Fashion-MNIST xoay, không ảnh cũ\n1.500 ảnh mới mỗi task, 1 seed, đo trên 1.000 ảnh giữ riêng',fontsize=12.5,pad=12)
a.legend(loc='upper center',bbox_to_anchor=(.5,-.17),ncol=3,frameon=False)
f.savefig('cnn20_acc_tung_task.png',dpi=170,bbox_inches='tight',facecolor='white')
f.savefig('cnn20_acc_tung_task.pdf',bbox_inches='tight',facecolor='white')
np.set_printoptions(precision=1,suppress=True,linewidth=200)
print('new',new);print('avg',avg);print('fin',fin)
print('new2-6',new[1:6].mean(),'new17-21',new[16:].mean(),'forget(new-final) 1..20',(new-fin)[:20].mean(),'forget max',np.mean([np.nanmax(A[t:21,t])-A[21,t] for t in range(1,21)]))
