# Accuracy trung binh cac task da hoc, S1 va CNN chung mot hinh, ghi du tung task. Chay: python ve_trung_binh.py
import csv, os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
os.chdir(os.path.dirname(os.path.abspath(__file__)))
ang=[0,98.79,128.73,108.5,98.08,76.26,116.26,78.77,160.52,173.46,69.02,142.51,95.2,102.25,166.61,12.79,15.68,3.64,149.87,140.07,156.6]
plt.rcParams.update({'font.family':'Segoe UI','font.size':11,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#c3c2b7','axes.labelcolor':'#52514e','xtick.color':'#52514e','ytick.color':'#52514e'})
f,a=plt.subplots(figsize=(11.5,5.6)); last={}
for m,l,c,k,dy in [('s1','S1 (lượng tử)','#2a78d6','o',-15),('cnn','CNN','#eb6834','s',9)]:
    A={}
    for r in csv.DictReader(open(f'../survey__plasticity/du_lieu/matrix_{m}.csv',encoding='utf-8-sig')): A.setdefault(int(r['after_task']),{})[int(r['angle_task'])]=100*float(r['val_acc'])
    x=sorted(t for t in A if len(A[t])==t); y=[np.mean(list(A[t].values())) for t in x]; last[m]=x[-1]
    a.plot(x,y,color=c,marker=k,lw=2,ms=8,mec='white',mew=1.3,label=l)
    for u,v in zip(x,y):
        if not(m=='s1' and u==1): a.annotate(f'{v:.1f}'.replace('.',','),(u,v),xytext=(0,dy),textcoords='offset points',ha='center',fontsize=8.5,color='#52514e')
    print(l,dict(zip(x,np.round(y,1))))
a.set_ylim(0,100); a.set_yticks(range(0,101,10)); a.set_xlim(.5,21.5); a.set_xticks(range(1,22)); a.set_xticklabels([f'{t}\n{g:.0f}°' for t,g in enumerate(ang,1)],fontsize=9.5)
a.grid(axis='y',color='#e1e0d9',lw=.8); a.set_axisbelow(True); a.tick_params(length=0); a.set_xlabel('Sau khi học xong task số / góc xoay'); a.set_ylabel('Accuracy trung bình (%)')
a.set_title('Accuracy trung bình trên mọi task đã học, không ảnh cũ\nFashion-MNIST xoay, 1.500 ảnh mới mỗi task, 1 seed'+(f'; S1 đang chạy, mới tới task {last["s1"]}' if last['s1']<21 else ''),fontsize=12.5,pad=12)
a.legend(loc='upper center',bbox_to_anchor=(.5,-.17),ncol=2,frameon=False)
for e in('png','pdf'): f.savefig(f's1_cnn_accuracy_trung_binh.{e}',dpi=170,bbox_inches='tight',facecolor='white')
