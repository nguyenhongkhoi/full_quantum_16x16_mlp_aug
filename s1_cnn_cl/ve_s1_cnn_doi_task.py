# S1 va CNN luc doi task: accuracy truoc khi train va sau tung epoch (15 epoch dau). Chay: python ve_s1_cnn_doi_task.py
import csv, os, sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.stdout.reconfigure(encoding='utf-8')
ang=[0,98.79,128.73,108.5,98.08,76.26,116.26,78.77,160.52,173.46,69.02,142.51,95.2,102.25,166.61,12.79,15.68,3.64,149.87,140.07,156.6]
plt.rcParams.update({'font.family':'Segoe UI','font.size':11,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#c3c2b7','axes.labelcolor':'#52514e','xtick.color':'#52514e','ytick.color':'#52514e'})
N=15; D={}
for m in('s1','cnn'):
    for r in csv.DictReader(open(f'seen_{m}.csv',encoding='utf-8-sig')):
        if int(r['epoch'])<=N: D.setdefault(m,{}).setdefault(int(r['task']),{}).setdefault(int(r['epoch']),{})[int(r['angle_task'])]=100*float(r['val_acc'])
T=[t for t in sorted(D['s1']) if t in D['cnn'] and len(D['s1'][t])==N+1]
F={'Trung bình mọi task đã học':lambda a,t:np.mean(list(a.values())),'Trung bình các task cũ':lambda a,t:np.mean([a[j] for j in range(1,t)]),'Task đang học':lambda a,t:a[t]}
f,ax=plt.subplots(1,3,figsize=(13.5,4.8),sharey=True)
for a,(ten,g) in zip(ax,F.items()):
    for m,l,c,k in[('s1','S1 (lượng tử)','#2a78d6','o'),('cnn','CNN','#eb6834','s')]:
        for i,t in enumerate(T):
            y=[g(D[m][t][e],t) for e in sorted(D[m][t])]; x=i+np.linspace(.06,.94,len(y))
            assert all(len(v)==t for v in D[m][t].values())
            a.plot(x,y,color=c,marker=k,ms=4.5,lw=2,label=l if i==0 else None)
            print(f'{ten} | {l} | task {t}: truoc {y[0]:.1f}, thap nhat {min(y):.1f} (epoch {int(np.argmin(y))}), sau {N} epoch {y[-1]:.1f}')
    for i in range(1,len(T)): a.axvline(i,color='#c3c2b7',lw=1)
    a.set_title(ten,fontsize=12); a.set_xlim(0,len(T)); a.set_xticks([i+.5 for i in range(len(T))]); a.set_xticklabels([f'Task {t}\n{ang[t-1]:.0f}°' for t in T])
    a.set_ylim(0,100); a.set_yticks(range(0,101,10)); a.grid(axis='y',color='#e1e0d9',lw=.8); a.set_axisbelow(True); a.tick_params(length=0)
ax[0].set_ylabel('Accuracy (%)')
f.suptitle('Lúc đổi sang task mới: điểm đầu mỗi ô là trước khi học, sau đó là từng epoch (15 epoch đầu)\nFashion-MNIST xoay, 1.500 ảnh mới mỗi task, không ảnh cũ, 1 seed',fontsize=12)
h,l=ax[0].get_legend_handles_labels(); f.legend(h,l,loc='lower center',ncol=2,frameon=False); f.tight_layout(rect=(0,.06,1,1))
for e in('png','pdf'): f.savefig(f's1_cnn_doi_task.{e}',dpi=160,facecolor='white')
