# Accuracy trung binh do sau TUNG EPOCH tren moi task da hoc; moi task la mot o. Chay: python ve_qua_trinh.py
import csv, os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
os.chdir(os.path.dirname(os.path.abspath(__file__)))
ang=[0,98.79,128.73,108.5,98.08,76.26,116.26,78.77,160.52,173.46,69.02,142.51,95.2,102.25,166.61,12.79,15.68,3.64,149.87,140.07,156.6]
plt.rcParams.update({'font.family':'Segoe UI','font.size':11,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#c3c2b7','axes.labelcolor':'#52514e','xtick.color':'#52514e','ytick.color':'#52514e'})
D={}
for r in csv.DictReader(open('seen_cnn.csv',encoding='utf-8-sig')): D.setdefault(int(r['task']),{}).setdefault(int(r['epoch']),{})[int(r['angle_task'])]=100*float(r['val_acc'])
def stat(kind,t,e):
    a=D[t][e]; assert len(a)==t
    return {'mean':np.mean(list(a.values())),'old':np.mean([a[j] for j in range(1,t)]),'new':a[t]}[kind]
f,a=plt.subplots(figsize=(13,6)); T=sorted(D)
for kind,c,l,w in [('new','#1baf7a','Task đang học',1.4),('old','#2a78d6','Trung bình các task cũ',1.4),('mean','#eb6834','Trung bình mọi task đã học (cũ + đang học)',2.6)]:
    X=[];Y=[]
    for t in T:
        E=sorted(D[t]); X+=[t-.5+e/E[-1] for e in E]; Y+=[stat(kind,t,e) for e in E]
        if kind!='mean': X.append(np.nan); Y.append(np.nan)
    a.plot(X,Y,color=c,lw=w,label=l,zorder=3 if kind=='mean' else 2)
for t in range(2,22): a.axvline(t-.5,color='#e1e0d9',lw=.9,zorder=0)
a.set_ylim(0,100); a.set_yticks(range(0,101,10)); a.set_xlim(1.45,21.55); a.set_xticks(T); a.set_xticklabels([f'{t}\n{ang[t-1]:.0f}°' for t in T],fontsize=9.5)
a.grid(axis='y',color='#e1e0d9',lw=.8); a.set_axisbelow(True); a.tick_params(length=0); a.set_xlabel('Task đang học / góc xoay (mỗi ô là các epoch của task đó)'); a.set_ylabel('Accuracy (%)')
a.set_title('CNN: accuracy đo sau từng epoch, không ảnh cũ\nFashion-MNIST xoay, 1.500 ảnh mới mỗi task, 1 seed, 1.000 ảnh giữ riêng mỗi góc',fontsize=12.5,pad=12)
a.legend(loc='upper center',bbox_to_anchor=(.5,-.16),ncol=3,frameon=False)
for e in('png','pdf'): f.savefig(f'cnn_qua_trinh_tung_epoch.{e}',dpi=170,bbox_inches='tight',facecolor='white')
print('task | truoc khi train | thap nhat (epoch) | cuoi || task cu: truoc, thap nhat, cuoi')
n=0
for t in T:
    E=sorted(D[t]); m=[stat('mean',t,e) for e in E]; o=[stat('old',t,e) for e in E]; i=int(np.argmin(m)); k=int(np.argmin(o)); n+=m[-1]-min(m)>=3
    print(f'{t:2d} | {m[0]:.1f} | {m[i]:.1f} ({E[i]}) | {m[-1]:.1f} || {o[0]:.1f} {o[k]:.1f} ({E[k]}) {o[-1]:.1f}')
print('so task hoi >=3 diem tu day:',n,'/',len(T))
