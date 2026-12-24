import re
src=open('ve2.py',encoding='utf-8').read(); exec(src[:src.index('def fin(')])
def one(n,t,get,yl):
    f,a=plt.subplots(figsize=(8.6,5.2))
    for s in S: line(a,range(1,6),get(M(s[0],s[1],'300').mean(0)),s)
    a.set_ylim(0,102); a.set_yticks(range(0,101,10)); a.set_xticks(range(1,6)); a.set_xlabel('Task số'); a.set_ylabel(yl); a.set_title(t,fontsize=12.5,pad=10); a.grid(axis='x',visible=False)
    a.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncol=3,handlelength=4.2)
    f.savefig('fig/'+n,dpi=170,bbox_inches='tight',facecolor='white'); plt.close(f)
one('8_acc_task_vua_hoc.png','Accuracy từng task, đo ngay sau khi học task đó \n300 ảnh mỗi lớp cũ, TB 3 seed',lambda x:np.diag(x),'Accuracy test (%)')
one('9_acc_tung_task_cuoi.png','Accuracy từng task, đo sau khi học xong cả 5 task \n300 ảnh mỗi lớp cũ, TB 3 seed',lambda x:x[-1],'Accuracy test (%)')
