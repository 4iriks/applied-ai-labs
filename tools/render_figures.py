"""Графики для отчётов по CSV, рассчитанным Julia."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

ROOT=Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,
    'axes.labelsize':10,'legend.fontsize':9,'axes.spines.top':False,'axes.spines.right':False,
    'axes.grid':True,'grid.alpha':.18,'savefig.dpi':180,'axes.unicode_minus':False})
colors=['#2B6D96','#D1743A','#32846D','#8558A2','#B28A27']
def load(lab,name):return pd.read_csv(ROOT/f'lab{lab}/results/{name}.csv')
def save(fig,lab,name):
    fig.savefig(ROOT/f'lab{lab}/results/{name}.png',bbox_inches='tight',facecolor='white')
    plt.close(fig)

r=ROOT/'lab2/results'
fig,ax=plt.subplots(figsize=(8,3.8),layout='constrained')
x=np.linspace(0,1,501)
mf=[np.clip((.5-x)/.3,0,1),np.clip(np.minimum((x-.2)/.3,(.8-x)/.3),0,1),np.clip((x-.5)/.3,0,1)]
for y,name,c in zip(mf,['Низкое','Среднее','Высокое'],colors):ax.plot(x,y,label=name,color=c,lw=2)
ax.set(xlabel='Нормированное значение',ylabel='Степень принадлежности',ylim=(-.02,1.05),title='Функции принадлежности')
ax.legend(loc='upper right');save(fig,2,'01_memberships')

q=load(2,'calibration');fig,ax=plt.subplots(figsize=(8,3.8),layout='constrained')
ax.plot(q.scale,q.fraction,'o-',ms=3,color=colors[0],label='Ближайший с фильтром')
ax.axhspan(.5,.7,color=colors[2],alpha=.10,label='Допустимый диапазон')
ax.axhline(.6,ls='--',color=colors[2],lw=1)
ax.set(xscale='log',xlabel='Масштаб длительности kτ',ylabel='Средняя доля F',title='Калибровка: 20 отдельных сцен')
ax.legend();save(fig,2,'02_calibration')

q=load(2,'scene_details');fig,ax=plt.subplots(figsize=(7,6),layout='constrained')
cmap=plt.get_cmap('tab20')
for _,row in q.iterrows():
    c=cmap((int(row.id)-1)%20)
    ax.add_patch(Circle((0,0),row.radius,fill=False,color=c,lw=.6,alpha=.25))
    ex=row.x+row.vx*row.deadline;ey=row.y+row.vy*row.deadline
    ax.plot([row.x,ex],[row.y,ey],color=c,alpha=.7,lw=1)
    ax.scatter(row.x,row.y,s=24,color=c,zorder=3)
    ax.annotate(str(int(row.id)),(row.x,row.y),xytext=(4,4),textcoords='offset points',fontsize=8)
    ax.scatter(ex,ey,s=15,marker='x',color=c)
ax.scatter(0,0,marker='*',s=110,color='#172C3C',label='Станция',zorder=4)
ax.set(aspect='equal',xlabel='x, км',ylabel='y, км',title='Точки - начало; крестики - выход из зоны')
ax.legend(loc='lower left');save(fig,2,'03_scene')

q=load(2,'demo_schedule');names=['FIFO','Ближайший','EDF','Важность','Нечёткий']
fig,ax=plt.subplots(figsize=(10,4.2),layout='constrained')
for j,name in enumerate(names):
    for _,row in q[q.policy==name].iterrows():
        ax.barh(j,row.finish-row.start,left=row.start,height=.65,color=cmap((int(row.id)-1)%20),edgecolor='white',linewidth=.7)
        ax.text((row.start+row.finish)/2,j,str(int(row.id)),ha='center',va='center',fontsize=8)
ax.set(yticks=range(5),yticklabels=names,xlabel='Время, с',title='Расписание одной сцены: номера внутри - борта')
ax.invert_yaxis();save(fig,2,'04_gantt')

q=load(2,'test_summary');fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
for ax,key,label in zip(axes,['fraction','weighted'],['Доля F','Взвешенная доля W']):
    ax.errorbar(range(5),q[key+'_mean'],yerr=q[key+'_sd'],fmt='o',ms=6,capsize=4,color=colors[0])
    ax.set(xticks=range(5),xticklabels=q.policy,ylabel=label,ylim=(.3,1.03),title='Среднее ± СКО, 50 сцен')
    ax.tick_params(axis='x',rotation=20)
save(fig,2,'05_test_summary')

q=load(2,'paired_edf_values');fig,ax=plt.subplots(figsize=(8,3.8),layout='constrained')
ax.scatter(q.scene,q.weighted_difference,s=23,color=colors[0])
ax.axhline(0,color='#687780',ls='--',label='Нет различия')
ax.axhline(q.weighted_difference.mean(),color=colors[2],label='Средняя разность')
ax.set(xlabel='Тестовая сцена',ylabel='W нечёткий - W EDF',title='Парное сравнение на одинаковых сценах')
ax.legend();save(fig,2,'06_paired_difference')

q=load(2,'load_sensitivity')
for key,label,filename in [('fraction_mean','Средняя доля F','07a_load_fraction'),('weighted_mean','Средняя взвешенная доля W','07b_load_weighted')]:
    fig,ax=plt.subplots(figsize=(9,3.8),layout='constrained')
    for name,c in zip(names,colors):
        part=q[q.policy==name];ax.plot(part.duration_factor,part[key],'o-',label=name,color=c,ms=4)
    ax.set(xlabel='Множитель длительности',ylabel=label,ylim=(0,1.04),title='Нагрузка: те же 50 сцен, без повторной калибровки')
    ax.legend(loc='center left',bbox_to_anchor=(1,0.5));save(fig,2,filename)

fig,axes=plt.subplots(1,3,figsize=(11,4),layout='constrained')
for ax,name,c in zip(axes,['ACO','GA','SA'],colors):
    q=load(3,'demo_route_'+name.lower())
    q=q.merge(load(3,'cities'),left_on='city',right_on='id',how='left',sort=False)
    ax.plot(q.x,q.y,'o-',ms=4,color=c,lw=1.5)
    for _,row in q.iloc[:-1].iterrows():ax.annotate(str(int(row.city)),(row.x,row.y),xytext=(3,3),textcoords='offset points',fontsize=7)
    ax.set(aspect='equal',xlabel='x, усл. ед.',ylabel='y, усл. ед.',title=name)
save(fig,3,'02_routes_comparison')

fig,ax=plt.subplots(figsize=(9,4),layout='constrained')
reference=load(3,'demo_complete').length.min()
for name,c in zip(['ACO','GA','SA'],colors):
    q=load(3,'history_'+name.lower());ax.step(q.evaluations,q.best_length,where='post',label=name,color=c,lw=1.6)
ax.axhline(1.01*reference,ls='--',color='#687780',label='Порог +1%')
ax.set(xlabel='Вычисления длины маршрута',ylabel='Лучшая длина, усл. ед.',title='Сходимость при бюджете 6000')
ax.legend();save(fig,3,'03_convergence')

q=load(3,'repeated_runs_summary');fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
axes[0].errorbar(q.method,q.mean_length,yerr=q.std_length,fmt='o',ms=7,capsize=4,color=colors[0])
axes[0].set(ylabel='Длина, усл. ед.',title='Качество: среднее ± СКО')
axes[1].bar(q.method,q.median_seconds,color=colors[:3],width=.6)
axes[1].set(yscale='log',ylabel='Время, с (логарифмическая шкала)',title='Медиана после прогрева')
save(fig,3,'04_repeated_runs_comparison')
print('Rendered 11 figures from Julia results.')
