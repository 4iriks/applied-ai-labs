using Plots, DelimitedFiles, Statistics
using Plots.PlotMeasures
const FIG = joinpath(OUT,"figures")
mkpath(FIG)
default(fontfamily="DejaVuSans",titlefontsize=11,guidefontsize=10,tickfontsize=9,
    legendfontsize=9,linewidth=2,gridalpha=0.2,background_color=:white,
    foreground_color=:black,size=(1100,650),dpi=170,
    left_margin=7mm,right_margin=3mm,bottom_margin=5mm,top_margin=3mm)
const C0="#2874A6"
const C1="#D35400"
const C2="#17835C"
const C3="#7848A1"
loadnum(n)=readdlm(joinpath(OUT,n*".csv"),',',Float64;skipstart=1)
loadany(n)=readdlm(joinpath(OUT,n*".csv"),',',Any;skipstart=1)
savefiglab(p,n)=savefig(p,joinpath(FIG,n*".png"))
function rocplot!(p,name,label;color=C0,ls=:solid)
    r=loadnum(name)
    plot!(p,r[:,1],r[:,2],label=label,color=color,linestyle=ls)
end
function signalpanel(a,sd;noise=false)
    d=loadnum("signal_$(a)_$(sd)")
    pr=loadnum("demo_position")
    q=pr[(pr[:,1].==a).&(pr[:,2].==sd),:][1,:]
    p=plot(d[:,1],d[:,noise ? 2 : 3],label=false,color=noise ? C0 : C1,
           title=noise ? "Только шум" : "A=$(a), seed=$(sd)",
           xlabel="Номер отсчёта",ylabel="Значение",ylims=(-4,6))
    if !noise
        vspan!(p,[q[3],q[3]+9],alpha=0.12,color=C2,label="Истинный всплеск")
        vline!(p,[q[4]],color=C3,ls=:dash,label="Оценка начала")
    end
    p
end
savefiglab(plot([signalpanel(a,7) for a in [0.5,1.0,2.0,3.0]]...,
    layout=(2,2),size=(1100,700)),"01_signals")
savefiglab(plot(signalpanel(1.0,7;noise=true),[signalpanel(1.0,s) for s in [7,8,9]]...,
    layout=(2,2),size=(1100,700)),"02_seeds")

function scatterpanel(a,n,i,j)
    d=loadnum("scatter_$(a)_$(n)");z=d[:,4].==0;o=d[:,4].==1
    names=["Максимум","Мощность","Скользящая сумма"]
    p=scatter(d[z,i],d[z,j],markersize=2.5,alpha=0.45,color=C0,label="Нет",
        xlabel=names[i],ylabel=names[j],title="A=$(a), n=$(n)")
    scatter!(p,d[o,i],d[o,j],markersize=2.5,alpha=0.45,color=C1,label="Есть")
end
savefiglab(plot([scatterpanel(1.0,500,i,j) for (i,j) in [(1,3),(1,2),(2,3)]]...,
    layout=(1,3),size=(1200,400)),"03_scatter")
savefiglab(plot(scatterpanel(0.5,500,1,3),scatterpanel(2.0,500,1,3),
    scatterpanel(1.0,50,1,3),scatterpanel(1.0,500,1,3),
    layout=(2,2),size=(1100,700)),"04_scatter_conditions")

function histpanel(a,k,ft)
    d=loadnum("test_features_$(a)");v=d[:,k];z=d[:,4].==0
    ths=loadnum("thresholds")
    q=ths[(ths[:,1].==a).&(ths[:,2].==k).&(ths[:,3].==ft),:][1,:]
    bins=range(minimum(v),maximum(v),length=28)
    p=histogram(v[z],bins=bins,normalize=:pdf,color=C0,alpha=0.5,label="Нет всплеска",
        xlabel="Значение признака $(k)",ylabel="Плотность",
        title="A=$(a), целевой FPR=$(ft)")
    histogram!(p,v[.!z],bins=bins,normalize=:pdf,color=C1,alpha=0.5,label="Есть всплеск")
    vline!(p,[q[4]],color=:black,label="Порог")
end
savefiglab(plot([histpanel(1.0,3,f) for f in [0.1,0.01,0.001]]...,
    layout=(1,3),size=(1200,400)),"05_thresholds")
savefiglab(plot([histpanel(1.0,k,0.01) for k in 1:3]...,
    layout=(1,3),size=(1200,400)),"06_feature_hist")
savefiglab(plot([histpanel(a,3,0.01) for a in [0.5,1.0,2.0]]...,
    layout=(1,3),size=(1200,400)),"07_amp_hist")
q=loadnum("thresholds");q=q[(q[:,1].==1).&(q[:,2].==3),:]
p=plot(q[:,5],q[:,6],marker=:circle,xlabel="FPR",ylabel="TPR",label="Рабочие точки",
    xlims=(0,1),ylims=(0,1),color=C2,legend=:bottomright)
rocplot!(p,"roc_1.0_window","Полная ROC";color=C0)
savefiglab(p,"08_operating")

p=plot(-6:0.05:6,sigmoid.(-6:0.05:6),xlabel="z",ylabel="p",label="Сигмоида",color=C0)
d=loadnum("sigmoid");scatter!(p,d[:,1],d[:,2],color=C1,label="Ручной расчёт")
q=plot(xlabel="Шаг",ylabel="w",legend=:bottomright)
d=loadnum("parabola")
for (lr,c) in zip([0.1,0.5,1.0,1.1],[C0,C1,C2,C3])
    r=d[d[:,1].==lr,:];plot!(q,r[:,2],r[:,3],marker=:circle,label="lr=$(lr)",color=c)
end
hline!(q,[3],ls=:dash,color=:gray,label="Минимум w=3")
savefiglab(plot(p,q,layout=(1,2),size=(1100,430)),"09_manual")
panels=[]
for lr in [0.001,0.01,0.1,1.0,5.0,15.0]
    local d=loadnum("loss_lr_$(lr)")
    push!(panels,plot(d[:,1],d[:,2],title="lr=$(lr)",xlabel="Эпоха",ylabel="Потери",
        label=false,color=C0))
end
savefiglab(plot(panels...,layout=(3,2),size=(1100,950)),"10_learning")
p=plot(xlabel="Эпоха",ylabel="Потери",legend=:topright)
for (e,c) in zip([2000,500,50],[C2,C0,C1])
    local d=loadnum("loss_epochs_$(e)");plot!(p,d[:,1],d[:,2],label="$(e) эпох",color=c)
end
savefiglab(p,"11_epochs")

function fourroc(a)
    p=plot(xlabel="FPR",ylabel="TPR",title="A=$(a)",legend=:bottomright,xlims=(0,1),ylims=(0,1))
    for (name,label,c) in [("max","Максимум",C0),("power","Мощность",C3),
                           ("window","Скользящая сумма",C2),("model","Модель",C1)]
        rocplot!(p,"roc_$(a)_$(name)",label;color=c)
    end
    plot!(p,[0,1],[0,1],ls=:dash,color=:gray,label="Случайное решение")
    p
end
p=fourroc(1.0);q=loadnum("thresholds")
q=q[(q[:,1].==1).&(q[:,2].==3).&([v in [0.1,0.01,0.001] for v in q[:,3]]),:]
scatter!(p,q[:,5],q[:,6],color=:black,label="Пороги 0,1; 0,01; 0,001")
savefiglab(p,"12_roc")
savefiglab(plot([fourroc(a) for a in [0.5,1.0,2.0]]...,
    layout=(1,3),size=(1200,410)),"13_roc_amp")
p=plot(xlabel="FPR",ylabel="TPR",legend=:bottomright)
rocplot!(p,"roc_1.0_window","Скользящая сумма";color=C2)
rocplot!(p,"roc_1.0_model","Модель lr=0,1";color=C1)
rocplot!(p,"roc_weak","Модель lr=0,001";color=C0)
savefiglab(p,"14_weak")

function amppanel(series,title)
    a=loadany("amplitude_experiments");d=Float64.(a[a[:,1].==series,2:end])
    p=plot(xlabel="Амплитуда A",ylabel="AUC",ylims=(0.4,1.02),title=title,legend=:bottomright)
    for (col,label,c) in [(4,"Максимум",C0),(5,"Скользящая сумма",C2),(6,"Модель",C1)]
        plot!(p,d[:,3],d[:,col],marker=:circle,markersize=3,label=label,color=c)
    end
    p
end
savefiglab(plot(amppanel("n50","n=50"),amppanel("base","n=300"),amppanel("n600","n=600"),
    layout=(1,3),size=(1200,410)),"15_amp_size")
savefiglab(amppanel("zoom","Область A от 0,5 до 1,5"),"16_zoom")
savefiglab(plot(amppanel("L5","L=5"),amppanel("base","L=10"),amppanel("L20","L=20"),
    layout=(1,3),size=(1200,410)),"17_lengths")
p=plot(xlabel="FPR",ylabel="TPR",legend=:bottomright)
for (key,label,c) in [("1_2","Признаки 1 и 2",C0),("3","Признак 3",C2),("1_2_3","Признаки 1 2 3",C1)]
    rocplot!(p,"roc_subset_"*key,label;color=c)
end
savefiglab(p,"18_subsets")
d=loadnum("spread_values");d=d[(d[:,1].==300).&(d[:,2].==1).&(d[:,3].<=19),:]
p=scatter(d[:,3],d[:,4],color=C0,label="AUC",xlabel="seed",ylabel="AUC",xticks=10:19)
hline!(p,[mean(d[:,4])],color=:black,ls=:dash,label="Среднее")
savefiglab(p,"19_spread")
d=loadnum("spread_stats");d=d[(d[:,2].==1).&(d[:,3].==10),:]
p=plot(d[:,1],d[:,5],marker=:circle,xscale=:log10,yscale=:log10,
    xlabel="Записей каждого класса n",ylabel="СКО AUC",color=C0,label="Эксперимент")
plot!(p,d[:,1],d[1,5].*sqrt.(d[1,1]./d[:,1]),ls=:dash,color=C1,label="Зависимость 1/sqrt(n)")
savefiglab(p,"20_std")
function pairpanel(a)
    d=loadnum("paired_values");d=d[d[:,1].==a,:]
    p=scatter(d[:,2],d[:,6],color=C0,label="Парная разность",title="A=$(a)",
        xlabel="seed",ylabel="AUC суммы - AUC максимума",xticks=10:19)
    hline!(p,[0],color=:gray,ls=:dash,label="Ноль")
    hline!(p,[mean(d[:,6])],color=:black,label="Среднее")
end
savefiglab(plot(pairpanel(1.0),pairpanel(0.0),layout=(1,2),size=(1100,440)),"21_pairs")
d=loadnum("paired_stats")
p=plot(d[:,1],d[:,5],yerror=d[:,6],marker=:circle,color=C0,label="Среднее и СКО",
    xlabel="Амплитуда A",ylabel="Разность AUC")
hline!(p,[0],ls=:dash,color=:gray,label=false)
q=plot(d[:,1],d[:,5],yerror=2.262.*d[:,7],marker=:circle,color=C2,label="Среднее и 95% ДИ",
    xlabel="Амплитуда A",ylabel="Разность AUC")
hline!(q,[0],ls=:dash,color=:gray,label=false)
savefiglab(plot(p,q,layout=(1,2),size=(1100,440)),"22_pair_amp")
d=loadnum("paired_models")
p=scatter(d[:,1],d[:,4],color=C0,label="Модель - скользящая сумма",
    xlabel="seed",ylabel="Разность AUC",legend=:bottomleft)
hline!(p,[0],ls=:dash,color=:gray,label=false)
hline!(p,[mean(d[:,4])],color=:black,label="Среднее")
savefiglab(p,"23_model_pairs")
println("Сохранено рисунков: ",count(endswith(".png"), readdir(FIG)))
