using Random, Statistics, LinearAlgebra, Printf, DelimitedFiles
BLAS.set_num_threads(1)
const OUT = get(ENV, "LAB_OUTPUT", joinpath(@__DIR__, "results"))
mkpath(OUT)

N = 128
L = 10
function make_record(has_burst::Bool, amp, rng; with_position=false, N=128, L=10)
    x = randn(rng, N)
    pos = 0
    if has_burst
        pos = rand(rng, 1:(N-L+1))
        x[pos:pos+L-1] .+= amp
    end
    return with_position ? (x=x, pos=pos) : x
end
window_sums(x; L=10) = [sum(@view x[i:i+L-1]) for i in 1:length(x)-L+1] ./ sqrt(L)
function features(x; L=10, extra=false)
    f = [maximum(x), mean(abs2, x), maximum(window_sums(x; L=L))]
    extra && push!(f, std(x))
    return f
end
function make_dataset(n, amp; seed, L=10, extra=false)
    rng = MersenneTwister(seed)
    X = zeros(extra ? 4 : 3, 2n)
    y = vcat(zeros(n), ones(n))
    for i in 1:n
        X[:, i] = features(make_record(false, amp, rng; L=L); L=L, extra=extra)
        X[:, n+i] = features(make_record(true, amp, rng; L=L); L=L, extra=extra)
    end
    return X, y
end

# Такая запись сигмоиды и потерь предотвращает переполнение exp.
sigmoid(z) = z >= 0 ? 1/(1+exp(-z)) : exp(z)/(1+exp(z))
predict(X,w,b) = sigmoid.(X' * w .+ b)
function loss(X,y,w,b)
    z = X' * w .+ b
    mean(max.(z,0) .- y .* z .+ log1p.(exp.(-abs.(z))))
end
function train(X,y; lr=0.1, epochs=500)
    w=zeros(size(X,1)); b=0.0
    losses=[loss(X,y,w,b)]
    for _ in 1:epochs
        p=predict(X,w,b)
        w .-= lr .* (X*(p .- y) ./ length(y))
        b -= lr * mean(p .- y)
        push!(losses, loss(X,y,w,b))
    end
    w,b,losses
end
function fitted(X,y; lr=0.1,epochs=500)
    mu=mean(X,dims=2); s=std(X,dims=2)
    w,b,ls=train((X .- mu)./s,y;lr=lr,epochs=epochs)
    (mu=mu,s=s,w=w,b=b,losses=ls)
end
score(m,X)=predict((X .- m.mu)./m.s,m.w,m.b)
accuracy(sc,y)=mean((sc .> 0.5) .== y)

# Одинаковые оценки объединяются в одну точку ROC.
# Это эквивалентно перебору всех различных порогов.
function roc_curve(scores,y)
    order=sortperm(scores,rev=true)
    n0=count(==(0),y); n1=count(==(1),y)
    fpr=[0.0]; tpr=[0.0]; fp=0; tp=0; i=1
    while i<=length(order)
        value=scores[order[i]]
        while i<=length(order) && scores[order[i]]==value
            y[order[i]]==1 ? (tp+=1) : (fp+=1)
            i+=1
        end
        push!(fpr,fp/n0);push!(tpr,tp/n1)
    end
    fpr,tpr
end
auc(fpr,tpr)=sum(diff(fpr).*(tpr[1:end-1].+tpr[2:end])./2)
auc_score(sc,y)=auc(roc_curve(sc,y)...)
function emit(name,header,rows)
    open(joinpath(OUT,name*".csv"),"w") do io
        println(io,join(header,","))
        for row in rows
            println(io,join(row,","))
        end
    end
end
function saveroc(name,sc,y)
    f,t=roc_curve(sc,y)
    emit(name,["fpr","tpr"],zip(f,t))
end
function stats(a)
    (mean(a),std(a),std(a)/sqrt(length(a)),minimum(a),maximum(a))
end

function main()
    println("Лабораторная работа 1")
    println("Выполнил Горбачёв Вадим, БИВТ-24-сп-1")
    println("Julia ",VERSION,"; N=128; L=10")
    emit("environment",["parameter","value"],[("Julia",string(VERSION)),("N",128),("L",10),
         ("train_seed",1),("test_seed",2),("train_n_per_class",500),("test_n_per_class",500)])
    noise=[]
    for seed in [1,2]
        rng=MersenneTwister(seed)
        x=make_record(false,1.0,rng)
        push!(noise,(seed,128,mean(x),std(x)))
        xbig=randn(rng,100000)
        push!(noise,(seed,100000,mean(xbig),std(xbig)))
    end
    emit("noise",["seed","n","mean","std"],noise)
    posrows=[]
    for sd in [3,4,5]
        rec=make_record(true,3.0,MersenneTwister(sd);with_position=true)
        push!(posrows,(sd,rec.pos,argmax(window_sums(rec.x))))
    end
    emit("position",["seed","true","estimated"],posrows)
    featrows=[]
    for a in [3.0,1.0]
        rng=MersenneTwister(5)
        for cls in [false,true]
            push!(featrows,(a,Int(cls),features(make_record(cls,a,rng))...))
        end
    end
    emit("single_features",["amp","class","max","power","window"],featrows)
    v=[1,0,2,5,4,0,1]
    emit("manual_windows",["start","sum"],[(i,sum(v[i:i+2])) for i in 1:5])
    Xs,ys=make_dataset(5,1.0;seed=1)
    @assert size(Xs)==(3,10) && ys==vcat(zeros(5),ones(5))
    println("Проверки размеров и скользящих сумм пройдены.")
    demo=[]
    for a in [0.5,1.0,2.0,3.0], sd in [7,8,9]
        rng=MersenneTwister(sd)
        x0=make_record(false,a,rng)
        rec=make_record(true,a,rng;with_position=true)
        push!(demo,(a,sd,rec.pos,argmax(window_sums(rec.x))))
        emit("signal_$(a)_$(sd)",["t","noise","burst"],[(i,x0[i],rec.x[i]) for i in 1:128])
    end
    emit("demo_position",["amp","seed","true","estimated"],demo)
    Xtr,ytr=make_dataset(500,1.0;seed=1)
    Xte,yte=make_dataset(500,1.0;seed=2)
    m=fitted(Xtr,ytr)
    Xtr_s=(Xtr .- m.mu)./m.s;Xte_s=(Xte .- m.mu)./m.s
    emit("standardization",["feature","mu","std","train_mean","train_std","test_mean","test_std"],
        [(k,m.mu[k],m.s[k],mean(Xtr_s[k,:]),std(Xtr_s[k,:]),mean(Xte_s[k,:]),std(Xte_s[k,:])) for k in 1:3])
    for a in [0.5,1.0,2.0], n in [50,500]
        X,y=make_dataset(n,a;seed=1)
        emit("scatter_$(a)_$(n)",["max","power","window","class"],[(X[:,i]...,y[i]) for i in eachindex(y)])
    end
    thresholds=[]
    for a in [0.5,1.0,2.0]
        Xa,ya=make_dataset(500,a;seed=1); Xb,yb=make_dataset(500,a;seed=2)
        for k in 1:3, target in [0.5,0.3,0.2,0.1,0.05,0.02,0.01,0.005,0.001]
            th=quantile(Xa[k,ya.==0],1-target)
            fpr=mean(Xb[k,yb.==0].>th);tpr=mean(Xb[k,yb.==1].>th)
            push!(thresholds,(a,k,target,th,fpr,tpr))
        end
        emit("test_features_$(a)",["max","power","window","class"],[(Xb[:,i]...,yb[i]) for i in eachindex(yb)])
    end
    emit("thresholds",["amp","feature","target","threshold","fpr","tpr"],thresholds)
    emit("sigmoid",["z","p"],[(z,sigmoid(z)) for z in [-5,-2.5,0,1,2.5,5]])
    emit("manual_loss",["p","loss"],[(p,-log(p)) for p in [0.9,0.5,0.1]])
    parabola=[]
    for lr in [0.1,0.5,1.0,1.1]
        w=0.0
        push!(parabola,(lr,0,w,(w-3)^2))
        for k in 1:(lr==0.1 ? 3 : 2)
            w-=lr*2*(w-3)
            push!(parabola,(lr,k,w,(w-3)^2))
        end
    end
    emit("parabola",["lr","step","w","loss"],parabola)
    one=[]
    for y in [0,1]
        p0=0.5;g=p0-y;w=-0.25*g;b=-0.25*g;p1=sigmoid(w+b)
        push!(one,(y,0,p0,log(2),g,w,b,w+b,p1,y==1 ? -log(p1) : -log(1-p1)))
    end
    emit("one_step",["y","z0","p0","loss0","gradient","w1","b1","z1","p1","loss1"],one)
    lrrows=[]
    for lr in [0.001,0.01,0.1,1.0,5.0,15.0]
        mm=fitted(Xtr,ytr;lr=lr)
        push!(lrrows,(lr,mm.losses[1],mm.losses[end],accuracy(score(mm,Xtr),ytr),accuracy(score(mm,Xte),yte),auc_score(score(mm,Xte),yte)))
        emit("loss_lr_$(lr)",["epoch","loss"],[(i-1,l) for (i,l) in enumerate(mm.losses)])
    end
    emit("learning_rates",["lr","loss0","loss_final","acc_train","acc_test","auc"],lrrows)
    epochrows=[]
    for e in [50,500,2000]
        mm=fitted(Xtr,ytr;epochs=e)
        push!(epochrows,(e,mm.losses[end],accuracy(score(mm,Xte),yte),auc_score(score(mm,Xte),yte)))
        emit("loss_epochs_$(e)",["epoch","loss"],[(i-1,l) for (i,l) in enumerate(mm.losses)])
    end
    emit("epochs",["epochs","loss","accuracy","auc"],epochrows)
    small=[]
    for n in [30,500]
        Xa,ya=make_dataset(n,1.0;seed=1);mm=fitted(Xa,ya)
        push!(small,(n,accuracy(score(mm,Xa),ya),accuracy(score(mm,Xte),yte),mm.losses[end]))
    end
    emit("train_test",["n","acc_train","acc_test","loss"],small)
    emit("weights",["parameter","value"],[("w1",m.w[1]),("w2",m.w[2]),("w3",m.w[3]),("b",m.b)])
    wr=m.w./vec(m.s);br=m.b-sum(m.w.*vec(m.mu)./vec(m.s))
    rawerror=maximum(abs.(sigmoid.(Xte'*wr.+br).-score(m,Xte)))
    emit("raw_weights",["w1","w2","w3","b","max_error"],[(wr...,br,rawerror)])
    @assert auc_score([0.9,0.8,0.6,0.4],[1,0,1,0])==0.75
    @assert auc_score([0.5,0.5,0.5,0.5],[1,0,1,0])==0.5
    aucrows=[]
    for a in [0.5,1.0,2.0]
        Xa,ya=make_dataset(500,a;seed=1);Xb,yb=make_dataset(500,a;seed=2)
        mm=fitted(Xa,ya)
        for (name,sc) in [("max",Xb[1,:]),("power",Xb[2,:]),("window",Xb[3,:]),("model",score(mm,Xb))]
            push!(aucrows,(a,name,auc_score(sc,yb)))
            saveroc("roc_$(a)_$(name)",sc,yb)
        end
    end
    emit("auc_methods",["amp","method","auc"],aucrows)
    z=Xte_s'*m.w.+m.b
    emit("auc_logit",["logit","sigmoid"],[(auc_score(z,yte),auc_score(sigmoid.(z),yte))])
    weak=fitted(Xtr,ytr;lr=0.001)
    saveroc("roc_weak",score(weak,Xte),yte)
    function experiment(amp,k;n=300,L=10)
        Xa,ya=make_dataset(n,amp;seed=1000+k,L=L)
        Xb,yb=make_dataset(n,amp;seed=2000+k,L=L)
        mm=fitted(Xa,ya)
        (auc_score(Xb[1,:],yb),auc_score(Xb[3,:],yb),auc_score(score(mm,Xb),yb))
    end
    experiments=[];timings=[]
    configs=[("base",300,10,collect(0.3:0.3:3.0)),
             ("n50",50,10,collect(0.3:0.3:3.0)),
             ("n600",600,10,collect(0.3:0.3:3.0)),
             ("zoom",300,10,collect(0.5:0.1:1.5)),
             ("L5",300,5,collect(0.3:0.3:3.0)),
             ("L20",300,20,collect(0.3:0.3:3.0)),
             ("theory",300,10,[0.3,1.0,2.0])]
    experiment(0.3,1;n=20) # Прогрев компиляции перед измерением времени.
    for (name,n,l,amps) in configs
        elapsed=@elapsed for (k,a) in enumerate(amps)
            push!(experiments,(name,n,l,a,experiment(a,k;n=n,L=l)...))
        end
        push!(timings,(name,elapsed))
    end
    emit("amplitude_experiments",["series","n","L","amp","max","window","model"],experiments)
    emit("timings",["series","seconds"],timings)
    subrows=[]
    for idx in [[1],[2],[3],[1,2],[1,3],[2,3],[1,2,3]]
        mm=fitted(Xtr[idx,:],ytr)
        sc=score(mm,Xte[idx,:]);name=join(idx,"+")
        push!(subrows,(name,auc_score(sc,yte)))
        saveroc("roc_subset_"*replace(name,"+"=>"_"),sc,yte)
    end
    emit("subsets",["features","auc"],subrows)
    Xa,ya=make_dataset(500,1.0;seed=1,extra=true)
    Xb,yb=make_dataset(500,1.0;seed=2,extra=true)
    m4=fitted(Xa,ya)
    emit("fourth_feature",["auc3","auc4"],[(auc_score(score(m,Xte),yte),auc_score(score(m4,Xb),yb))])
    # Повторные парные сравнения обучаемых моделей с переобучением.
    modelpairs=[]
    for sd in 10:19
        Xa,ya=make_dataset(300,1.0;seed=1000+sd,extra=true)
        Xb,yb=make_dataset(300,1.0;seed=2000+sd,extra=true)
        a3=auc_score(score(fitted(Xa[1:3,:],ya),Xb[1:3,:]),yb)
        a1=auc_score(score(fitted(Xa[1:1,:],ya),Xb[1:1,:]),yb)
        a2=auc_score(score(fitted(Xa[2:2,:],ya),Xb[2:2,:]),yb)
        a12=auc_score(score(fitted(Xa[1:2,:],ya),Xb[1:2,:]),yb)
        a4=auc_score(score(fitted(Xa,ya),Xb),yb)
        aws=auc_score(Xb[3,:],yb)
        push!(modelpairs,(sd,a3,aws,a3-aws,a12,a1,a2,a12-a1,a12-a2,a4,a4-a3))
    end
    emit("paired_models",["seed","model","window","diff","model12","model1","model2","d12_1","d12_2","model4","d4_3"],modelpairs)
    spread=[];spstats=[]
    for n in [50,100,300,1000], a in [0.5,1.0,2.0]
        vals=[]
        for sd in 10:39
            X,y=make_dataset(n,a;seed=sd)
            val=auc_score(X[3,:],y)
            push!(spread,(n,a,sd,val));push!(vals,val)
        end
        for reps in [5,10,30]
            push!(spstats,(n,a,reps,stats(vals[1:reps])...))
        end
    end
    emit("spread_values",["n","amp","seed","auc"],spread)
    emit("spread_stats",["n","amp","reps","mean","std","se","min","max"],spstats)
    pairs=[];pairstats=[]
    for a in [0.0,0.3,0.6,1.0,1.5,2.0,3.0]
        a1s=[];a2s=[];a3s=[];ds=[]
        for sd in 10:19
            X,y=make_dataset(300,a;seed=sd)
            a1=auc_score(X[1,:],y);a2=auc_score(X[2,:],y);a3=auc_score(X[3,:],y)
            push!(pairs,(a,sd,a1,a2,a3,a3-a1,a2-a1))
            push!(a1s,a1);push!(a2s,a2);push!(a3s,a3);push!(ds,a3-a1)
        end
        md=mean(ds);s=std(ds);se=s/sqrt(10);half=2.262*se
        push!(pairstats,(a,mean(a1s),mean(a2s),mean(a3s),md,s,se,md-half,md+half,
                        std(a1s),std(a3s),sqrt(var(a1s)+var(a3s)),cor(a1s,a3s)))
    end
    emit("paired_values",["amp","seed","max","power","window","diff","diff_power_max"],pairs)
    emit("paired_stats",["amp","max","power","window","diff","std","se","ci_low","ci_high","std_max","std_window","std_ind","correlation"],pairstats)
    # Проверки соответствия ROC прямому попарному определению AUC.
    brute=mean([s1>s0 ? 1.0 : s1==s0 ? 0.5 : 0.0 for s1 in Xte[3,yte.==1],s0 in Xte[3,yte.==0]])
    @assert isapprox(brute,auc_score(Xte[3,:],yte),atol=1e-12)
    @assert maximum(abs.(vec(mean(Xtr_s,dims=2))))<1e-12
    @assert maximum(abs.(vec(std(Xtr_s,dims=2)).-1))<1e-12
    @assert isapprox(m.losses[end],loss(Xtr_s,ytr,m.w,m.b),atol=1e-12)
    @assert rawerror<1e-12
    println("Все численные проверки пройдены.")
    @printf("Точность модели на тесте: %.1f %%\n",100*accuracy(score(m,Xte),yte))
    @printf("AUC модели: %.6f\n",auc_score(score(m,Xte),yte))
    @printf("AUC скользящей суммы: %.6f\n",auc_score(Xte[3,:],yte))
    @printf("Веса: %.6f %.6f %.6f; b=%.6f\n",m.w[1],m.w[2],m.w[3],m.b)
    println("Все таблицы сохранены: ",OUT)
end

main()

# Графики выполняются после расчётов. Числа для них читаются из CSV.
if get(ENV,"LAB_SKIP_PLOTS","0")!="1"
    include(joinpath(@__DIR__,"lab1_plots.jl"))
end
