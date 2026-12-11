function save_rows(filename, header, rows)
    open(joinpath(OUTDIR, filename), "w") do io
        println(io, join(header, ","))
        for row in rows
            println(io, join(row, ","))
        end
    end
end

exact_seconds = @elapsed optimum_main = N_CITIES <= 16 ? held_karp_length(D) : NaN
nn_route = nearest_neighbor_tour(D)
save_rows("baselines.csv", ["method","length"],
    [("initial",initial_length),("nearest_neighbor",tour_length(nn_route,D)),("exact",optimum_main)])
save_rows("demo_complete.csv", ["method","length","improvement_percent","iterations","evaluations","gap_percent"],
    [(r.name,r.result.length,100*(1-r.result.length/initial_length),r.result.iterations,
      r.result.evaluations,100*(r.result.length/optimum_main-1)) for r in demo_results])

# Ошибка проверяется в отдельной копии формулы, рабочий tour_length сохраняется.
square = [0.0 1.0 1.0 0.0; 0.0 0.0 1.0 1.0]
Ds = distance_matrix(square)
bad_length = sum(Ds[i,i+1] for i in 1:3)
fault_detected = try
    @assert isapprox(bad_length,4.0;atol=1e-12)
    false
catch e
    e isa AssertionError || rethrow()
    true
end
@assert fault_detected
@assert isapprox(tour_length([1,2,3,4],Ds),4.0;atol=1e-12)

function crossings(route, cities)
    n = length(route)
    pairs = Tuple{Int,Int,Int,Int}[]
    orient(a,b,c) = (b[1]-a[1])*(c[2]-a[2])-(b[2]-a[2])*(c[1]-a[1])
    for i in 1:n, j in (i+1):n
        a,b = route[i],route[mod1(i+1,n)]
        c,d = route[j],route[mod1(j+1,n)]
        length(unique([a,b,c,d])) < 4 && continue
        p,q,r,s = cities[:,a],cities[:,b],cities[:,c],cities[:,d]
        if orient(p,q,r)*orient(p,q,s)<0 && orient(r,s,p)*orient(r,s,q)<0
            push!(pairs,(a,b,c,d))
        end
    end
    pairs
end
save_rows("crossings.csv", ["method","edge1_from","edge1_to","edge2_from","edge2_to"],
    [(r.name,p...) for r in demo_results for p in crossings(r.result.route,cities)])
save_rows("crossing_counts.csv", ["method","count"],
    [(r.name,length(crossings(r.result.route,cities))) for r in demo_results])

quality_rows = []
for factor in [1.005,1.01,1.02], method in ["ACO","GA","SA"]
    local lengths = [r.length for r in experiment_results if r.method==method]
    local successes = count(x->x<=factor*series_reference_length,lengths)
    push!(quality_rows,(factor,method,successes,length(lengths),successes/length(lengths)))
end
save_rows("quality_thresholds.csv",["factor","method","successes","runs","fraction"],quality_rows)

target = 1.01 * minimum(r.result.length for r in demo_results)
save_rows("convergence_summary.csv",["method","target","first_evaluation","final_improvement_evaluation"],
    [(r.name,target,
      let j=findfirst(<=(target),r.result.history_best); isnothing(j) ? -1 : r.result.history_eval[j] end,
      r.result.history_eval[findfirst(<=(r.result.length+1e-10),r.result.history_best)]) for r in demo_results])

# В каждом опыте изменяется один параметр, сохраняются задача и seed серии.
function solve_configured(method,seed; budget=EVAL_BUDGET,rho=cfg.rho,mutation=cfg.mutation,cooling=cfg.cooling)
    common = (;seed,budget,initial_route=copy(initial_route))
    method=="ACO" && return solve_aco(D;common...,merge(ACO_PARAMS,(;rho))...)
    method=="GA" && return solve_ga(D;common...,merge(GA_PARAMS,(;mutation))...)
    method=="SA" && return solve_sa(D;common...,merge(SA_PARAMS,(;cooling))...)
    error("Unknown method")
end
extra_rows = []
for (parameter,method,values) in [("rho","ACO",[0.2,0.35,0.65]),
                                ("mutation","GA",[0.0,0.1,0.25,0.5]),
                                ("cooling","SA",[0.990,0.999,0.9995,0.9999])]
    for value in values
        local options = NamedTuple{(Symbol(parameter),)}((value,))
        local runs = [solve_configured(method,sd; options...) for sd in experiment_seeds]
        for (sd,r) in zip(experiment_seeds,runs)
            check_solver_result(r,D,EVAL_BUDGET)
            push!(extra_rows,(parameter,value,method,sd,r.length,r.evaluations,
                hasproperty(r,:final_temperature) ? r.final_temperature : NaN))
        end
    end
end
for budget in [1500,6000,24000], method in ["ACO","GA","SA"]
    for sd in experiment_seeds
        local r=solve_configured(method,sd;budget)
        check_solver_result(r,D,budget)
        push!(extra_rows,("budget",budget,method,sd,r.length,r.evaluations,
            hasproperty(r,:final_temperature) ? r.final_temperature : NaN))
    end
end
save_rows("additional_experiments.csv",["parameter","value","method","seed","length","evaluations","final_temperature"],extra_rows)
open(joinpath(OUTDIR,"checks_details.txt"),"w") do io
    println(io,"Julia = ",VERSION,"; Plots = ",pkgversion(Plots))
    println(io,"Missing closing edge: AssertionError detected; wrong=",bad_length,"; correct=4.0")
    println(io,"Main optimum = ",optimum_main)
    println(io,"Exact solver time, seconds = ",exact_seconds)
    println(io,"ACO pheromone min/max = ",extrema(result_aco.pheromone))
    println(io,"ACO upper-bound edges = ",count(x->x>=ACO_PARAMS.tau_max,result_aco.pheromone)÷2)
    println(io,"SA initial temperature = ",result_sa.initial_temperature)
    println(io,"SA final temperature = ",result_sa.final_temperature)
    println(io,"GA full generations = ",(EVAL_BUDGET-GA_PARAMS.population)÷(GA_PARAMS.population-GA_PARAMS.elite))
    println(io,"GA recorded generations = ",result_ga.iterations)
    println(io,"Extra experiments validated = ",length(extra_rows))
end
println("Расчёты заданий и дополнительные эксперименты завершены.")
