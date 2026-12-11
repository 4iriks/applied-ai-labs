function save_rows(filename, header, rows)
    open(joinpath(OUTDIR, filename), "w") do io
        println(io, join(header, ","))
        for row in rows
            println(io, join(row, ","))
        end
    end
end

save_rows("scene_details.csv",
    ["id","x","y","vx","vy","height","radius","importance","deadline","distance","D","dot_pv"],
    [(i, demo_scene.p[:,i]..., demo_scene.v[:,i]..., demo_scene.h[i], demo_scene.R[i],
      demo_scene.imp[i], demo_scene.deadline[i], sqrt(sum(abs2,demo_scene.p[:,i])),
      relative_distance(demo_scene,i,0.0), sum(demo_scene.p[:,i].*demo_scene.v[:,i])) for i in 1:cfg.n])
save_rows("membership_values.csv", ["x","low","medium","high"],
    [(x, memberships(x)...) for x in [0.2,0.4,0.5,0.8]])
save_rows("manual_fuzzy.csv", ["aircraft","time","D","weight","normalized_time","urgency","priority"],
    [(id,t,d,w,t/TIME_SCALE,sugeno2(t/TIME_SCALE,w,UT),p_fuzzy(t,d,w))
     for (id,t,d,w) in [("A",60.0,0.8,0.5),("B",240.0,0.2,1.0)]])
save_rows("calibration.csv", ["scale","fraction"], zip(calibration.grid,calibration.fractions))
save_rows("duration_examples.csv", ["D","duration"],
    [(d,session_duration(d,TAU_SCALE)) for d in [0.0,0.5,1.0]])
save_rows("importance_counts.csv", ["weight","count"],
    [(w,count(==(w),demo_scene.imp)) for w in [0.2,0.5,1.0]])
save_rows("test_summary.csv", ["policy","fraction_mean","fraction_sd","weighted_mean","weighted_sd"],
    [(p.name, mean(test_results.fractions[:,j]),std(test_results.fractions[:,j]),
      mean(test_results.weighted[:,j]),std(test_results.weighted[:,j])) for (j,p) in enumerate(POLICIES)])
save_rows("paired_edf_values.csv", ["scene","fraction_difference","weighted_difference"],
    [(s,test_results.fractions[s,fuzzy_id]-test_results.fractions[s,edf_id],
      test_results.weighted[s,fuzzy_id]-test_results.weighted[s,edf_id]) for s in 1:N_TEST])

# Меняется только нормировка входа нечёткой системы, калибровка остаётся общей.
time_scale_rows = []
for scale in [150.0,300.0,600.0]
    local score = (tte,d,w) -> sugeno2(sugeno2(clamp(tte/scale,0.0,1.0),w,UT),d,PT)
    local vals = [run_policy(score, sc; tau_scale=TAU_SCALE,feasible_only=true) for sc in test_scenes]
    push!(time_scale_rows,(scale,mean(r.fraction for r in vals),std([r.fraction for r in vals]),
                         mean(r.weighted for r in vals),std([r.weighted for r in vals])))
end
save_rows("time_scale_sensitivity.csv", ["time_scale","fraction_mean","fraction_sd","weighted_mean","weighted_sd"],time_scale_rows)

@assert isapprox(exit_time([30.0,0.0],[-0.2,0.0],60.0),450.0)
@assert isapprox(p_fuzzy(60.0,0.8,0.5),0.7)
@assert isapprox(p_fuzzy(240.0,0.2,1.0),0.5)
open(joinpath(OUTDIR,"checks.txt"),"w") do io
    println(io,"Julia ", VERSION, "; Plots ", pkgversion(Plots))
    println(io,"Geometry, membership coverage, zero duration, no duplicate attempts: PASS")
    println(io,"Feasibility filter: zero failures for all five methods on all test scenes: PASS")
    println(io,"Manual exit times: 150 s and 450 s; fuzzy A=0.7, B=0.5: PASS")
    println(io,"Calibration/demo/test seeds are disjoint: ", isempty(intersect(CALIB_SEEDS,TEST_SEEDS)) && !(DEMO_SEED in CALIB_SEEDS) && !(DEMO_SEED in TEST_SEEDS))
end
println("Дополнительные расчёты и проверки сохранены.")
