# CELL 1
# Ячейка 1. Пакеты и общие параметры

using Random
using Statistics
using Printf
using Plots
using Plots.PlotMeasures
default(fontfamily="DejaVuSans", dpi=150, titlefontsize=11, guidefontsize=10,
        tickfontsize=9, legendfontsize=9, left_margin=7mm, right_margin=3mm,
        bottom_margin=5mm, top_margin=3mm)

VARIANT_ID = parse(Int, get(ENV, "AI_VARIANT", "6"))

N_CALIB = 20
N_TEST = 50

USE_FILTER = true

TIME_SCALE = 300.0

TIME_TOL = 1e-9

OUTDIR = get(ENV, "LAB_OUTPUT", joinpath(@__DIR__, "results"))
mkpath(OUTDIR)

println("Julia: ", VERSION)
println("Вариант: ", VARIANT_ID)
println("Результаты: ", abspath(OUTDIR))

# CELL 2
# Ячейка 2. Тридцать вариантов исходных данных

VARIANTS = [
    (
        id = 1 + (a - 1) + 5 * (b - 1) + 15 * (c - 1),
        n = [18, 22, 26, 30, 34][a],
        speed_factor = [0.85, 1.00, 1.15][b],
        p_high = [0.20, 0.50][c],
        h_min = 3.0,
        h_max = 11.0,
        initial_radius = 0.90,
        seed_base = 100_000 *
            (1 + (a - 1) + 5 * (b - 1) + 15 * (c - 1))
    )
    for a in 1:5, b in 1:3, c in 1:2
]

VARIANTS = sort(vec(VARIANTS), by = v -> v.id)

@assert length(VARIANTS) == 30
@assert 1 <= VARIANT_ID <= 30

cfg = VARIANTS[VARIANT_ID]

println("Варианты исходных данных:")
println(" №    n   Скорость, км/с       P(w=1)")

for v in VARIANTS
    @printf(
        "%2d   %2d   %.4f-%.4f          %.2f\n",
        v.id,
        v.n,
        0.15 * v.speed_factor,
        0.25 * v.speed_factor,
        v.p_high
    )
end

open(joinpath(OUTDIR, "variants.csv"), "w") do io
    println(io, "variant,n,speed_min,speed_max,p_high,seed_base")
    for v in VARIANTS
        println(io, join((
            v.id,
            v.n,
            0.15 * v.speed_factor,
            0.25 * v.speed_factor,
            v.p_high,
            v.seed_base
        ), ","))
    end
end

println("\nВыбранный вариант:")
println(cfg)

# CELL 3
# Ячейка 3. Геометрия движения и время выхода

radius(h) = 30.0 * sqrt(h)

function exit_time(p, v, R)
    a = sum(abs2, v)
    b = sum(p .* v)
    c = sum(abs2, p) - R^2

    c <= 0 || error("Начальное положение должно быть внутри зоны.")

    # Неподвижный борт внутри зоны.
    a == 0 && return Inf

    discriminant = max(b^2 - a * c, 0.0)
    root = sqrt(discriminant)

    # Эквивалентные формы положительного корня.
    # Вторая форма уменьшает потерю точности при b >= 0.
    if b >= 0
        denominator = b + root
        return denominator == 0 ? 0.0 : -c / denominator
    else
        return (-b + root) / a
    end
end

function relative_distance(sc, i, t)
    x = sc.p[1, i] + sc.v[1, i] * t
    y = sc.p[2, i] + sc.v[2, i] * t
    return hypot(x, y) / sc.R[i]
end

function session_duration(D, tau_scale)
    return tau_scale * (20.0 + 30.0 * D)
end

t_manual = exit_time([30.0, 0.0], [0.2, 0.0], 60.0)

@assert isapprox(t_manual, 150.0; atol = 1e-10)

println("Проверочный пример: время выхода = ", t_manual, " с")

# CELL 4
# Ячейка 4. Генерация сцены

function make_scene(cfg, seed)
    rng = MersenneTwister(seed)
    n = cfg.n

    h = cfg.h_min .+
        (cfg.h_max - cfg.h_min) .* rand(rng, n)

    R = radius.(h)

    phi = 2π .* rand(rng, n)
    r = cfg.initial_radius .* R .* sqrt.(rand(rng, n))

    p = zeros(2, n)
    p[1, :] .= r .* cos.(phi)
    p[2, :] .= r .* sin.(phi)

    theta = 2π .* rand(rng, n)
    speed = cfg.speed_factor .* (0.15 .+ 0.10 .* rand(rng, n))

    v = zeros(2, n)
    v[1, :] .= speed .* cos.(theta)
    v[2, :] .= speed .* sin.(theta)

    u = rand(rng, n)
    p_low = (1.0 - cfg.p_high) / 2.0

    importance = [
        z < p_low ? 0.2 : (z < 2p_low ? 0.5 : 1.0)
        for z in u
    ]

    deadlines = [
        exit_time(p[:, i], v[:, i], R[i])
        for i in 1:n
    ]

    return (
        p = p,
        v = v,
        h = h,
        R = R,
        imp = importance,
        deadline = deadlines,
        seed = seed
    )
end

# Разные диапазоны seed для разных назначений.
CALIB_SEEDS = cfg.seed_base .+ (1:N_CALIB)
TEST_SEEDS = cfg.seed_base .+ (10_001:(10_000 + N_TEST))
DEMO_SEED = cfg.seed_base + 50_001

calib_scenes = [make_scene(cfg, sd) for sd in CALIB_SEEDS]
test_scenes = [make_scene(cfg, sd) for sd in TEST_SEEDS]
demo_scene = make_scene(cfg, DEMO_SEED)

println("Бортов в сцене: ", cfg.n)
println("Калибровочных сцен: ", length(calib_scenes))
println("Тестовых сцен: ", length(test_scenes))
println(
    "Время выхода в демонстрационной сцене, с: ",
    round.(demo_scene.deadline, digits = 1)
)

# CELL 5
# Ячейка 5. Функции принадлежности и вывод Сугено

function trapmf(x, a, b, c, d)
    @assert a <= b <= c <= d

    left = b > a ? (x - a) / (b - a) :
        (x >= b ? 1.0 : 0.0)

    right = d > c ? (d - x) / (d - c) :
        (x <= c ? 1.0 : 0.0)

    return clamp(min(left, right), 0.0, 1.0)
end

TERMS = [
    (0.0, 0.0, 0.2, 0.5),
    (0.2, 0.5, 0.5, 0.8),
    (0.5, 0.8, 1.0, 1.0)
]

function memberships(x)
    z = clamp(x, 0.0, 1.0)
    return [trapmf(z, term...) for term in TERMS]
end

function sugeno2(x, y, table)
    mx = memberships(x)
    my = memberships(y)

    numerator = 0.0
    denominator = 0.0

    for i in 1:3, j in 1:3
        activation = mx[i] * my[j]
        numerator += activation * table[i, j]
        denominator += activation
    end

    denominator > 0 || error("Ни одно нечёткое правило не активировано.")

    return numerator / denominator
end

# Строки: оставшееся время - малое, среднее, большое.
# Столбцы: важность - низкая, средняя, высокая.
# Выход: срочность.
UT = [
    0.70  0.85  1.00;
    0.30  0.50  0.70;
    0.00  0.20  0.40
]

# Строки: срочность - низкая, средняя, высокая.
# Столбцы: дальность - малая, средняя, большая.
# Выход: итоговый приоритет.
PT = [
    0.30  0.15  0.00;
    0.60  0.50  0.30;
    1.00  0.90  0.70
]

function p_fuzzy(tte, D, w)
    normalized_time = clamp(tte / TIME_SCALE, 0.0, 1.0)
    urgency = sugeno2(normalized_time, w, UT)
    return sugeno2(urgency, D, PT)
end

xs = range(0.0, 1.0, length = 401)

plt_mf = plot(
    xlabel = "Нормированное значение",
    ylabel = "Степень принадлежности",
    title = "Функции принадлежности",
    ylims = (-0.02, 1.05),
    legend = :topright
)

for (j, name) in enumerate(["Низкое", "Среднее", "Высокое"])
    plot!(
        plt_mf,
        xs,
        [memberships(x)[j] for x in xs],
        lw = 2,
        label = name
    )
end

display(plt_mf)
savefig(plt_mf, joinpath(OUTDIR, "01_memberships.png"))

# CELL 6
# Ячейка 6. Пять правил выбора

p_fifo(tte, D, w) = 0.0

p_nearest(tte, D, w) = -D
p_edf(tte, D, w) = -tte
p_importance(tte, D, w) = w

POLICIES = [
    (name = "FIFO", score = p_fifo),
    (name = "Ближайший", score = p_nearest),
    (name = "EDF", score = p_edf),
    (name = "Важность", score = p_importance),
    (name = "Нечёткий", score = p_fuzzy)
]

println("Правила:")
for policy in POLICIES
    println("- ", policy.name)
end

# CELL 7
# Ячейка 7. Последовательное обслуживание сцены

function run_policy(
    score,
    sc;
    tau_scale = 1.0,
    feasible_only = true,
    keep_log = false
)
    tau_scale >= 0 || error("Масштаб длительности не может быть отрицательным.")

    n = length(sc.h)

    attempted = falses(n)
    served = falses(n)

    wasted = 0
    wasted_time = 0.0
    busy_time = 0.0
    t = 0.0

    log = NamedTuple[]

    while true
        best_i = 0
        best_score = -Inf
        best_D = 0.0
        best_tau = 0.0

        for i in 1:n
            attempted[i] && continue

            tte = sc.deadline[i] - t
            tte > 0.0 || continue

            D = relative_distance(sc, i, t)
            tau = session_duration(D, tau_scale)

            if feasible_only && tau > tte + TIME_TOL
                continue
            end

            value = score(tte, D, sc.imp[i])
            isfinite(value) || error("Правило вернуло неконечный приоритет.")

            # Строгое сравнение сохраняет исходный номер при равенстве.
            if best_i == 0 || value > best_score
                best_i = i
                best_score = value
                best_D = D
                best_tau = tau
            end
        end

        # Нет кандидатов: по принятой модели ожидание не выполняется.
        best_i == 0 && break

        i = best_i
        finish = t + best_tau
        success = finish <= sc.deadline[i] + TIME_TOL

        attempted[i] = true
        served[i] = success

        busy_time += best_tau

        if !success
            wasted += 1
            wasted_time += best_tau
        end

        if keep_log
            push!(log, (
                id = i,
                start = t,
                finish = finish,
                deadline = sc.deadline[i],
                D = best_D,
                importance = sc.imp[i],
                priority = best_score,
                success = success
            ))
        end

        t = finish
    end

    return (
        fraction = mean(served),
        weighted = sum(sc.imp[served]) / sum(sc.imp),
        served_count = count(identity, served),
        attempted_count = count(identity, attempted),
        wasted = wasted,
        wasted_time = wasted_time,
        busy_time = busy_time,
        finish_time = t,
        served = served,
        attempted = attempted,
        log = log
    )
end

println("Функция моделирования загружена.")

# CELL 8
# Ячейка 8. Автоматические проверки корректности

function run_checks(sc)
    for i in eachindex(sc.h)
        te = sc.deadline[i]

        @assert te > 0.0

        p_exit = sc.p[:, i] .+ sc.v[:, i] .* te

        @assert isapprox(
            sqrt(sum(abs2, p_exit)),
            sc.R[i];
            rtol = 1e-10,
            atol = 1e-8
        )
    end

    for x in range(0.0, 1.0, length = 101)
        m = memberships(x)
        @assert sum(m) > 0.0
        @assert all(z -> 0.0 <= z <= 1.0, m)
    end

    for policy in POLICIES
        r = run_policy(
            policy.score,
            sc;
            tau_scale = 0.0,
            feasible_only = true,
            keep_log = true
        )

        @assert r.served_count == length(sc.h)
        @assert r.wasted == 0
        @assert isapprox(r.weighted, 1.0; atol = 1e-12)
        @assert r.finish_time == 0.0
    end

    for policy in POLICIES
        r = run_policy(
            policy.score,
            sc;
            tau_scale = 1.0,
            feasible_only = true,
            keep_log = true
        )

        @assert r.wasted == 0

        ids = [event.id for event in r.log]
        @assert length(ids) == length(unique(ids))

        for j in 2:length(r.log)
            @assert r.log[j].start >= r.log[j - 1].finish - TIME_TOL
        end
    end

    r = run_policy(
        p_edf,
        sc;
        tau_scale = 1.0,
        feasible_only = false,
        keep_log = true
    )

    ids = [event.id for event in r.log]
    @assert length(ids) == length(unique(ids))
    @assert r.attempted_count <= length(sc.h)

    println("Все автоматические проверки пройдены.")
end

run_checks(demo_scene)

# CELL 9
# Ячейка 9. Калибровка загрузки канала

function calibrate(
    scenes;
    target = 0.60,
    lower = 0.50,
    upper = 0.70
)
    grid = 10.0 .^ range(-2.0, 2.0, length = 49)

    values = [
        mean([
            run_policy(
                p_nearest,
                sc;
                tau_scale = k,
                feasible_only = true
            ).fraction
            for sc in scenes
        ])
        for k in grid
    ]

    # Уточнение вокруг лучшей точки.
    j = argmin(abs.(values .- target))

    left = grid[max(1, j - 1)]
    right = grid[min(length(grid), j + 1)]

    fine_grid = collect(range(left, right, length = 31))

    fine_values = [
        mean([
            run_policy(
                p_nearest,
                sc;
                tau_scale = k,
                feasible_only = true
            ).fraction
            for sc in scenes
        ])
        for k in fine_grid
    ]

    all_grid = vcat(collect(grid), fine_grid)
    all_values = vcat(values, fine_values)

    best = argmin(abs.(all_values .- target))
    scale = all_grid[best]
    fraction = all_values[best]

    if !(lower <= fraction <= upper)
        @warn "Целевой диапазон не достигнут" scale fraction
    end

    order = sortperm(all_grid)

    return (
        scale = scale,
        fraction = fraction,
        grid = all_grid[order],
        fractions = all_values[order]
    )
end

calibration = calibrate(calib_scenes)
TAU_SCALE = calibration.scale

@printf("Масштаб длительности k_tau = %.5f\n", TAU_SCALE)
@printf(
    "Доля обслуженных опорным методом на калибровке = %.3f\n",
    calibration.fraction
)

plt_calibration = plot(
    calibration.grid,
    calibration.fractions,
    marker = :circle,
    markersize = 3,
    lw = 1,
    xscale = :log10,
    xlabel = "Масштаб длительности сеанса",
    ylabel = "Средняя доля обслуженных",
    label = "Ближайший с фильтром",
    title = "Калибровка загрузки канала"
)

hline!(
    plt_calibration,
    [0.50, 0.70],
    color = :gray,
    ls = :dash,
    label = ["Нижняя граница" "Верхняя граница"]
)

display(plt_calibration)
savefig(plt_calibration, joinpath(OUTDIR, "02_calibration.png"))

open(joinpath(OUTDIR, "configuration.txt"), "w") do io
    println(io, "Julia = ", VERSION)
    println(io, "Configuration = ", cfg)
    println(io, "N_CALIB = ", N_CALIB)
    println(io, "N_TEST = ", N_TEST)
    println(io, "USE_FILTER = ", USE_FILTER)
    println(io, "TIME_SCALE = ", TIME_SCALE)
    println(io, "TAU_SCALE = ", TAU_SCALE)
    println(io, "Calibration fraction = ", calibration.fraction)
    println(io, "UT = ", UT)
    println(io, "PT = ", PT)
end

# CELL 10
# Ячейка 10. Траектории и индивидуальные зоны связи

function plot_scene(sc)
    angle = range(0.0, 2π, length = 241)

    plt = plot(
        xlabel = "x, км",
        ylabel = "y, км",
        title = "Начальные положения, траектории и зоны связи",
        aspect_ratio = :equal,
        legend = :topright,
        size = (850, 650)
    )

    for i in eachindex(sc.h)
        plot!(
            plt,
            sc.R[i] .* cos.(angle),
            sc.R[i] .* sin.(angle),
            color = :gray,
            alpha = 0.12,
            lw = 1,
            label = false
        )

        te = sc.deadline[i]
        x_end = sc.p[1, i] + sc.v[1, i] * te
        y_end = sc.p[2, i] + sc.v[2, i] * te

        plot!(
            plt,
            [sc.p[1, i], x_end],
            [sc.p[2, i], y_end],
            color = :steelblue,
            alpha = 0.45,
            lw = 1,
            label = false
        )
    end

    scatter!(
        plt,
        sc.p[1, :],
        sc.p[2, :],
        marker = :circle,
        marker_z = sc.imp,
        color = :viridis,
        clims = (0.2, 1.0),
        markersize = 6,
        colorbar_title = "Важность",
        label = "Борта"
    )

    scatter!(
        plt,
        [0.0],
        [0.0],
        marker = :utriangle,
        markersize = 12,
        markercolor = :red,
        markerstrokecolor = :black,
        markerstrokewidth = 1,
        label = "Станция"
    )

    for i in eachindex(sc.h)
        annotate!(
            plt,
            sc.p[1, i],
            sc.p[2, i] + 2.5,
            text(string(i), 7)
        )
    end

    return plt
end

plt_scene = plot_scene(demo_scene)
display(plt_scene)

savefig(
    plt_scene,
    joinpath(OUTDIR, "03_scene.png")
)

open(joinpath(OUTDIR, "demo_scene.csv"), "w") do io
    println(io, "id,x,y,vx,vy,h,R,importance,exit_time")

    for i in eachindex(demo_scene.h)
        println(io, join((
            i,
            demo_scene.p[1, i],
            demo_scene.p[2, i],
            demo_scene.v[1, i],
            demo_scene.v[2, i],
            demo_scene.h[i],
            demo_scene.R[i],
            demo_scene.imp[i],
            demo_scene.deadline[i]
        ), ","))
    end
end

# CELL 11
# Ячейка 11. Сравнение пяти методов на одной сцене

demo_results = [
    run_policy(
        policy.score,
        demo_scene;
        tau_scale = TAU_SCALE,
        feasible_only = USE_FILTER,
        keep_log = true
    )
    for policy in POLICIES
]

println("Результаты одной демонстрационной сцены:")
println("Метод          Доля    Взвешенная   Обслужено   Потеряно")

for (policy, r) in zip(POLICIES, demo_results)
    @printf(
        "%-12s   %.3f      %.3f        %3d         %3d\n",
        policy.name,
        r.fraction,
        r.weighted,
        r.served_count,
        r.wasted
    )
end

open(joinpath(OUTDIR, "demo_results.csv"), "w") do io
    println(io, "policy,fraction,weighted,served,wasted,wasted_time,busy_time")

    for (policy, r) in zip(POLICIES, demo_results)
        println(io, join((
            policy.name,
            r.fraction,
            r.weighted,
            r.served_count,
            r.wasted,
            r.wasted_time,
            r.busy_time
        ), ","))
    end
end

open(joinpath(OUTDIR, "demo_schedule.csv"), "w") do io
    println(io, "policy,id,start,finish,deadline,D,importance,priority,success")

    for (policy, r) in zip(POLICIES, demo_results)
        for event in r.log
            println(io, join((
                policy.name,
                event.id,
                event.start,
                event.finish,
                event.deadline,
                event.D,
                event.importance,
                event.priority,
                event.success
            ), ","))
        end
    end
end

# CELL 12
# Ячейка 12. Диаграмма Ганта

function plot_gantt(results, policies)
    plt = plot(
        xlabel = "Время, с",
        ylabel = "Правило обслуживания",
        title = "Последовательность сеансов",
        yticks = (
            collect(eachindex(policies)),
            [p.name for p in policies]
        ),
        ylims = (0.4, length(policies) + 0.6),
        size = (1100, 450),
        legend = :outertopright
    )

    plot!(plt, [NaN], [NaN], color = :seagreen, lw = 10, label = "Успех")
    plot!(plt, [NaN], [NaN], color = :firebrick, lw = 10, label = "Потеря")

    for (row, result) in enumerate(results)
        for event in result.log
            color = event.success ? :seagreen : :firebrick

            plot!(
                plt,
                [event.start, event.finish],
                [row, row],
                color = color,
                lw = 15,
                label = false
            )

            middle = (event.start + event.finish) / 2

            annotate!(
                plt,
                middle,
                row,
                text(string(event.id), 7, :white)
            )
        end
    end

    return plt
end

plt_gantt = plot_gantt(demo_results, POLICIES)
display(plt_gantt)
savefig(plt_gantt, joinpath(OUTDIR, "04_gantt.png"))

# CELL 13
# Ячейка 13. Сравнение на независимых тестовых сценах

function evaluate_scenes(scenes; tau_scale, feasible_only)
    m = length(scenes)
    k = length(POLICIES)

    fractions = zeros(m, k)
    weighted = zeros(m, k)
    wasted = zeros(m, k)
    wasted_time = zeros(m, k)

    for j in 1:k
        for s in 1:m
            r = run_policy(
                POLICIES[j].score,
                scenes[s];
                tau_scale = tau_scale,
                feasible_only = feasible_only
            )

            fractions[s, j] = r.fraction
            weighted[s, j] = r.weighted
            wasted[s, j] = r.wasted
            wasted_time[s, j] = r.wasted_time
        end
    end

    return (
        fractions = fractions,
        weighted = weighted,
        wasted = wasted,
        wasted_time = wasted_time
    )
end

test_results = evaluate_scenes(
    test_scenes;
    tau_scale = TAU_SCALE,
    feasible_only = USE_FILTER
)

println("Тестовые результаты: среднее ± выборочное СКО")
println("Число сцен: ", N_TEST)
println("Число бортов в каждой сцене: ", cfg.n)

for (j, policy) in enumerate(POLICIES)
    f = test_results.fractions[:, j]
    w = test_results.weighted[:, j]
    lost = test_results.wasted[:, j]

    @printf(
        "%-12s  доля %.3f ± %.3f;  взвешенная %.3f ± %.3f;  потери %.2f\n",
        policy.name,
        mean(f),
        std(f),
        mean(w),
        std(w),
        mean(lost)
    )
end

open(joinpath(OUTDIR, "test_results.csv"), "w") do io
    println(io, "scene,seed,policy,fraction,weighted,wasted,wasted_time")

    for s in 1:N_TEST, j in eachindex(POLICIES)
        println(io, join((
            s,
            TEST_SEEDS[s],
            POLICIES[j].name,
            test_results.fractions[s, j],
            test_results.weighted[s, j],
            test_results.wasted[s, j],
            test_results.wasted_time[s, j]
        ), ","))
    end
end

# CELL 14
# Ячейка 14. Графики средних результатов и разброса

names = [p.name for p in POLICIES]
positions = collect(eachindex(POLICIES))

fraction_means = vec(mean(test_results.fractions, dims = 1))
fraction_stds = vec(std(test_results.fractions, dims = 1))

weighted_means = vec(mean(test_results.weighted, dims = 1))
weighted_stds = vec(std(test_results.weighted, dims = 1))

plt_fraction = scatter(
    positions,
    fraction_means,
    yerror = fraction_stds,
    xticks = (positions, names),
    markersize = 6,
    xlabel = "Правило",
    ylabel = "Доля обслуженных",
    title = "Среднее ± СКО по тестовым сценам",
    label = false,
    ylims = (0.0, 1.05),
    xrotation = 20
)

plt_weighted = scatter(
    positions,
    weighted_means,
    yerror = weighted_stds,
    xticks = (positions, names),
    markersize = 6,
    xlabel = "Правило",
    ylabel = "Взвешенная доля",
    title = "Среднее ± СКО по тестовым сценам",
    label = false,
    ylims = (0.0, 1.05),
    xrotation = 20
)

plt_summary = plot(
    plt_fraction,
    plt_weighted,
    layout = (1, 2),
    size = (1100, 430)
)

display(plt_summary)
savefig(plt_summary, joinpath(OUTDIR, "05_test_summary.png"))

# CELL 15
# Ячейка 15. Парные разности: нечёткое правило минус остальные

function student_critical95(m)
    critical = Dict(
        10 => 2.262157,
        20 => 2.093024,
        30 => 2.045230,
        50 => 2.009575,
        100 => 1.984217
    )

    haskey(critical, m) || error(
        "Для этого числа сцен добавьте квантиль Стьюдента " *
        "или используйте N_TEST = 10, 20, 30, 50, 100."
    )

    return critical[m]
end

function paired_summary(a, b)
    @assert length(a) == length(b)
    m = length(a)
    @assert m >= 2

    d = a .- b
    average = mean(d)
    sd = std(d)
    se = sd / sqrt(m)
    halfwidth = student_critical95(m) * se

    return (
        differences = d,
        mean = average,
        sd = sd,
        se = se,
        lower = average - halfwidth,
        upper = average + halfwidth
    )
end

fuzzy_id = findfirst(p -> p.name == "Нечёткий", POLICIES)
edf_id = findfirst(p -> p.name == "EDF", POLICIES)

println("Парные разности: нечёткое правило минус базовое")
println("ДИ - отдельный 95%-й интервал средней разности.")

open(joinpath(OUTDIR, "paired_comparisons.csv"), "w") do io
    println(io, "metric,comparison,mean_difference,sd,se,ci_lower,ci_upper")

    for (metric_name, matrix) in (
        ("fraction", test_results.fractions),
        ("weighted", test_results.weighted)
    )
        println("\nПоказатель: ", metric_name)

        for j in eachindex(POLICIES)
            j == fuzzy_id && continue

            s = paired_summary(matrix[:, fuzzy_id], matrix[:, j])

            @printf(
                "Нечёткий - %-10s: %.4f; СКО %.4f; SE %.4f; ДИ [%.4f; %.4f]\n",
                POLICIES[j].name,
                s.mean,
                s.sd,
                s.se,
                s.lower,
                s.upper
            )

            println(io, join((
                metric_name,
                "Fuzzy minus " * POLICIES[j].name,
                s.mean,
                s.sd,
                s.se,
                s.lower,
                s.upper
            ), ","))
        end
    end
end

difference = (
    test_results.weighted[:, fuzzy_id] .-
    test_results.weighted[:, edf_id]
)

plt_paired = scatter(
    1:N_TEST,
    difference,
    xlabel = "Номер тестовой сцены",
    ylabel = "Взвешенная доля: нечёткий - EDF",
    label = "Парная разность",
    title = "Парное сравнение на одинаковых сценах"
)

hline!(plt_paired, [0.0], color = :gray, ls = :dash, label = "Нет различия")
hline!(
    plt_paired,
    [mean(difference)],
    color = :black,
    label = "Средняя разность"
)

display(plt_paired)
savefig(plt_paired, joinpath(OUTDIR, "06_paired_difference.png"))

# CELL 16
# Ячейка 16. Влияние фильтра заведомо неуспешных сеансов

results_without_filter = evaluate_scenes(
    test_scenes;
    tau_scale = TAU_SCALE,
    feasible_only = false
)

results_with_filter = evaluate_scenes(
    test_scenes;
    tau_scale = TAU_SCALE,
    feasible_only = true
)

println("Сравнение на одинаковых сценах:")
println("Метод         Доля без/с фильтром   Взвешенная без/с   Потери без/с")

for (j, policy) in enumerate(POLICIES)
    @printf(
        "%-12s  %.3f / %.3f          %.3f / %.3f          %.2f / %.2f\n",
        policy.name,
        mean(results_without_filter.fractions[:, j]),
        mean(results_with_filter.fractions[:, j]),
        mean(results_without_filter.weighted[:, j]),
        mean(results_with_filter.weighted[:, j]),
        mean(results_without_filter.wasted[:, j]),
        mean(results_with_filter.wasted[:, j])
    )
end

@assert all(results_with_filter.wasted .== 0.0)

open(joinpath(OUTDIR, "filter_comparison.csv"), "w") do io
    println(io, "policy,filter,fraction_mean,weighted_mean,wasted_mean")

    for (flag, results) in (
        (false, results_without_filter),
        (true, results_with_filter)
    )
        for (j, policy) in enumerate(POLICIES)
            println(io, join((
                policy.name,
                flag,
                mean(results.fractions[:, j]),
                mean(results.weighted[:, j]),
                mean(results.wasted[:, j])
            ), ","))
        end
    end
end

# CELL 17
# Ячейка 17. Чувствительность к длительности передачи

# Калибровка повторно не выполняется.

LOAD_FACTORS = [0.0, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00]

load_fraction = zeros(length(LOAD_FACTORS), length(POLICIES))
load_weighted = similar(load_fraction)

for (a, factor) in enumerate(LOAD_FACTORS)
    results = evaluate_scenes(
        test_scenes;
        tau_scale = TAU_SCALE * factor,
        feasible_only = USE_FILTER
    )

    load_fraction[a, :] .= vec(mean(results.fractions, dims = 1))
    load_weighted[a, :] .= vec(mean(results.weighted, dims = 1))
end

@assert all(isapprox.(load_fraction[1, :], 1.0; atol = 1e-12))
@assert all(isapprox.(load_weighted[1, :], 1.0; atol = 1e-12))

policy_colors = [
    :dodgerblue,
    :orangered,
    :seagreen,
    :mediumorchid,
    :darkgoldenrod
]

plt_load_fraction = plot(
    xlabel = "Множитель длительности сеанса",
    ylabel = "Средняя доля обслуженных",
    title = "Загрузка канала: доля обслуженных",
    ylims = (0.0, 1.05),
    xticks = LOAD_FACTORS,
    legend = :outerright,
    size = (1000, 450),
    titlefontsize = 12,
    guidefontsize = 10,
    tickfontsize = 9,
    legendfontsize = 9
)

for (j, policy) in enumerate(POLICIES)
    plot!(
        plt_load_fraction,
        LOAD_FACTORS,
        load_fraction[:, j],
        color = policy_colors[j],
        marker = :circle,
        markersize = 5,
        lw = 2,
        label = policy.name
    )
end

display(plt_load_fraction)

savefig(
    plt_load_fraction,
    joinpath(OUTDIR, "07a_load_fraction.png")
)

plt_load_weighted = plot(
    xlabel = "Множитель длительности сеанса",
    ylabel = "Средняя взвешенная доля",
    title = "Загрузка канала: взвешенная доля",
    ylims = (0.0, 1.05),
    xticks = LOAD_FACTORS,
    legend = :outerright,
    size = (1000, 450),
    titlefontsize = 12,
    guidefontsize = 10,
    tickfontsize = 9,
    legendfontsize = 9
)

for (j, policy) in enumerate(POLICIES)
    plot!(
        plt_load_weighted,
        LOAD_FACTORS,
        load_weighted[:, j],
        color = policy_colors[j],
        marker = :circle,
        markersize = 5,
        lw = 2,
        label = policy.name
    )
end

display(plt_load_weighted)

savefig(
    plt_load_weighted,
    joinpath(OUTDIR, "07b_load_weighted.png")
)

open(joinpath(OUTDIR, "load_sensitivity.csv"), "w") do io
    println(io, "duration_factor,policy,fraction_mean,weighted_mean")

    for a in eachindex(LOAD_FACTORS), j in eachindex(POLICIES)
        println(io, join((
            LOAD_FACTORS[a],
            POLICIES[j].name,
            load_fraction[a, j],
            load_weighted[a, j]
        ), ","))
    end
end

println("Расчёт выбранного варианта завершён.")
println("Графики сохранены отдельно:")
println(joinpath(OUTDIR, "07a_load_fraction.png"))
println(joinpath(OUTDIR, "07b_load_weighted.png"))

# Дополнительные расчёты заданий и экспорт проверок.
include(joinpath(@__DIR__, "exercises.jl"))
