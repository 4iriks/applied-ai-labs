# CELL 1
# Ячейка 1. Пакеты и общие настройки

using Random
using Statistics
using Printf
using LinearAlgebra
using Plots
using Plots.PlotMeasures
default(fontfamily="DejaVuSans", dpi=150, titlefontsize=11, guidefontsize=10,
        tickfontsize=9, legendfontsize=9, left_margin=7mm, right_margin=3mm,
        bottom_margin=5mm, top_margin=3mm)

VARIANT_ID = parse(Int, get(ENV, "AI_VARIANT", "6"))

EVAL_BUDGET = 6000

N_RUNS = 10

MAP_SIZE = 100.0

CHECK_TOL = 1e-9

OUTDIR = get(ENV, "LAB_OUTPUT", joinpath(@__DIR__, "results"))
mkpath(OUTDIR)

println("Julia: ", VERSION)
println("Вариант: ", VARIANT_ID)
println("Бюджет каждого алгоритма: ", EVAL_BUDGET)
println("Число повторений: ", N_RUNS)
println("Каталог результатов: ", abspath(OUTDIR))

# CELL 2
# Ячейка 2. Тридцать вариантов исходных данных

VARIANTS = [
    (
        id = 1 + (a - 1) + 5 * (b - 1) + 15 * (c - 1),
        n = [15, 18, 20, 22, 25][a],
        rho = [0.20, 0.35, 0.65][b],
        mutation = [0.10, 0.25][c],
        cooling = [0.9990, 0.9995][c]
    )
    for a in 1:5, b in 1:3, c in 1:2
]

VARIANTS = sort(vec(VARIANTS), by = v -> v.id)

@assert length(VARIANTS) == 30
@assert [v.id for v in VARIANTS] == collect(1:30)
@assert 1 <= VARIANT_ID <= 30

cfg = VARIANTS[VARIANT_ID]

N_CITIES = cfg.n
DATA_SEED = 30_000 + 100 * VARIANT_ID
DEMO_SEED = 40_000 + 100 * VARIANT_ID

ACO_PARAMS = (
    ants = 30,
    alpha = 1.0,
    beta = 3.0,
    rho = cfg.rho,
    Q = 100.0,
    tau_min = 1e-4,
    tau_max = 10.0
)

GA_PARAMS = (
    population = 40,
    tournament = 3,
    crossover = 0.90,
    mutation = cfg.mutation,
    elite = 2
)

SA_PARAMS = (
    cooling = cfg.cooling,
    initial_acceptance = 0.80,
    minimum_ratio = 1e-6
)

println("Тридцать вариантов исходных данных:")
println(" №   Города    rho     p_mut    cooling")

for v in VARIANTS
    @printf(
        "%2d     %2d     %.2f     %.2f     %.4f\n",
        v.id,
        v.n,
        v.rho,
        v.mutation,
        v.cooling
    )
end

println("\nВыбранный вариант: ", cfg)
println("Seed координат: ", DATA_SEED)
println("Seed демонстрационного запуска: ", DEMO_SEED)
println("ACO: ", ACO_PARAMS)
println("GA:  ", GA_PARAMS)
println("SA:  ", SA_PARAMS)

open(joinpath(OUTDIR, "variants.csv"), "w") do io
    println(io, "variant,n,rho,mutation,cooling,data_seed,demo_seed")

    for v in VARIANTS
        println(io, join((
            v.id,
            v.n,
            v.rho,
            v.mutation,
            v.cooling,
            30_000 + 100 * v.id,
            40_000 + 100 * v.id
        ), ","))
    end
end

open(joinpath(OUTDIR, "configuration.txt"), "w") do io
    println(io, "Julia = ", VERSION)
    println(io, "Variant = ", cfg)
    println(io, "MAP_SIZE = ", MAP_SIZE)
    println(io, "DATA_SEED = ", DATA_SEED)
    println(io, "DEMO_SEED = ", DEMO_SEED)
    println(io, "EVAL_BUDGET = ", EVAL_BUDGET)
    println(io, "N_RUNS = ", N_RUNS)
    println(io, "ACO = ", ACO_PARAMS)
    println(io, "GA = ", GA_PARAMS)
    println(io, "SA = ", SA_PARAMS)
end

println("\nТаблица вариантов сохранена: ",
    joinpath(OUTDIR, "variants.csv"))

# CELL 3
# Ячейка 3. Общие функции задачи TSP

function make_cities(n; seed, map_size = 100.0)
    n >= 3 || error("Для данной реализации требуется не менее трёх городов.")
    map_size > 0 || error("Размер области должен быть положительным.")

    rng = MersenneTwister(seed)
    return map_size .* rand(rng, 2, n)
end

function distance_matrix(cities)
    size(cities, 1) == 2 || error("Ожидается матрица координат размера 2 × N.")

    n = size(cities, 2)
    D = zeros(n, n)

    for i in 1:n
        for j in (i + 1):n
            d = norm(cities[:, i] - cities[:, j])
            D[i, j] = d
            D[j, i] = d
        end
    end

    return D
end

function check_distance_matrix(D)
    n, m = size(D)

    @assert n == m
    @assert n >= 3
    @assert all(isfinite, D)
    @assert isapprox(D, D'; atol = 1e-12, rtol = 1e-12)

    for i in 1:n
        @assert D[i, i] == 0.0
        for j in (i + 1):n
            @assert D[i, j] > 0.0
        end
    end

    return true
end

function is_valid_tour(route, n)
    return (
        length(route) == n &&
        route[1] == 1 &&
        sort(route) == collect(1:n)
    )
end

function random_tour(n, rng)
    return vcat(1, randperm(rng, n - 1) .+ 1)
end

function tour_length(route, D)
    n = length(route)
    total = 0.0

    for k in 1:(n - 1)
        total += D[route[k], route[k + 1]]
    end

    total += D[route[end], route[1]]
    return total
end

function nearest_neighbor_tour(D; start = 1)
    n = size(D, 1)
    route = Int[start]
    visited = falses(n)
    visited[start] = true

    for _ in 2:n
        current = route[end]
        best_city = 0
        best_distance = Inf

        for j in 1:n
            if !visited[j] && D[current, j] < best_distance
                best_city = j
                best_distance = D[current, j]
            end
        end

        push!(route, best_city)
        visited[best_city] = true
    end

    return route
end

println("Общие функции TSP загружены.")

# CELL 4
# Ячейка 4. Операторы над маршрутами

function random_segment(n, rng)
    n >= 3 || error("Недостаточно городов для выбора участка.")

    a = rand(rng, 2:n)
    b = rand(rng, 2:n)

    while b == a
        b = rand(rng, 2:n)
    end

    return minmax(a, b)
end

function ox_crossover(parent1, parent2, rng)
    n = length(parent1)

    @assert length(parent2) == n
    @assert is_valid_tour(parent1, n)
    @assert is_valid_tour(parent2, n)

    left, right = random_segment(n, rng)

    child = zeros(Int, n)
    child[1] = 1
    child[left:right] .= parent1[left:right]

    used = falses(n)
    used[1] = true
    used[parent1[left:right]] .= true

    # Циклический просмотр позиций после правой границы участка.
    positions = vcat(
        collect((right + 1):n),
        collect(2:right)
    )

    empty_positions = [k for k in positions if child[k] == 0]
    genes = [parent2[k] for k in positions if !used[parent2[k]]]

    @assert length(empty_positions) == length(genes)

    for (position, gene) in zip(empty_positions, genes)
        child[position] = gene
    end

    return child
end

function inversion_mutation!(route, rng)
    left, right = random_segment(length(route), rng)
    reverse!(route, left, right)
    return route
end

function swap_mutation!(route, rng)
    a, b = random_segment(length(route), rng)
    route[a], route[b] = route[b], route[a]
    return route
end

function two_opt_neighbor(route, rng)
    candidate = copy(route)
    inversion_mutation!(candidate, rng)
    return candidate
end

function tournament_index(costs, tournament_size, rng)
    best = rand(rng, eachindex(costs))

    for _ in 2:tournament_size
        candidate = rand(rng, eachindex(costs))

        if costs[candidate] < costs[best]
            best = candidate
        end
    end

    return best
end

println("OX, мутации и ход 2-opt загружены.")

# CELL 5
# Ячейка 5. Муравьиный алгоритм ACO

function construct_ant_tour(D, pheromone, alpha, beta, rng)
    n = size(D, 1)

    route = Vector{Int}(undef, n)
    route[1] = 1

    visited = falses(n)
    visited[1] = true

    for position in 2:n
        current = route[position - 1]
        candidates = findall(.!visited)

        log_weights = [
            alpha * log(pheromone[current, j]) -
            beta * log(D[current, j])
            for j in candidates
        ]

        log_weights .-= maximum(log_weights)
        weights = exp.(log_weights)

        threshold = rand(rng) * sum(weights)
        cumulative = 0.0
        chosen = candidates[end]

        for k in eachindex(candidates)
            cumulative += weights[k]

            if threshold < cumulative
                chosen = candidates[k]
                break
            end
        end

        route[position] = chosen
        visited[chosen] = true
    end

    return route
end

function deposit_pheromone!(pheromone, route, amount)
    n = length(route)

    for k in 1:n
        i = route[k]
        j = route[k == n ? 1 : k + 1]

        pheromone[i, j] += amount
        pheromone[j, i] += amount
    end

    return pheromone
end

function solve_aco(
    D;
    seed,
    budget,
    initial_route,
    ants = 30,
    alpha = 1.0,
    beta = 3.0,
    rho = 0.35,
    Q = 100.0,
    tau_min = 1e-4,
    tau_max = 10.0
)
    n = size(D, 1)

    @assert budget >= 1
    @assert ants >= 1
    @assert alpha >= 0.0
    @assert beta >= 0.0
    @assert 0.0 < rho < 1.0
    @assert Q > 0.0
    @assert 0.0 < tau_min <= tau_max
    @assert is_valid_tour(initial_route, n)

    rng = MersenneTwister(seed)

    pheromone = fill(
        clamp(1.0, tau_min, tau_max),
        n,
        n
    )

    best_route = copy(initial_route)
    best_length = tour_length(best_route, D)

    evaluations = 1
    iteration = 0

    history_eval = Int[evaluations]
    history_iter = Int[iteration]
    history_best = Float64[best_length]

    while evaluations < budget
        # Последняя группа может быть меньше ants.
        colony_size = min(ants, budget - evaluations)

        colony_routes = Vector{Vector{Int}}(
            undef, colony_size
        )

        colony_lengths = Vector{Float64}(
            undef, colony_size
        )

        for ant in 1:colony_size
            route = construct_ant_tour(
                D,
                pheromone,
                alpha,
                beta,
                rng
            )

            cost = tour_length(route, D)
            evaluations += 1

            colony_routes[ant] = route
            colony_lengths[ant] = cost

            if cost < best_length
                best_route = copy(route)
                best_length = cost
            end
        end

        pheromone .*= (1.0 - rho)

        for ant in 1:colony_size
            deposit_pheromone!(
                pheromone,
                colony_routes[ant],
                Q / colony_lengths[ant]
            )
        end

        pheromone .= clamp.(
            pheromone,
            tau_min,
            tau_max
        )

        iteration += 1

        push!(history_eval, evaluations)
        push!(history_iter, iteration)
        push!(history_best, best_length)
    end

    return (
        route = best_route,
        length = best_length,
        evaluations = evaluations,
        iterations = iteration,
        history_eval = history_eval,
        history_iter = history_iter,
        history_best = history_best,
        pheromone = pheromone
    )
end

println("ACO загружен: определены все три функции.")

# CELL 6
# Ячейка 6. Генетический алгоритм

function solve_ga(
    D;
    seed,
    budget,
    initial_route,
    population = 40,
    tournament = 3,
    crossover = 0.90,
    mutation = 0.20,
    elite = 2
)
    n = size(D, 1)

    @assert population >= 2
    @assert budget >= population
    @assert 1 <= elite < population
    @assert tournament >= 1
    @assert 0.0 <= crossover <= 1.0
    @assert 0.0 <= mutation <= 1.0
    @assert is_valid_tour(initial_route, n)

    rng = MersenneTwister(seed)

    routes = [copy(initial_route)]
    costs = Float64[tour_length(initial_route, D)]

    evaluations = 1
    generation = 0

    best_route = copy(initial_route)
    best_length = costs[1]

    history_eval = Int[evaluations]
    history_iter = Int[generation]
    history_best = Float64[best_length]

    for _ in 2:population
        route = random_tour(n, rng)
        cost = tour_length(route, D)

        push!(routes, route)
        push!(costs, cost)
        evaluations += 1

        if cost < best_length
            best_route = copy(route)
            best_length = cost
        end
    end

    # Поколение 0: завершено формирование начальной популяции.
    push!(history_eval, evaluations)
    push!(history_iter, generation)
    push!(history_best, best_length)

    while evaluations < budget
        order = sortperm(costs)

        next_routes = [
            copy(routes[order[k]])
            for k in 1:elite
        ]

        next_costs = [
            costs[order[k]]
            for k in 1:elite
        ]

        while length(next_routes) < population && evaluations < budget
            i1 = tournament_index(costs, tournament, rng)
            i2 = tournament_index(costs, tournament, rng)

            child = if rand(rng) < crossover
                ox_crossover(routes[i1], routes[i2], rng)
            else
                copy(routes[i1])
            end

            if rand(rng) < mutation
                inversion_mutation!(child, rng)
            end

            cost = tour_length(child, D)
            evaluations += 1

            push!(next_routes, child)
            push!(next_costs, cost)

            if cost < best_length
                best_route = copy(child)
                best_length = cost
            end
        end

        generation += 1

        push!(history_eval, evaluations)
        push!(history_iter, generation)
        push!(history_best, best_length)

        # Последнее поколение может быть неполным из-за бюджета.
        if length(next_routes) < population
            break
        end

        routes = next_routes
        costs = next_costs
    end

    return (
        route = best_route,
        length = best_length,
        evaluations = evaluations,
        iterations = generation,
        history_eval = history_eval,
        history_iter = history_iter,
        history_best = history_best
    )
end

println("GA загружен.")

# CELL 7
# Ячейка 7. Имитация отжига

function solve_sa(
    D;
    seed,
    budget,
    initial_route,
    cooling = 0.9990,
    initial_acceptance = 0.80,
    minimum_ratio = 1e-6
)
    n = size(D, 1)

    @assert budget >= 2
    @assert 0.0 < cooling < 1.0
    @assert 0.0 < initial_acceptance < 1.0
    @assert 0.0 < minimum_ratio <= 1.0
    @assert is_valid_tour(initial_route, n)

    rng = MersenneTwister(seed)

    current_route = copy(initial_route)
    current_length = tour_length(current_route, D)

    best_route = copy(current_route)
    best_length = current_length

    evaluations = 1
    iteration = 0

    history_eval = Int[evaluations]
    history_iter = Int[iteration]
    history_best = Float64[best_length]

    positive_deltas = Float64[]

    # Не более 5 % бюджета на определение масштаба температуры.
    probe_count = min(50, max(1, budget ÷ 20), budget - 1)

    for _ in 1:probe_count
        candidate = two_opt_neighbor(current_route, rng)
        candidate_length = tour_length(candidate, D)

        evaluations += 1
        iteration += 1

        delta = candidate_length - current_length

        if delta > 0.0
            push!(positive_deltas, delta)
        end

        if candidate_length < best_length
            best_route = copy(candidate)
            best_length = candidate_length
        end

        push!(history_eval, evaluations)
        push!(history_iter, iteration)
        push!(history_best, best_length)
    end

    # При отсутствии ухудшающих проб используется масштаб длины.
    typical_delta = isempty(positive_deltas) ?
        current_length / n : mean(positive_deltas)

    T0 = max(-typical_delta / log(initial_acceptance), eps(Float64))
    Tmin = max(T0 * minimum_ratio, eps(Float64))
    temperature = T0

    while evaluations < budget
        candidate = two_opt_neighbor(current_route, rng)
        candidate_length = tour_length(candidate, D)

        evaluations += 1
        iteration += 1

        delta = candidate_length - current_length

        accept = (
            delta <= 0.0 ||
            rand(rng) < exp(-delta / temperature)
        )

        if accept
            current_route = candidate
            current_length = candidate_length
        end

        if candidate_length < best_length
            best_route = copy(candidate)
            best_length = candidate_length
        end

        temperature = max(Tmin, cooling * temperature)

        push!(history_eval, evaluations)
        push!(history_iter, iteration)
        push!(history_best, best_length)
    end

    return (
        route = best_route,
        length = best_length,
        evaluations = evaluations,
        iterations = iteration,
        history_eval = history_eval,
        history_iter = history_iter,
        history_best = history_best,
        initial_temperature = T0,
        final_temperature = temperature
    )
end

println("SA загружен.")

# CELL 8
# Ячейка 8. Точное решение небольшой TSP

function held_karp_length(D)
    n = size(D, 1)

    3 <= n <= 16 || error(
        "Контрольный точный решатель предназначен для 3-16 городов."
    )

    m = n - 1
    state_count = 1 << m

    dp = fill(Inf, state_count, m)

    for j in 1:m
        mask = 1 << (j - 1)
        dp[mask + 1, j] = D[1, j + 1]
    end

    for mask in 1:(state_count - 1)
        for j in 1:m
            bit_j = 1 << (j - 1)

            (mask & bit_j) == 0 && continue

            previous_mask = mask ⊻ bit_j
            previous_mask == 0 && continue

            best = Inf

            for k in 1:m
                bit_k = 1 << (k - 1)

                (previous_mask & bit_k) == 0 && continue

                candidate = (
                    dp[previous_mask + 1, k] +
                    D[k + 1, j + 1]
                )

                best = min(best, candidate)
            end

            dp[mask + 1, j] = best
        end
    end

    full_mask = state_count - 1

    return minimum(
        dp[full_mask + 1, j] + D[j + 1, 1]
        for j in 1:m
    )
end

println("Точный контрольный решатель загружен.")

# CELL 9
# Ячейка 9. Автоматические проверки корректности

function check_solver_result(result, D, budget)
    n = size(D, 1)
    tolerance = 1e-9

    @assert is_valid_tour(result.route, n) "Некорректный маршрут."
    @assert result.evaluations == budget "Нарушен бюджет вычислений."

    @assert isapprox(
        result.length,
        tour_length(result.route, D);
        atol = tolerance,
        rtol = tolerance
    ) "Длина не соответствует возвращённому маршруту."

    @assert length(result.history_eval) ==
        length(result.history_best) "Ошибка размера истории оценок."

    @assert length(result.history_iter) ==
        length(result.history_best) "Ошибка размера истории итераций."

    @assert result.history_eval[1] == 1
    @assert result.history_eval[end] == budget
    @assert all(diff(result.history_eval) .> 0)
    @assert all(diff(result.history_iter) .>= 0)

    scaled_tolerance = tolerance * max(1.0, result.length)

    @assert all(
        diff(result.history_best) .<= scaled_tolerance
    ) "Лучшая найденная длина не должна увеличиваться."

    @assert isapprox(
        result.history_best[end],
        result.length;
        atol = tolerance,
        rtol = tolerance
    ) "Последняя точка истории не совпадает с результатом."

    @assert all(isfinite, result.history_best)

    return true
end

function run_automatic_checks()
    required = (
        (:make_cities, 3),
        (:distance_matrix, 3),
        (:check_distance_matrix, 3),
        (:is_valid_tour, 3),
        (:random_tour, 3),
        (:tour_length, 3),
        (:ox_crossover, 4),
        (:inversion_mutation!, 4),
        (:swap_mutation!, 4),
        (:two_opt_neighbor, 4),
        (:tournament_index, 4),
        (:construct_ant_tour, 5),
        (:deposit_pheromone!, 5),
        (:solve_aco, 5),
        (:solve_ga, 6),
        (:solve_sa, 7),
        (:held_karp_length, 8)
    )

    missing = [
        "Функция $(name): выполните ячейку $(cell)."
        for (name, cell) in required
        if !isdefined(Main, name)
    ]

    if !isempty(missing)
        error(
            "Не выполнены необходимые определения:\n" *
            join(missing, "\n") *
            "\nПосле этого повторно запустите ячейку 9."
        )
    end

    println("1. Проверка задачи на квадрате")

    square = [
        0.0 1.0 1.0 0.0;
        0.0 0.0 1.0 1.0
    ]

    Dsquare = distance_matrix(square)
    check_distance_matrix(Dsquare)

    @assert isapprox(
        tour_length([1, 2, 3, 4], Dsquare),
        4.0;
        atol = 1e-12
    )

    @assert isapprox(
        held_karp_length(Dsquare),
        4.0;
        atol = 1e-12
    )

    println("   Пройдено.")

    println("2. Проверка OX, мутаций и сохранности родителей")

    rng = MersenneTwister(12345)

    for n in (3, 4, 9, 20)
        for _ in 1:100
            parent1 = random_tour(n, rng)
            parent2 = random_tour(n, rng)

            saved1 = copy(parent1)
            saved2 = copy(parent2)

            child = ox_crossover(parent1, parent2, rng)

            @assert is_valid_tour(child, n)
            @assert parent1 == saved1
            @assert parent2 == saved2

            inversion_mutation!(child, rng)
            @assert is_valid_tour(child, n)

            swap_mutation!(child, rng)
            @assert is_valid_tour(child, n)

            neighbor = two_opt_neighbor(parent1, rng)

            @assert is_valid_tour(neighbor, n)
            @assert parent1 == saved1
        end
    end

    println("   Пройдено.")

    println("3. Проверка ACO, GA и SA на задаче из 9 городов")

    test_cities = make_cities(9; seed = 222)
    test_D = distance_matrix(test_cities)
    check_distance_matrix(test_D)

    initial = random_tour(9, MersenneTwister(333))
    initial_copy = copy(initial)
    budget = 1200

    results = [
        (
            name = "ACO",
            result = solve_aco(
                test_D;
                seed = 101,
                budget = budget,
                initial_route = initial,
                ants = 12
            )
        ),
        (
            name = "GA",
            result = solve_ga(
                test_D;
                seed = 102,
                budget = budget,
                initial_route = initial,
                population = 24,
                elite = 2
            )
        ),
        (
            name = "SA",
            result = solve_sa(
                test_D;
                seed = 103,
                budget = budget,
                initial_route = initial
            )
        )
    ]

    optimum = held_karp_length(test_D)

    @printf("\nТочная оптимальная длина: %.6f\n", optimum)
    println("Метод      Длина        Отклонение       Вычисления")

    for item in results
        result = item.result

        check_solver_result(result, test_D, budget)

        @assert result.length >= (
            optimum - 1e-9 * max(1.0, optimum)
        ) "Получена длина меньше точного оптимума."

        gap = 100.0 * (result.length / optimum - 1.0)

        @printf(
            "%-5s    %10.6f     %8.3f %%       %d\n",
            item.name,
            result.length,
            gap,
            result.evaluations
        )
    end

    @assert initial == initial_copy "Изменён исходный маршрут."

    println("\nВсе автоматические проверки пройдены.")
    println("Нахождение точного оптимума метаэвристиками не обязательно.")

    return true
end

checks_passed = Base.invokelatest(run_automatic_checks)

# CELL 10
# Ячейка 10. Подготовка основной задачи

cities = make_cities(
    N_CITIES;
    seed = DATA_SEED,
    map_size = MAP_SIZE
)

D = distance_matrix(cities)
check_distance_matrix(D)

initial_route = random_tour(
    N_CITIES,
    MersenneTwister(DEMO_SEED)
)

@assert is_valid_tour(initial_route, N_CITIES)

initial_length = tour_length(initial_route, D)

println("Вариант: ", VARIANT_ID)
println("Число городов: ", N_CITIES)
println("Seed координат: ", DATA_SEED)
println("Размер матрицы расстояний: ", size(D))

println("\nОбщий стартовый маршрут:")
println(join(vcat(initial_route, initial_route[1]), " → "))

@printf("\nДлина стартового маршрута: %.3f\n", initial_length)

mkpath(OUTDIR)

open(joinpath(OUTDIR, "cities.csv"), "w") do io
    println(io, "id,x,y")

    for i in 1:N_CITIES
        println(io, join((
            i,
            cities[1, i],
            cities[2, i]
        ), ","))
    end
end

open(joinpath(OUTDIR, "distance_matrix.csv"), "w") do io
    println(io, "city," * join(1:N_CITIES, ","))

    for i in 1:N_CITIES
        println(
            io,
            string(i) * "," * join(D[i, :], ",")
        )
    end
end

open(joinpath(OUTDIR, "initial_route.txt"), "w") do io
    println(io, "Route: ", join(initial_route, ","))
    println(io, "Length: ", initial_length)
end

println("\nИсходные данные подготовлены.")
println("Каталог результатов: ", abspath(OUTDIR))

# CELL 11
# Ячейка 11. Сравнительный запуск трёх алгоритмов

DEMO_BUDGET = EVAL_BUDGET

DEMO_ACO_ANTS = ACO_PARAMS.ants
DEMO_ACO_ALPHA = ACO_PARAMS.alpha
DEMO_ACO_BETA = ACO_PARAMS.beta
DEMO_ACO_RHO = ACO_PARAMS.rho

DEMO_GA_POPULATION = GA_PARAMS.population
DEMO_GA_ELITE = GA_PARAMS.elite

initial_route_before = copy(initial_route)

println("Запуск алгоритмов...")
println("Число городов: ", size(D, 1))
println("Бюджет каждого алгоритма: ", DEMO_BUDGET)

time_aco = @elapsed begin
    result_aco = Base.invokelatest(
        solve_aco,
        D;
        seed = DEMO_SEED,
        budget = DEMO_BUDGET,
        initial_route = copy(initial_route),
        ants = DEMO_ACO_ANTS,
        alpha = DEMO_ACO_ALPHA,
        beta = DEMO_ACO_BETA,
        rho = DEMO_ACO_RHO
    )
end

println("ACO завершён.")

time_ga = @elapsed begin
    result_ga = Base.invokelatest(
        solve_ga,
        D;
        seed = DEMO_SEED,
        budget = DEMO_BUDGET,
        initial_route = copy(initial_route),
        population = DEMO_GA_POPULATION,
        elite = DEMO_GA_ELITE, mutation = GA_PARAMS.mutation,
        tournament = GA_PARAMS.tournament, crossover = GA_PARAMS.crossover
    )
end

println("GA завершён.")

time_sa = @elapsed begin
    result_sa = Base.invokelatest(
        solve_sa,
        D;
        seed = DEMO_SEED,
        budget = DEMO_BUDGET,
        initial_route = copy(initial_route),
        cooling = SA_PARAMS.cooling, initial_acceptance = SA_PARAMS.initial_acceptance,
        minimum_ratio = SA_PARAMS.minimum_ratio
    )
end

println("SA завершён.")

for result in (result_aco, result_ga, result_sa)
    Base.invokelatest(
        check_solver_result,
        result,
        D,
        DEMO_BUDGET
    )
end

@assert initial_route == initial_route_before """
Исходный маршрут был изменён.
"""

demo_results = [
    (name = "ACO", result = result_aco, seconds = time_aco),
    (name = "GA",  result = result_ga,  seconds = time_ga),
    (name = "SA",  result = result_sa,  seconds = time_sa)
]

println("\nРезультаты демонстрационного запуска:")
@printf(
    "%-6s %14s %14s %12s %12s\n",
    "Метод",
    "Длина",
    "Улучшение, %",
    "Время, с",
    "Вычисления"
)

for item in demo_results
    improvement = 100.0 * (
        initial_length - item.result.length
    ) / initial_length

    @printf(
        "%-6s %14.6f %14.3f %12.4f %12d\n",
        item.name,
        item.result.length,
        improvement,
        item.seconds,
        item.result.evaluations
    )
end

best_index = argmin([
    item.result.length for item in demo_results
])

best_demo = demo_results[best_index]

println("\nЛучший результат этого запуска: ", best_demo.name)
@printf("Длина маршрута: %.6f\n", best_demo.result.length)

println("\nЛучший маршрут с возвратом в начальный город:")
println(
    join(
        vcat(
            best_demo.result.route,
            best_demo.result.route[1]
        ),
        " → "
    )
)

println("\nПроверки результатов пройдены.")

# CELL 12
# Ячейка 12. Визуализация маршрутов ACO, GA и SA

route_colors = [:dodgerblue, :darkorange, :seagreen]

route_plots = map(eachindex(demo_results)) do index
    item = demo_results[index]
    route = item.result.route

    closed_route = vcat(route, route[1])

    route_x = cities[1, closed_route]
    route_y = cities[2, closed_route]

    title_text = @sprintf(
        "%s | L = %.6f",
        item.name,
        item.result.length
    )

    p = plot(
        route_x,
        route_y;
        color = route_colors[index],
        linewidth = 2,
        label = "",
        xlabel = "x",
        ylabel = "y",
        title = title_text,
        aspect_ratio = :equal,
        legend = false
    )

    scatter!(
        p,
        cities[1, :],
        cities[2, :];
        color = route_colors[index],
        markersize = 5,
        label = ""
    )

    start_city = route[1]

    scatter!(
        p,
        [cities[1, start_city]],
        [cities[2, start_city]];
        color = :red,
        markersize = 8,
        label = ""
    )

    for city in 1:size(cities, 2)
        annotate!(
            p,
            cities[1, city],
            cities[2, city] + 1.5,
            text(string(city), 8)
        )
    end

    p
end

plt_routes = plot(
    route_plots...;
    layout = (1, 3),
    size = (1500, 500)
)

display(plt_routes)

mkpath(OUTDIR)

routes_figure_path = joinpath(
    OUTDIR,
    "02_routes_comparison.png"
)

savefig(plt_routes, routes_figure_path)

println("График маршрутов сохранён:")
println(abspath(routes_figure_path))

best_length_demo = minimum(
    item.result.length for item in demo_results
)

equivalent_methods = [
    item.name
    for item in demo_results
    if isapprox(
        item.result.length,
        best_length_demo;
        atol = 1e-8,
        rtol = 1e-10
    )
]

println(
    "\nМетоды с практически одинаковой лучшей длиной: ",
    join(equivalent_methods, ", ")
)

println(
    "Совпадение длин само по себе не доказывает ",
    "глобальную оптимальность маршрутов."
)

# CELL 13
# Ячейка 13. График сходимости ACO, GA и SA

convergence_colors = [:dodgerblue, :darkorange, :seagreen]

plt_convergence = plot(
    ;
    xlabel = "Route evaluations",
    ylabel = "Best route length",
    title = "ACO, GA and SA convergence",
    legend = :topright,
    size = (1000, 600)
)

for (index, item) in enumerate(demo_results)
    evaluations = item.result.history_eval
    best_lengths = item.result.history_best

    @assert length(evaluations) == length(best_lengths)
    @assert !isempty(evaluations)
    @assert issorted(evaluations)

    plot!(
        plt_convergence,
        evaluations,
        best_lengths;
        label = item.name,
        color = convergence_colors[index],
        linewidth = 2,
        seriestype = :steppost
    )
end

display(plt_convergence)

convergence_path = joinpath(
    OUTDIR,
    "03_convergence.png"
)

savefig(plt_convergence, convergence_path)

println("График сходимости сохранён:")
println(abspath(convergence_path))

for item in demo_results
    history_path = joinpath(
        OUTDIR,
        "history_$(lowercase(item.name)).csv"
    )

    open(history_path, "w") do io
        println(io, "evaluations,best_length")

        for (evaluations, best_length) in zip(
            item.result.history_eval,
            item.result.history_best
        )
            println(io, evaluations, ",", best_length)
        end
    end
end

println("Истории сходимости сохранены в CSV.")

reference_length = minimum(
    item.result.length for item in demo_results
)

target_length = 1.01 * reference_length

@printf(
    "\nЛучшая найденная длина: %.6f\n",
    reference_length
)

@printf(
    "Порог сравнения: не более %.6f (на 1%% выше)\n",
    target_length
)

println("\nПервое достижение порога в записанной истории:")
@printf("%-8s %20s\n", "Метод", "Вычисления")

for item in demo_results
    first_hit = findfirst(
        value -> value <= target_length,
        item.result.history_best
    )

    if isnothing(first_hit)
        @printf("%-8s %20s\n", item.name, "не достигнут")
    else
        @printf(
            "%-8s %20d\n",
            item.name,
            item.result.history_eval[first_hit]
        )
    end
end

# CELL 14
# Ячейка 14. Серия запусков ACO, GA и SA

using Statistics

N_REPEATS = N_RUNS
experiment_seeds = [DEMO_SEED + k for k in 1:N_REPEATS]

function run_tsp_experiment(method, seed)
    result = nothing

    seconds = @elapsed begin
        if method == "ACO"
            result = Base.invokelatest(
                solve_aco,
                D;
                seed = seed,
                budget = DEMO_BUDGET,
                initial_route = copy(initial_route),
                ants = DEMO_ACO_ANTS,
                alpha = DEMO_ACO_ALPHA,
                beta = DEMO_ACO_BETA,
                rho = DEMO_ACO_RHO
            )

        elseif method == "GA"
            result = Base.invokelatest(
                solve_ga,
                D;
                seed = seed,
                budget = DEMO_BUDGET,
                initial_route = copy(initial_route),
                population = DEMO_GA_POPULATION,
                elite = DEMO_GA_ELITE, mutation = GA_PARAMS.mutation,
        tournament = GA_PARAMS.tournament, crossover = GA_PARAMS.crossover
            )

        elseif method == "SA"
            result = Base.invokelatest(
                solve_sa,
                D;
                seed = seed,
                budget = DEMO_BUDGET,
                initial_route = copy(initial_route),
        cooling = SA_PARAMS.cooling, initial_acceptance = SA_PARAMS.initial_acceptance,
        minimum_ratio = SA_PARAMS.minimum_ratio
            )

        else
            error("Неизвестный метод: $method")
        end
    end

    # Проверки не входят в измеренное время.
    Base.invokelatest(
        check_solver_result,
        result,
        D,
        DEMO_BUDGET
    )

    return (
        method = method,
        seed = seed,
        length = result.length,
        seconds = seconds,
        evaluations = result.evaluations
    )
end

println("Прогрев алгоритмов...")

for method in ("ACO", "GA", "SA")
    Base.invokelatest(
        run_tsp_experiment,
        method,
        DEMO_SEED
    )
end

println("Прогрев завершён. Начинаем измерения.")

# Чередуем методы внутри каждого повторения.
experiment_results = NamedTuple[]

for (repeat_index, seed) in enumerate(experiment_seeds)
    for method in ("ACO", "GA", "SA")
        measurement = Base.invokelatest(
            run_tsp_experiment,
            method,
            seed
        )

        push!(experiment_results, measurement)
    end

    println("Повторение $repeat_index из $N_REPEATS завершено.")
end

experiment_summary = map(("ACO", "GA", "SA")) do method
    rows = filter(
        row -> row.method == method,
        experiment_results
    )

    lengths = [row.length for row in rows]
    times = [row.seconds for row in rows]

    (
        method = method,
        best_length = minimum(lengths),
        mean_length = mean(lengths),
        std_length = std(lengths),
        worst_length = maximum(lengths),
        median_seconds = median(times)
    )
end

println("\nИтоги серии запусков:")
@printf(
    "%-6s %12s %12s %12s %12s %12s\n",
    "Метод",
    "Лучшая",
    "Средняя",
    "Станд. откл.",
    "Худшая",
    "Мед. время"
)

for row in experiment_summary
    @printf(
        "%-6s %12.6f %12.6f %12.6f %12.6f %12.4f\n",
        row.method,
        row.best_length,
        row.mean_length,
        row.std_length,
        row.worst_length,
        row.median_seconds
    )
end

mkpath(OUTDIR)

open(joinpath(OUTDIR, "repeated_runs.csv"), "w") do io
    println(io, "method,seed,length,seconds,evaluations")

    for row in experiment_results
        println(
            io,
            join(
                (
                    row.method,
                    row.seed,
                    row.length,
                    row.seconds,
                    row.evaluations
                ),
                ","
            )
        )
    end
end

open(joinpath(OUTDIR, "repeated_runs_summary.csv"), "w") do io
    println(
        io,
        "method,best_length,mean_length,std_length," *
        "worst_length,median_seconds"
    )

    for row in experiment_summary
        println(
            io,
            join(
                (
                    row.method,
                    row.best_length,
                    row.mean_length,
                    row.std_length,
                    row.worst_length,
                    row.median_seconds
                ),
                ","
            )
        )
    end
end

println("\nРезультаты серии сохранены в:")
println(abspath(OUTDIR))

# CELL 15
# Ячейка 15. Сравнение качества и времени по серии запусков

method_names = [row.method for row in experiment_summary]
method_positions = collect(eachindex(method_names))
method_colors = [:dodgerblue, :darkorange, :seagreen]

mean_lengths = [
    row.mean_length for row in experiment_summary
]

std_lengths = [
    row.std_length for row in experiment_summary
]

median_times = [
    row.median_seconds for row in experiment_summary
]

plt_quality = scatter(
    method_positions,
    mean_lengths;
    yerror = std_lengths,
    xticks = (method_positions, method_names),
    xlims = (0.5, length(method_names) + 0.5),
    xlabel = "Method",
    ylabel = "Route length",
    title = "Quality: mean and standard deviation",
    color = :black,
    markershape = :diamond,
    markersize = 7,
    label = "Mean ± SD",
    legend = :topright
)

for (index, method) in enumerate(method_names)
    rows = filter(
        row -> row.method == method,
        experiment_results
    )

    offsets = length(rows) == 1 ?
        [0.0] :
        collect(range(-0.12, 0.12; length = length(rows)))

    scatter!(
        plt_quality,
        index .+ offsets,
        [row.length for row in rows];
        color = method_colors[index],
        markersize = 4,
        alpha = 0.65,
        label = ""
    )
end

plt_timing = scatter(
    method_positions,
    median_times;
    xticks = (method_positions, method_names),
    xlims = (0.5, length(method_names) + 0.5),
    xlabel = "Method",
    ylabel = "Execution time, s",
    title = "Time after warm-up",
    color = :black,
    markershape = :diamond,
    markersize = 7,
    label = "Median",
    legend = :topright
)

for (index, method) in enumerate(method_names)
    rows = filter(
        row -> row.method == method,
        experiment_results
    )

    offsets = length(rows) == 1 ?
        [0.0] :
        collect(range(-0.12, 0.12; length = length(rows)))

    scatter!(
        plt_timing,
        index .+ offsets,
        [row.seconds for row in rows];
        color = method_colors[index],
        markersize = 4,
        alpha = 0.65,
        label = ""
    )
end

plt_repeated_runs = plot(
    plt_quality,
    plt_timing;
    layout = (1, 2),
    size = (1300, 500),
    margin = 5Plots.mm
)

display(plt_repeated_runs)

mkpath(OUTDIR)

repeated_runs_figure_path = joinpath(
    OUTDIR,
    "04_repeated_runs_comparison.png"
)

savefig(plt_repeated_runs, repeated_runs_figure_path)

println("График сравнения повторных запусков сохранён:")
println(abspath(repeated_runs_figure_path))

# CELL 16
# Ячейка 16. Устойчивость достижения заданного качества

@assert !isempty(experiment_results) "Сначала выполните ячейку 14."

series_reference_length = minimum(
    row.length for row in experiment_results
)

series_target_length = 1.01 * series_reference_length

quality_statistics = map(("ACO", "GA", "SA")) do method
    rows = filter(
        row -> row.method == method,
        experiment_results
    )

    @assert !isempty(rows)

    successful_runs = count(
        row -> row.length <= series_target_length,
        rows
    )

    (
        method = method,
        runs = length(rows),
        successful_runs = successful_runs,
        success_percent = 100.0 * successful_runs / length(rows)
    )
end

@printf(
    "Лучшая длина в серии: %.6f\n",
    series_reference_length
)

@printf(
    "Порог качества (+1%%): %.6f\n\n",
    series_target_length
)

@printf(
    "%-8s %10s %12s %14s\n",
    "Метод",
    "Запуски",
    "Успешные",
    "Доля, %"
)

for row in quality_statistics
    @printf(
        "%-8s %10d %12d %14.1f\n",
        row.method,
        row.runs,
        row.successful_runs,
        row.success_percent
    )
end

mkpath(OUTDIR)

open(joinpath(OUTDIR, "quality_statistics.csv"), "w") do io
    println(
        io,
        "method,runs,successful_runs,success_percent," *
        "reference_length,target_length"
    )

    for row in quality_statistics
        println(
            io,
            join(
                (
                    row.method,
                    row.runs,
                    row.successful_runs,
                    row.success_percent,
                    series_reference_length,
                    series_target_length
                ),
                ","
            )
        )
    end
end

println("\nСтатистика сохранена: quality_statistics.csv")
println(
    "Доля успешных запусков характеризует только ",
    "проведённую серию на выбранной задаче."
)

# CELL 17
# Ячейка 17. Проверка и экспорт демонстрационных маршрутов

mkpath(OUTDIR)

let
    n = size(D, 1)

    @assert size(D, 2) == n "Матрица расстояний должна быть квадратной."

    summary_path = joinpath(
        OUTDIR,
        "demo_routes_summary.csv"
    )

    open(summary_path, "w") do summary_io
        println(
            summary_io,
            "method,reported_length,recomputed_length"
        )

        for item in demo_results
            route = collect(item.result.route)

            @assert length(route) == n
            @assert sort(route) == collect(1:n)

            closed_route = vcat(route, route[1])

            recomputed_length = sum(
                D[closed_route[k], closed_route[k + 1]]
                for k in 1:n
            )

            @assert isapprox(
                recomputed_length,
                item.result.length;
                atol = 1e-8,
                rtol = 1e-10
            ) "Пересчитанная длина не совпадает с результатом алгоритма."

            route_path = joinpath(
                OUTDIR,
                "demo_route_$(lowercase(item.name)).csv"
            )

            open(route_path, "w") do route_io
                println(route_io, "step,city")

                for (step, city) in enumerate(closed_route)
                    println(route_io, step, ",", city)
                end
            end

            println(
                summary_io,
                join(
                    (
                        item.name,
                        item.result.length,
                        recomputed_length
                    ),
                    ","
                )
            )

            @printf(
                "%s: маршрут проверен, длина %.6f\n",
                item.name,
                recomputed_length
            )
        end
    end

    println("\nМаршруты сохранены:")
    println("- demo_route_aco.csv")
    println("- demo_route_ga.csv")
    println("- demo_route_sa.csv")
    println("- demo_routes_summary.csv")
end

# CELL 18
# Ячейка 18. Итоговая сводка лабораторной работы

mkpath(OUTDIR)

let
    report_path = joinpath(
        OUTDIR,
        "experiment_summary.md"
    )

    open(report_path, "w") do io
        println(io, "# Лабораторная работа № 3")
        println(io)
        println(
            io,
            "## Решение задачи коммивояжёра методами ACO, GA и SA"
        )
        println(io)

        println(io, "### Условия эксперимента")
        println(io)
        println(io, "- Число городов: ", size(D, 1))
        println(
            io,
            "- Бюджет каждого запуска: ",
            DEMO_BUDGET,
            " вычислений целевой функции."
        )
        println(io, "- Число повторений метода: ", N_REPEATS)
        println(
            io,
            "- Seed повторений: ",
            join(experiment_seeds, ", ")
        )
        println(
            io,
            "- Для всех методов использованы одна матрица ",
            "расстояний и общий стартовый маршрут."
        )
        println(
            io,
            "- Измерения времени выполнены после прогрева."
        )
        println(io)

        println(io, "### Результаты повторных запусков")
        println(io)
        println(
            io,
            "| Метод | Лучшая длина | Средняя длина | " *
            "Станд. откл. | Худшая длина | Медианное время, с |"
        )
        println(io, "|---|---:|---:|---:|---:|---:|")

        for row in experiment_summary
            @printf(
                io,
                "| %s | %.6f | %.6f | %.6f | %.6f | %.4f |\n",
                row.method,
                row.best_length,
                row.mean_length,
                row.std_length,
                row.worst_length,
                row.median_seconds
            )
        end

        println(io)
        println(io, "### Устойчивость результатов")
        println(io)

        @printf(
            io,
            "Ориентир - лучшая длина в серии: %.6f.\n\n",
            series_reference_length
        )

        @printf(
            io,
            "Порог успешного запуска - не более %.6f (+1%%).\n\n",
            series_target_length
        )

        println(
            io,
            "| Метод | Успешные запуски | Всего | Доля, % |"
        )
        println(io, "|---|---:|---:|---:|")

        for row in quality_statistics
            @printf(
                io,
                "| %s | %d | %d | %.1f |\n",
                row.method,
                row.successful_runs,
                row.runs,
                row.success_percent
            )
        end

        println(io)
        println(io, "### Графики")
        println(io)
        println(
            io,
            "![Маршруты](02_routes_comparison.png)"
        )
        println(io)
        println(
            io,
            "![Сходимость](03_convergence.png)"
        )
        println(io)
        println(
            io,
            "![Повторные запуски](04_repeated_runs_comparison.png)"
        )
        println(io)

        println(io, "### Ограничения интерпретации")
        println(io)
        println(
            io,
            "- Совпадение результатов методов не доказывает ",
            "глобальную оптимальность."
        )
        println(
            io,
            "- Статистика относится к одной выбранной задаче."
        )
        println(
            io,
            "- Одинаковый бюджет вычислений целевой функции ",
            "не означает одинаковое время работы."
        )
        println(
            io,
            "- Измеренное время зависит от оборудования ",
            "и текущей нагрузки."
        )
        println(
            io,
            "- На графике качества показано стандартное ",
            "отклонение, а не доверительный интервал."
        )
        println(io)

    end

    expected_files = [
        "02_routes_comparison.png",
        "03_convergence.png",
        "04_repeated_runs_comparison.png",
        "history_aco.csv",
        "history_ga.csv",
        "history_sa.csv",
        "repeated_runs.csv",
        "repeated_runs_summary.csv",
        "quality_statistics.csv",
        "demo_route_aco.csv",
        "demo_route_ga.csv",
        "demo_route_sa.csv",
        "demo_routes_summary.csv",
        "experiment_summary.md"
    ]

    println("Проверка итоговых файлов:\n")

    for filename in expected_files
        exists = isfile(joinpath(OUTDIR, filename))
        status = exists ? "OK" : "НЕТ"
        println(rpad(status, 5), " ", filename)
    end

    missing_files = filter(
        filename -> !isfile(joinpath(OUTDIR, filename)),
        expected_files
    )

    if isempty(missing_files)
        println("\nВсе перечисленные файлы найдены.")
    else
        println(
            "\nОтсутствуют файлы: ",
            join(missing_files, ", ")
        )
        println(
            "Повторно выполните соответствующие ячейки сохранения."
        )
    end

    println("\nИтоговая сводка:")
    println(abspath(report_path))

    println("\nКаталог результатов:")
    println(abspath(OUTDIR))
end

# Дополнительные расчёты заданий и экспорт проверок.
include(joinpath(@__DIR__, "exercises.jl"))
