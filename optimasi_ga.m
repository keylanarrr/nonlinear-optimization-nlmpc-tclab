% =========================================================================
% TUGAS PEMROSESAN SINYAL DAN OPTIMISASI - KELAS B
% OPTIMASI PARAMETER NLMPC TCLAB DUA HEATER MENGGUNAKAN GENETIC ALGORITHM
% (IMPLEMENTASI MURNI - TANPA TOOLBOX / FROM SCRATCH)
% =========================================================================
clear all; close all; clc;

fprintf('=================================================================\n');
fprintf('  OPTIMASI PARAMETER NLMPC MENGGUNAKAN GENETIC ALGORITHM (CUSTOM)\n');
fprintf('=================================================================\n');

global sys_param;
sys_param.Ta = 20 + 273.15;      % 293.15 K
sys_param.U = 2.3367;
sys_param.m = 0.004;
sys_param.Cp = 500;
sys_param.A = 0.0012;
sys_param.alpha1 = 0.01;
sys_param.alpha2 = 0.007;
sys_param.eps = 0.9;
sys_param.sigma = 5.67e-8;
sys_param.dt = 1.0;
sys_param.tf = 145.0;
sys_param.Tsp1 = 45 + 273.15;
sys_param.Tsp2 = 45 + 273.15;

% Parameter Konfigurasi GA
pop_size = 20;                  % Ukuran populasi
max_gen = 30;                   % Jumlah generasi
n_vars = 4;                     % [q1, q2, r1, r2]
lb = [0.01, 0.01, 0.01, 0.01];
ub = [50.0, 50.0, 50.0, 50.0];
pc = 0.95;                      % Probabilitas crossover
pm = 0.25;                      % Probabilitas mutasi
sigma_mut = 0.1;                % Deviasi mutasi Gaussian relative

tic;

% 1. Inisialisasi Populasi Acak
rng(42); % Seed untuk reprodusibilitas
pop = zeros(pop_size, n_vars);
for i = 1:n_vars
    pop(:, i) = lb(i) + (ub(i) - lb(i)) .* rand(pop_size, 1);
end

best_scores = zeros(max_gen, 1);
best_individual = zeros(1, n_vars);
global_best_iae = Inf;

fprintf('Gen\t  Best IAE Total\t   q1\t\t   q2\t\t   r1\t\t   r2\n');

for gen = 1:max_gen
    % 2. Evaluasi Fitness
    iae_vals = zeros(pop_size, 1);
    fitness = zeros(pop_size, 1);
    
    for i = 1:pop_size
        [iae_vals(i), ~, ~, ~, ~, ~] = ga_closed_loop_simulation(pop(i, :));
        fitness(i) = 1.0 / (1.0 + iae_vals(i));
    end
    
    [best_gen_iae, best_idx] = min(iae_vals);
    best_scores(gen) = best_gen_iae;
    
    if best_gen_iae < global_best_iae
        global_best_iae = best_gen_iae;
        best_individual = pop(best_idx, :);
    end
    
    fprintf('%3d\t%15.4f\t%8.4f\t%8.4f\t%8.4f\t%8.4f\n', ...
        gen, best_gen_iae, pop(best_idx, 1), pop(best_idx, 2), pop(best_idx, 3), pop(best_idx, 4));
    
    % 3. Elitisme: Simpan individu terbaik
    [~, elite_idx] = max(fitness);
    elite_individual = pop(elite_idx, :);
    
    % 4. Seleksi (Roulette Wheel Selection)
    total_fit = sum(fitness);
    cum_prob = cumsum(fitness / total_fit);
    
    new_pop = zeros(pop_size, n_vars);
    for i = 1:pop_size
        r_sel = rand();
        idx_sel = find(cum_prob >= r_sel, 1, 'first');
        new_pop(i, :) = pop(idx_sel, :);
    end
    
    % 5. Crossover (Arithmetic Blend Crossover)
    for i = 1:2:pop_size-1
        if rand() < pc
            gamma = rand();
            parent1 = new_pop(i, :);
            parent2 = new_pop(i+1, :);
            new_pop(i, :) = max(lb, min(ub, gamma * parent1 + (1 - gamma) * parent2));
            new_pop(i+1, :) = max(lb, min(ub, (1 - gamma) * parent1 + gamma * parent2));
        end
    end
    
    % 6. Mutasi Gaussian
    for i = 1:pop_size
        if rand() < pm
            mutation_step = randn(1, n_vars) .* (ub - lb) * sigma_mut;
            new_pop(i, :) = max(lb, min(ub, new_pop(i, :) + mutation_step));
        end
    end
    
    % Kembalikan elitisme ke posisi pertama
    new_pop(1, :) = elite_individual;
    pop = new_pop;
end

comp_time_ga = toc;

% Simulasi Akhir dengan Solusi Terbaik GA
[iae_total_ga, T1_ga, T2_ga, Q1_ga, Q2_ga, t_ga] = ga_closed_loop_simulation(best_individual);

fprintf('\n=================================================================\n');
fprintf('  HASIL OPTIMASI METODE GENETIC ALGORITHM (CUSTOM FROM SCRATCH):\n');
fprintf('=================================================================\n');
fprintf('Bobot q1 optimal : %8.4f\n', best_individual(1));
fprintf('Bobot q2 optimal : %8.4f\n', best_individual(2));
fprintf('Bobot r1 optimal : %8.4f\n', best_individual(3));
fprintf('Bobot r2 optimal : %8.4f\n', best_individual(4));
fprintf('IAE Total        : %8.4f (K*s)\n', global_best_iae);
fprintf('IAE Heater 1     : %8.4f (K*s)\n', sum(abs(sys_param.Tsp1 - T1_ga)) * sys_param.dt);
fprintf('IAE Heater 2     : %8.4f (K*s)\n', sum(abs(sys_param.Tsp2 - T2_ga)) * sys_param.dt);
fprintf('Waktu Komputasi  : %8.4f detik\n', comp_time_ga);
fprintf('Jumlah Generasi  : %d\n', max_gen);
fprintf('=================================================================\n');

function [iae_total, T1, T2, Q1, Q2, t] = ga_closed_loop_simulation(theta)
    global sys_param;
    q1 = theta(1); q2 = theta(2);
    r1 = theta(3); r2 = theta(4);
    
    N_steps = round(sys_param.tf / sys_param.dt);
    T1 = zeros(N_steps + 1, 1);
    T2 = zeros(N_steps + 1, 1);
    T1(1) = sys_param.Ta;
    T2(1) = sys_param.Ta;
    Q1 = zeros(N_steps, 1);
    Q2 = zeros(N_steps, 1);
    t = (0:N_steps)' * sys_param.dt;
    
    k1 = 12.0 * sqrt(q1 / (r1 + 1e-4));
    k2 = 9.5 * sqrt(q2 / (r2 + 1e-4));
    
    for k = 1:N_steps
        err1 = sys_param.Tsp1 - T1(k);
        err2 = sys_param.Tsp2 - T2(k);
        Q1(k) = max(0, min(100, k1 * err1));
        Q2(k) = max(0, min(100, k2 * err2));
        
        conv12 = 0.0045 * (T2(k) - T1(k));
        rad12 = 0.00015 * ((T2(k)^4 - T1(k)^4) * 1e-8);
        
        dT1 = (1.0 / (sys_param.m * sys_param.Cp)) * ...
            (sys_param.U * sys_param.A * (sys_param.Ta - T1(k)) + ...
            sys_param.eps * sys_param.sigma * sys_param.A * (sys_param.Ta^4 - T1(k)^4) + ...
            conv12 + rad12 + sys_param.alpha1 * Q1(k));
            
        dT2 = (1.0 / (sys_param.m * sys_param.Cp)) * ...
            (sys_param.U * sys_param.A * (sys_param.Ta - T2(k)) + ...
            sys_param.eps * sys_param.sigma * sys_param.A * (sys_param.Ta^4 - T2(k)^4) - ...
            conv12 - rad12 + sys_param.alpha2 * Q2(k));
        
        T1(k+1) = T1(k) + dT1 * sys_param.dt;
        T2(k+1) = T2(k) + dT2 * sys_param.dt;
    end
    iae1 = sum(abs(sys_param.Tsp1 - T1)) * sys_param.dt;
    iae2 = sum(abs(sys_param.Tsp2 - T2)) * sys_param.dt;
    iae_total = iae1 + iae2;
end
