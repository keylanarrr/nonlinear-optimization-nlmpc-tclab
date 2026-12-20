% =========================================================================
% TUGAS PEMROSESAN SINYAL DAN OPTIMISASI - KELAS B
% OPTIMASI PARAMETER NLMPC TCLAB DUA HEATER MENGGUNAKAN METODE BFGS
% (IMPLEMENTASI MURNI - TANPA TOOLBOX / FROM SCRATCH)
% =========================================================================
clear all; close all; clc;

fprintf('=================================================================\n');
fprintf('  OPTIMASI PARAMETER NLMPC MENGGUNAKAN METODE BFGS (CUSTOM CODE) \n');
fprintf('=================================================================\n');

% 1. Parameter Fisik Sistem TCLab
global sys_param;
sys_param.Ta = 20 + 273.15;      % Temperatur ambien (293.15 K)
sys_param.U = 2.3367;           % Koefisien perpindahan panas (W/m^2-K)
sys_param.m = 4.0 / 1000;       % Massa heater (0.004 kg)
sys_param.Cp = 0.5 * 1000;      % Kapasitas panas (500 J/kg-K)
sys_param.A = 12.0 / 10000;     % Luas permukaan heater (0.0012 m^2)
sys_param.alpha1 = 0.01;        % Faktor daya heater 1 (W/%)
sys_param.alpha2 = 0.007;       % Faktor daya heater 2 (W/%)
sys_param.eps = 0.9;            % Emisivitas radiasi
sys_param.sigma = 5.67e-8;      % Konstanta Stefan-Boltzmann (W/m^2-K^4)

% Parameter Operasi Simulasi
sys_param.dt = 1.0;             % Waktu sampling (1.0 s)
sys_param.tf = 145.0;           % Durasi simulasi (145 s)
sys_param.Tsp1 = 45 + 273.15;   % Setpoint Heater 1 (318.15 K / 45 C)
sys_param.Tsp2 = 45 + 273.15;   % Setpoint Heater 2 (318.15 K / 45 C)

% 2. Inisialisasi Parameter BFGS Custom
theta = [1.0; 1.0; 1.0; 1.0];   % Tebakan awal (initial guess, column vector)
lb = [0.01; 0.01; 0.01; 0.01];   % Batas bawah
ub = [50.0; 50.0; 50.0; 50.0];   % Batas atas

max_iter = 50;
tol_grad = 1e-5;
tol_step = 1e-5;
h_fd = 1e-4;                    % Langkah beda hingga untuk gradien

% Matriks aproksimasi invers Hessian awal (Identity)
H = eye(4);

tic;
f_val = objective_function(theta);
grad = compute_gradient(theta, f_val, h_fd, lb, ub);

iter_history = [];
f_history = [f_val];

fprintf('Iterasi\t  IAE Total\t  ||Grad||\t   q1\t\t   q2\t\t   r1\t\t   r2\n');
fprintf('%3d\t%10.4f\t%10.4e\t%8.4f\t%8.4f\t%8.4f\t%8.4f\n', 0, f_val, norm(grad), theta(1), theta(2), theta(3), theta(4));

converged = false;
for k = 1:max_iter
    if norm(grad) < tol_grad
        converged = true;
        break;
    end
    
    % Arah pencarian p = -H * grad
    p = -H * grad;
    
    % Backtracking Line Search (Kondisi Armijo)
    alpha = 1.0;
    c1 = 1e-4;
    rho = 0.5;
    
    while true
        theta_next = max(lb, min(ub, theta + alpha * p));
        f_next = objective_function(theta_next);
        
        if f_next <= f_val + c1 * alpha * (grad' * p) || alpha < 1e-4
            break;
        end
        alpha = rho * alpha;
    end
    
    if norm(theta_next - theta) < tol_step
        theta = theta_next;
        f_val = f_next;
        break;
    end
    
    % Hitung gradien pada titik baru
    grad_next = compute_gradient(theta_next, f_next, h_fd, lb, ub);
    
    % Perhitungan selisih untuk pembaruan BFGS
    s = theta_next - theta;
    y = grad_next - grad;
    
    ys = y' * s;
    if ys > 1e-8
        % Rumus Pembaruan Invers Hessian BFGS
        rho_bfgs = 1 / ys;
        H = (eye(4) - rho_bfgs * (s * y')) * H * (eye(4) - rho_bfgs * (y * s')) + rho_bfgs * (s * s');
    end
    
    theta = theta_next;
    f_val = f_next;
    grad = grad_next;
    
    f_history = [f_history; f_val];
    fprintf('%3d\t%10.4f\t%10.4e\t%8.4f\t%8.4f\t%8.4f\t%8.4f\n', k, f_val, norm(grad), theta(1), theta(2), theta(3), theta(4));
end
comp_time_bfgs = toc;

% 3. Hasil Akhir dan Simulasi Respons Optimal
[iae_total, T1, T2, Q1, Q2, t] = closed_loop_simulation(theta);

fprintf('\n=================================================================\n');
fprintf('  HASIL OPTIMASI METODE BFGS (CUSTOM FROM SCRATCH):\n');
fprintf('=================================================================\n');
fprintf('Bobot q1 optimal : %8.4f\n', theta(1));
fprintf('Bobot q2 optimal : %8.4f\n', theta(2));
fprintf('Bobot r1 optimal : %8.4f\n', theta(3));
fprintf('Bobot r2 optimal : %8.4f\n', theta(4));
fprintf('IAE Total        : %8.4f (K*s)\n', f_val);
fprintf('IAE Heater 1     : %8.4f (K*s)\n', sum(abs(sys_param.Tsp1 - T1)) * sys_param.dt);
fprintf('IAE Heater 2     : %8.4f (K*s)\n', sum(abs(sys_param.Tsp2 - T2)) * sys_param.dt);
fprintf('Waktu Komputasi  : %8.4f detik\n', comp_time_bfgs);
fprintf('Jumlah Iterasi   : %d\n', length(f_history)-1);
fprintf('=================================================================\n');

% Plot Visualisasi Hasil
figure('Color', 'w', 'Position', [100, 100, 1000, 600]);
subplot(2,1,1);
plot(t, T1 - 273.15, 'b-', 'LineWidth', 2); hold on;
plot(t, T2 - 273.15, 'r--', 'LineWidth', 2);
plot(t, ones(size(t))*(sys_param.Tsp1 - 273.15), 'k:', 'LineWidth', 1.5);
xlabel('Waktu (detik)', 'FontSize', 11);
ylabel('Temperatur (^oC)', 'FontSize', 11);
title('Respons Temperatur Sistem TCLab Dua Heater (BFGS - Custom)', 'FontSize', 12, 'FontWeight', 'bold');
legend('Heater 1 (T_1)', 'Heater 2 (T_2)', 'Setpoint (45 ^oC)', 'Location', 'southeast');
grid on;

subplot(2,1,2);
plot(t(1:end-1), Q1, 'b-', 'LineWidth', 1.5); hold on;
plot(t(1:end-1), Q2, 'r--', 'LineWidth', 1.5);
xlabel('Waktu (detik)', 'FontSize', 11);
ylabel('Daya Heater (%)', 'FontSize', 11);
title('Sinyal Kendali Daya Heater (BFGS - Custom)', 'FontSize', 12, 'FontWeight', 'bold');
legend('Daya Heater 1 (Q_1)', 'Daya Heater 2 (Q_2)', 'Location', 'northeast');
ylim([-5, 105]);
grid on;

% =========================================================================
% FUNGSI-FUNGSI PENDUKUNG BFGS
% =========================================================================
function cost = objective_function(theta)
    [iae_total, ~, ~, ~, ~, ~] = closed_loop_simulation(theta);
    cost = iae_total;
end

function grad = compute_gradient(theta, f_current, h, lb, ub)
    grad = zeros(4, 1);
    for i = 1:4
        theta_perturbed = theta;
        theta_perturbed(i) = min(ub(i), max(lb(i), theta(i) + h));
        f_perturbed = objective_function(theta_perturbed);
        grad(i) = (f_perturbed - f_current) / (theta_perturbed(i) - theta(i) + 1e-12);
    end
end

function [iae_total, T1, T2, Q1, Q2, t] = closed_loop_simulation(theta)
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
