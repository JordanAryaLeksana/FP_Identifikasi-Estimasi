%% =====================================================================
%  TUGAS IDENTIFIKASI DAN ESTIMASI SISTEM
%   Model Linier  -> Output Error (OE)
%  Model Nonlinier -> Hammerstein-Wiener (NLHW)
%  Dataset    : iddata1 (bawaan System Identification Toolbox MATLAB)
% =====================================================================
% =====================================================================

clear; clc; close all;

%% 1. LOAD DAN EKSPLORASI DATA
load iddata1                 % memuat objek iddata bernama "z1"
z1                            % tampilkan info dataset (Ts, jumlah sampel, dst)

figure('Name','Data Mentah iddata1');
plot(z1);
title('Data Input-Output iddata1 (Mentah)');

% Info dasar
Ts   = z1.Ts;                 % waktu sampling
N    = length(z1.y);          % jumlah data
fprintf('Jumlah sampel  : %d\n', N);
fprintf('Waktu sampling : %g\n', Ts);

%% 2. PRA-PEMROSESAN DATA
% Hilangkan trend/offset (mean) supaya identifikasi lebih baik
z1d = detrend(z1);

% Bagi data menjadi data ESTIMASI (training) dan VALIDASI (testing)
% Aturan umum: 60-70% untuk estimasi, sisanya untuk validasi
n_est          = round(0.7 * N);
z_estimasi     = z1d(1:n_est);
z_validasi     = z1d(n_est+1:end);

figure('Name','Pembagian Data');
subplot(2,1,1); plot(z_estimasi); title('Data Estimasi (Training)');
subplot(2,1,2); plot(z_validasi); title('Data Validasi (Testing)');

%% =====================================================================
%  3. IDENTIFIKASI LINIER : OUTPUT ERROR (OE) MODEL
%     Struktur:  y(t) = [B(q)/F(q)] u(t-nk) + e(t)
% =====================================================================
fprintf('\n=== IDENTIFIKASI LINIER: MODEL OE ===\n');

% --- 3.1 Pencarian orde terbaik (grid search sederhana) -----------------
nb_range = 1:4;     % orde numerator B(q)
nf_range = 1:4;     % orde denominator F(q)
nk_range = 0:2;     % delay/dead-time

best_fit_oe = -Inf;
best_order_oe = [0 0 0];
best_model_oe = [];

for nb = nb_range
    for nf = nf_range
        for nk = nk_range
            try
                m = oe(z_estimasi, [nb nf nk]);
                [~, fitPct, ~] = compare(z_validasi, m);
                if fitPct > best_fit_oe
                    best_fit_oe   = fitPct;
                    best_order_oe = [nb nf nk];
                    best_model_oe = m;
                end
            catch
                % lewati kombinasi orde yang gagal konvergen
            end
        end
    end
end

fprintf('Orde OE terbaik [nb nf nk] = [%d %d %d]\n', best_order_oe);
fprintf('Fit terhadap data validasi = %.2f %%\n', best_fit_oe);

model_oe = best_model_oe;
present(model_oe)          % tampilkan model & standar deviasi parameter

figure('Name','OE: Perbandingan Model vs Data Validasi');
compare(z_validasi, model_oe);
title(sprintf('Model OE  [nb nf nk]=[%d %d %d]', best_order_oe));

figure('Name','OE: Analisis Residual');
resid(z_validasi, model_oe);
title('Uji Whiteness & Independensi Residual - Model OE');

%% =====================================================================
%  4. IDENTIFIKASI NONLINIER : HAMMERSTEIN-WIENER (NLHW)
%     Struktur:  u -> f(.) -> Model Linier [B/F] -> g(.) -> y
% =====================================================================
fprintf('\n=== IDENTIFIKASI NONLINIER: MODEL HAMMERSTEIN-WIENER ===\n');

% Gunakan orde linier terbaik hasil OE sebagai titik awal,
% lalu bandingkan beberapa pilihan fungsi nonlinier statis.
nb = best_order_oe(1);
nf = best_order_oe(2);
nk = best_order_oe(3);

nlOptions = {
    'pwlinear',        'Piecewise Linear'
    'sigmoidnet',      'Sigmoid Network'
    'saturation',      'Saturation'
    'deadzone',        'Dead Zone'
};

best_fit_hw   = -Inf;
best_model_hw = [];
best_nl_name  = '';

for i = 1:size(nlOptions,1)
    nlType = nlOptions{i,1};
    try
        switch nlType
            case 'pwlinear'
                m = nlhw(z_estimasi, [nb nf nk], pwlinear, pwlinear);
            case 'sigmoidnet'
                m = nlhw(z_estimasi, [nb nf nk], sigmoidnet, sigmoidnet);
            case 'saturation'
                m = nlhw(z_estimasi, [nb nf nk], saturation, saturation);
            case 'deadzone'
                m = nlhw(z_estimasi, [nb nf nk], deadzone, deadzone);
        end
        [~, fitPct, ~] = compare(z_validasi, m);
        fprintf('Nonlinieritas %-18s -> fit = %.2f %%\n', nlOptions{i,2}, fitPct);

        if fitPct > best_fit_hw
            best_fit_hw   = fitPct;
            best_model_hw = m;
            best_nl_name  = nlOptions{i,2};
        end
    catch ME
        fprintf('Nonlinieritas %-18s -> GAGAL (%s)\n', nlOptions{i,2}, ME.message);
    end
end

fprintf('\nModel HW terbaik : %s\n', best_nl_name);
fprintf('Fit terhadap data validasi = %.2f %%\n', best_fit_hw);

model_hw = best_model_hw;

figure('Name','Hammerstein-Wiener: Fungsi Nonlinier Input/Output');

% --- Blok nonlinier INPUT (Hammerstein) : f(u) ---
u_range = linspace(min(z_estimasi.u), max(z_estimasi.u), 200)';
subplot(1,2,1);
try
    y_f = evaluate(model_hw.InputNonlinearity, u_range);
    plot(u_range, y_f, 'LineWidth', 1.5);
    xlabel('u (input)'); ylabel('f(u)');
    grid on;
catch ME
    text(0.1, 0.5, sprintf('Tidak dapat menampilkan f(u):\n%s', ME.message));
end
title('Blok Nonlinier Input (f)');

% --- Blok nonlinier OUTPUT (Wiener) : g(w) ---
% w adalah sinyal keluaran model linier tengah (sebelum nonlinier output).
% Sebagai pendekatan rentang, gunakan rentang output aktual y.
w_range = linspace(min(z_estimasi.y), max(z_estimasi.y), 200)';
subplot(1,2,2);
try
    y_g = evaluate(model_hw.OutputNonlinearity, w_range);
    plot(w_range, y_g, 'LineWidth', 1.5);
    xlabel('w (sebelum blok nonlinier output)'); ylabel('g(w) = y');
    grid on;
catch ME
    text(0.1, 0.5, sprintf('Tidak dapat menampilkan g(w):\n%s', ME.message));
end
title('Blok Nonlinier Output (g)');

figure('Name','HW: Perbandingan Model vs Data Validasi');
compare(z_validasi, model_hw);
title(sprintf('Model Hammerstein-Wiener (%s)', best_nl_name));

figure('Name','HW: Analisis Residual');
resid(z_validasi, model_hw);
title('Uji Whiteness & Independensi Residual - Model HW');

%% =====================================================================
%  5. PERBANDINGAN AKHIR OE vs HAMMERSTEIN-WIENER
% =====================================================================
figure('Name','Perbandingan Akhir: OE vs Hammerstein-Wiener');
compare(z_validasi, model_oe, model_hw);
legend('Data Aktual','OE','Hammerstein-Wiener');
title('Perbandingan Model Linier (OE) vs Nonlinier (HW)');

fprintf('\n=== RINGKASAN HASIL ===\n');
fprintf('Model OE  [%d %d %d] : fit = %.2f %%\n', best_order_oe, best_fit_oe);
fprintf('Model HW  (%s)     : fit = %.2f %%\n', best_nl_name, best_fit_hw);

if best_fit_hw > best_fit_oe
    fprintf('\n>> Model Hammerstein-Wiener memberikan fit lebih baik.\n');
    fprintf('   Indikasi bahwa sistem memiliki karakteristik nonlinier.\n');
else
    fprintf('\n>> Model OE (linier) memberikan fit lebih baik atau setara.\n');
    fprintf('   Indikasi bahwa sistem cenderung mendekati perilaku linier.\n');
end

%% 6. SIMPAN MODEL DAN HASIL (opsional, untuk laporan/GitHub)
save('hasil_identifikasi_anggota2.mat', 'model_oe', 'model_hw', ...
     'best_order_oe', 'best_fit_oe', 'best_nl_name', 'best_fit_hw');
fprintf('\nModel & hasil disimpan pada hasil_identifikasi_anggota2.mat\n');