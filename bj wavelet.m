clc;
clear;
close all;

%% =====================================================
% IDENTIFIKASI SISTEM LINEAR DAN NONLINEAR
% Data       : iddata1
% Linear     : Box-Jenkins (BJ)
% Nonlinear  : NLARX dengan Wavelet Network
%% =====================================================

%% LOAD DATA


load iddata1 z1
disp('Dataset iddata1 berhasil dimuat dari MATLAB path.')

data = z1;
data = detrend(data);

%% =====================================================
% SPLIT DATA 70% ESTIMASI DAN 30% VALIDASI
%% =====================================================

N = length(data.y);
idx = floor(0.7 * N);

data_est = data(1:idx);
data_val = data(idx+1:end);

fprintf('Jumlah total data    : %d sampel\n', N);
fprintf('Data estimasi        : %d sampel\n', idx);
fprintf('Data validasi        : %d sampel\n', N-idx);

%% =====================================================
% MODEL LINEAR: BOX-JENKINS
% Struktur BJ: [nb nc nd nf nk]
%% =====================================================

disp(' ')
disp('======================================')
disp(' MODEL LINEAR: BOX-JENKINS ')
disp('======================================')

orders_bj = [
    1 1 1 1 1
    2 1 1 2 1
    2 2 2 2 1
    3 2 2 3 1
    3 3 3 3 1
];

fit_bj_result = zeros(size(orders_bj,1),1);
model_bj_list = cell(size(orders_bj,1),1);

for i = 1:size(orders_bj,1)

    order = orders_bj(i,:);

    fprintf('\nMenguji BJ [%d %d %d %d %d]\n', ...
        order(1), order(2), order(3), order(4), order(5));

    try
        model_bj = bj(data_est, order);

        [~, fit_bj] = compare(data_val, model_bj);

        fit_bj_result(i) = fit_bj;
        model_bj_list{i} = model_bj;

        fprintf('Fit BJ = %.2f %%\n', fit_bj);

    catch err
        fprintf('Model BJ gagal dibuat\n');
        disp(err.message)
        fit_bj_result(i) = NaN;
    end

end

[bestFit_BJ, bestIdx_BJ] = max(fit_bj_result);
bestOrder_BJ = orders_bj(bestIdx_BJ,:);
bestModel_BJ = model_bj_list{bestIdx_BJ};

disp(' ')
disp('======================================')
disp(' HASIL MODEL BJ TERBAIK ')
disp('======================================')

fprintf('Orde BJ terbaik = [%d %d %d %d %d]\n', ...
    bestOrder_BJ(1), bestOrder_BJ(2), bestOrder_BJ(3), ...
    bestOrder_BJ(4), bestOrder_BJ(5));

fprintf('Fit BJ terbaik  = %.2f %%\n', bestFit_BJ);

disp('Model BJ terbaik:')
present(bestModel_BJ)

figure;
compare(data_val, bestModel_BJ)
grid on
title(sprintf('Model Linear BJ Terbaik | Fit = %.2f%%', bestFit_BJ))

%% =====================================================
% MODEL NONLINEAR: NLARX DENGAN WAVELET NETWORK
% Struktur NLARX: [na nb nk]
%% =====================================================

disp(' ')
disp('======================================')
disp(' MODEL NONLINEAR: NLARX WAVELET NETWORK ')
disp('======================================')

orders_nlarx = [
    1 1 1
    2 2 1
    3 3 1
    4 4 1
    2 4 1
    4 2 1
];

fit_nlarx_result = zeros(size(orders_nlarx,1),1);
model_nlarx_list = cell(size(orders_nlarx,1),1);

for i = 1:size(orders_nlarx,1)

    order = orders_nlarx(i,:);

    fprintf('\nMenguji NLARX Wavelet [%d %d %d]\n', ...
        order(1), order(2), order(3));

    try
        % Untuk MATLAB versi baru
        try
            nonlin = idWaveletNetwork;
        catch
            % Untuk MATLAB versi lama
            nonlin = wavenet;
        end

        model_nlarx = nlarx(data_est, order, nonlin);

        [~, fit_nlarx] = compare(data_val, model_nlarx);

        fit_nlarx_result(i) = fit_nlarx;
        model_nlarx_list{i} = model_nlarx;

        fprintf('Fit NLARX Wavelet = %.2f %%\n', fit_nlarx);

    catch err
        fprintf('Model NLARX Wavelet gagal dibuat\n');
        disp(err.message)
        fit_nlarx_result(i) = NaN;
    end

end

[bestFit_NLARX, bestIdx_NLARX] = max(fit_nlarx_result);
bestOrder_NLARX = orders_nlarx(bestIdx_NLARX,:);
bestModel_NLARX = model_nlarx_list{bestIdx_NLARX};

disp(' ')
disp('======================================')
disp(' HASIL MODEL NLARX WAVELET TERBAIK ')
disp('======================================')

fprintf('Orde NLARX terbaik = [%d %d %d]\n', ...
    bestOrder_NLARX(1), bestOrder_NLARX(2), bestOrder_NLARX(3));

fprintf('Fit NLARX terbaik  = %.2f %%\n', bestFit_NLARX);

disp('Model NLARX Wavelet terbaik:')
present(bestModel_NLARX)

figure;
compare(data_val, bestModel_NLARX)
grid on
title(sprintf('Model Nonlinear NLARX Wavelet Terbaik | Fit = %.2f%%', bestFit_NLARX))

%% =====================================================
% PERBANDINGAN MODEL BJ DAN NLARX WAVELET
%% =====================================================

disp(' ')
disp('======================================')
disp(' RINGKASAN HASIL FITTING ')
disp('======================================')

fprintf('BJ Linear              : %.2f %%\n', bestFit_BJ);
fprintf('NLARX Wavelet Nonlinear: %.2f %%\n', bestFit_NLARX);

figure;
compare(data_val, bestModel_BJ, bestModel_NLARX)
grid on
title('Perbandingan Model BJ dan NLARX Wavelet Network')

%% =====================================================
% ANALISIS RESIDUAL
%% =====================================================

figure;
resid(data_val, bestModel_BJ)
grid on
title('Residual Model BJ')

figure;
resid(data_val, bestModel_NLARX)
grid on
title('Residual Model NLARX Wavelet Network')

%% =====================================================
% GRAFIK PERBANDINGAN FITTING
%% =====================================================

figure;
bar([bestFit_BJ bestFit_NLARX])
grid on
xticklabels({'BJ Linear', 'NLARX Wavelet'})
ylabel('Fit Validasi (%)')
title('Perbandingan Fit Model BJ dan NLARX Wavelet')

%% =====================================================
% KESIMPULAN OTOMATIS
%% =====================================================

disp(' ')
disp('======================================')
disp(' KESIMPULAN MODEL TERBAIK ')
disp('======================================')

if bestFit_BJ > bestFit_NLARX
    fprintf('Model terbaik adalah BJ dengan fit %.2f %%\n', bestFit_BJ);
else
    fprintf('Model terbaik adalah NLARX Wavelet Network dengan fit %.2f %%\n', bestFit_NLARX);
end

%% =====================================================
% SIMPAN HASIL
%% =====================================================

resultTable = table( ...
    {'Linear'; 'Nonlinear'}, ...
    {'Box-Jenkins'; 'NLARX Wavelet Network'}, ...
    {mat2str(bestOrder_BJ); mat2str(bestOrder_NLARX)}, ...
    [bestFit_BJ; bestFit_NLARX], ...
    'VariableNames', {'Jenis_Model', 'Nama_Model', 'Orde_Terbaik', 'Fit_Validasi_Persen'} ...
);

disp(resultTable)

writetable(resultTable, 'ringkasan_BJ_NLARX_Wavelet_iddata1.csv');

save('hasil_BJ_NLARX_Wavelet_iddata1.mat', ...
    'bestModel_BJ', 'bestOrder_BJ', 'bestFit_BJ', ...
    'bestModel_NLARX', 'bestOrder_NLARX', 'bestFit_NLARX', ...
    'resultTable')

disp(' ')
disp('File hasil disimpan:')
disp('1. ringkasan_BJ_NLARX_Wavelet_iddata1.csv')
disp('2. hasil_BJ_NLARX_Wavelet_iddata1.mat')
