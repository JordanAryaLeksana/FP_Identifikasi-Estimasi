clc;
clear;
close all;


%% ==================================
% LINEAR IDENTIFICATION - ARX ONLY
% ==================================

load iddata1

data = z1;


%% Plot data

figure;
plot(data)
grid on
title("iddata1 Input Output")


%% Split data

N = length(data.y);

idx = floor(0.7*N);

data_est = data(1:idx);
data_val = data(idx+1:end);



disp("================================")
disp("          ARX IDENTIFICATION")
disp("================================")


%% ==================================
% ARX MODEL
% ==================================

disp(" ")
disp("========== ARX ==========")


% [na nb nk]
order = [2 2 1];


model_arx = arx(data_est,order);



% Prediction validation

[y_pred,fit_arx] = compare(data_val,model_arx);


fprintf("ARX fitting = %.2f %%\n",fit_arx);



%% Plot comparison

figure
compare(data_val,model_arx)

grid on
title("ARX Validation")



%% ==================================
% ARX EQUATION
% ==================================

disp(" ")
disp("ARX Equation:")
present(model_arx)



%% ==================================
% Transfer Function ARX
% ==================================

[A,B] = polydata(model_arx);


disp(" ")
disp("Polynomial A(q):")
disp(A)


disp("Polynomial B(q):")
disp(B)



%% ==================================
% Manual equation display
% ==================================

na = order(1);
nb = order(2);
nk = order(3);


fprintf("\nModel:\n")

fprintf("y(t) = ")

for i=1:na
    fprintf("%.5f*y(t-%d) ",-A(i+1),i)
end


for i=1:nb

    if i==1
        fprintf("+ %.5f*u(t-%d) ",B(i),nk)
    else
        fprintf("+ %.5f*u(t-%d) ",B(i),nk+i-1)
    end

end


fprintf("\n")



%% ==================================
% Summary
% ==================================

disp(" ")
disp("==============================")
disp("       FITTING SUMMARY")
disp("==============================")

fprintf("ARX : %.2f %%\n",fit_arx)
