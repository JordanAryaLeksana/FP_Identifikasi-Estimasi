clc;
close all;

load iddata1

data = z1;

N = length(data.y);

idx = floor(0.7*N);

data_est = data(1:idx);
data_val = data(idx+1:end);


disp("================================")
disp("         NLARX IDENTIFICATION")
disp("================================")


order = [2 2 1];


model_nlarx = nlarx(data_est,order);


data_pred = predict(model_nlarx,data_val);


fit_nlarx = 100*(1 - norm(data_val.y-data_pred.y)/ ...
    norm(data_val.y-mean(data_val.y)));


fprintf("NLARX fitting = %.2f %%\n",fit_nlarx)



figure
plot(data_val.y)
hold on
plot(data_pred.y)

grid on
legend("Actual","NLARX Prediction")
title("NLARX Validation")


disp("NLARX Equation:")
present(model_nlarx)


disp("==============================")
disp("       FITTING SUMMARY")
disp("==============================")

fprintf("NLARX : %.2f %%\n",fit_nlarx)
