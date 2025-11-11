clear
clc


tr_num = 100;
te_num = 100;
dimension = 200;
lambda = 0.01;

[ X_train,Y_train,X_test,Y_test ] = simulation_data_generate( tr_num,te_num,dimension );


ratio = 0.7;       % 
num_train = round(tr_num * ratio);
num_repeat = 5;    % 

seed = 123;        % 
rng(seed);         % 

idx_all = cell(num_repeat, 1);  

for i = 1:num_repeat
    idx_all{i} = randperm(tr_num, num_train);
    data{i} = X_train(idx_all{i},:);
    label{i} = Y_train(idx_all{i},:);
    label{i}(find(label{i}==0))=-1; %#ok<FNDSB>
end

[W, C, funcVal] = Logistic_L21(data, label,lambda);

for i = 1:num_repeat
    pred = X_test * W(:,i)+C(i);
    pos_idx = find(pred>=0);
    neg_idx = find(pred<0);
    Pred_Y(pos_idx,i) = 1;
    Pred_Y(neg_idx,i) = 0;
end

result = sum(Pred_Y, 2) >= (size(Pred_Y,2) / 2);
result = double(result);

F1 = F1_Score(Y_test,result)





