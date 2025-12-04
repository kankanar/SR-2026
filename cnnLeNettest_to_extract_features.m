function  trainednet = cnnLeNettest_to_extract_features
% datamatfile = load('D:\project_skin\imageskintrain.mat');
XTrain = load('G:\LSTM\ck+\XTrainSmall.mat');% datamatfile.XTrain;
TTrain = load('G:\LSTM\ck+\TTrainSmall.mat');
XTest =  load('G:\LSTM\ck+\XTestSmall.mat');
TTest = load('G:\LSTM\ck+\TTestSmall.mat');
%           layers = leeNetArchitecture;
%           options = trainingOptions('sgdm','MaxEpochs',1000,'InitialLearnRate',0.1);
%           [trainednet, netinfo] = trainNetwork(XTrain.XTrainSmall_color,TTrain.TTrainSmall_color,layers,options);
%          % save('trainedNet.mat','trainednet');
%           YTest = classify(trainednet,XTest.XTestSmall_color);
net = load('lenetsmall_vgg.mat');
layers = net.trainednet.Layers
% for i = 1:5
%     for j=1:3:5
YTest = classify(net.trainednet,XTest.XTestSmall);
sum = 0;
[row,~] = size(YTest);
for i = 1:row
    if (strcmp(char(YTest(i,1)),strrep(char(TTest.TTestSmall(i,1)), '_test', '')))
        sum = sum+1;
    end
end
accuracy = sum/row

end