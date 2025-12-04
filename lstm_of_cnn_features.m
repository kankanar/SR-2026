XTrain= load('XTrain_lstm.mat');
YTrain= load('YTrain_lstm.mat');


inputSize = 1024;
numHiddenUnits1 = 256;
numHiddenUnits2 = 32;
%numHiddenUnits3 = 64;
numClasses = 7;

% layers = [ ...
%     sequenceInputLayer(inputSize)
%     lstmLayer(numHiddenUnits1,'OutputMode','sequence')   %bilstmLayer is not working...see...why
%     lstmLayer(numHiddenUnits2,'OutputMode','sequence')  
%     lstmLayer(numHiddenUnits3,'OutputMode','last')
%     fullyConnectedLayer(numClasses)
%     softmaxLayer
%     classificationLayer]
% 

layers = [ ...
    sequenceInputLayer(inputSize)
    lstmLayer(numHiddenUnits1,'OutputMode','sequence')   %bilstmLayer is not working...see...why
    %lstmLayer(numHiddenUnits2,'OutputMode','sequence')
    lstmLayer(numHiddenUnits2,'OutputMode','last')
    fullyConnectedLayer(numClasses)
    softmaxLayer
    classificationLayer]

 
    

maxEpochs = 250;
miniBatchSize = 27 ; %default 27

% options = trainingOptions('adam', 'ExecutionEnvironment','cpu','GradientThreshold',1, 'MaxEpochs',maxEpochs,'MiniBatchSize',miniBatchSize, 'SequenceLength','longest', 'Shuffle','never',  'Verbose',0,  'Plots','training-progress');
options = trainingOptions('sgdm','ExecutionEnvironment','cpu', 'MaxEpochs',maxEpochs,'MiniBatchSize',miniBatchSize, 'SequenceLength','longest', 'Shuffle','every',  'Verbose',0,  'Plots','training-progress');
YTrain.YTrain_lstm= categorical(YTrain.YTrain);
net = trainNetwork(XTrain.XTrain,YTrain.YTrain_lstm,layers,options);
save net;
