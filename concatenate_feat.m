a = load('G:\LSTM\ck+\with_vgg16\lbp_finetuning\finetune_on3frame_lbp_n_lstm_on_9frame_lbp_sequence\XTrain_lstm.mat');
b = load('G:\LSTM\ck+\with_vgg16\rpca_finetuning\finetune_on3frames_rpca_n_lstm_on_9frame_rpca_sequence\on_normalized_image\XTrain_lstm.mat');
%c = load('G:\LSTM\oulu_casia\with_vgg16\finetuning\on_lbp_outputs\finetune_on_3frame_lbp_n_lstm_on_9frame_lbp\YTrain_lstm.mat');
d = load('G:\LSTM\ck+\with_vgg16\rpca_finetuning\finetune_on3frames_rpca_n_lstm_on_9frame_rpca_sequence\on_normalized_image\YTrain_lstm.mat');
%load('YTrain_lstm.mat');
AXLSTM = cell(1);
%This is for only hand features extraction otherwise replace AXLSTM by
%XLSTM
for i=1:numel(a.XTrain)
    feat = a.XTrain{i,1};
    ofeat = b.XTrain{i,1};
    AXLSTM(i,1) = {[feat(1:end,:);ofeat(1:end,:)]};
end
inputSize = 8192;
numHiddenUnits1 = 1024;
numHiddenUnits2 = 128;
numHiddenUnits3 = 32;
numClasses = 7;

layers = [ ...
    sequenceInputLayer(inputSize)
    lstmLayer(numHiddenUnits1,'OutputMode','sequence')   %bilstmLayer is not working...see...why
    lstmLayer(numHiddenUnits2,'OutputMode','sequence') 
    lstmLayer(numHiddenUnits3,'OutputMode','last')
    fullyConnectedLayer(numClasses)
    softmaxLayer
    classificationLayer]


 
    

maxEpochs = 200;
miniBatchSize = 16 ; %default 27

% options = trainingOptions('adam', 'ExecutionEnvironment','cpu','GradientThreshold',1, 'MaxEpochs',maxEpochs,'MiniBatchSize',miniBatchSize, 'SequenceLength','longest', 'Shuffle','never',  'Verbose',0,  'Plots','training-progress');
options = trainingOptions('sgdm','ExecutionEnvironment','cpu', 'MaxEpochs',maxEpochs,'MiniBatchSize',miniBatchSize, 'SequenceLength','longest', 'Shuffle','every',  'Verbose',0,  'Plots','training-progress');
YTrain= categorical(d.YTrain);
net = trainNetwork(AXLSTM,YTrain,layers,options);
save net_trained_concatenated;
