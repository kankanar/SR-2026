 

function  trainednet = cnn_train_leenet
          %datamatfile = load('D:\project_skin\smallpatchdata.mat');
           %XTrain = load('G:\VGGNet\asl10\XTrainSmall.mat')
%            TTrain = load('G:\VGGNet\asl10\TTrainSmall.mat')
%            layers = leeNetArchitecture;
load imds.mat;
% net = vgg16;
net = googlenet;
net.Layers;
%layers = vgg16;
load XTrainSmall.mat;
layersTransfer = net.Layers(1:end-3);
numClasses = numel((TTrainSmall));
    layers = [
    layersTransfer
    fullyConnectedLayer(5)
    softmaxLayer()
    classificationLayer()];
          options = trainingOptions('sgdm','MaxEpochs',2,'InitialLearnRate',0.001,'MiniBatchSize', 10);
          [trainednet, netinfo] = trainNetwork(XTrainSmall,imds.Labels,layers,options);  %layerGraph(net)
          save('G:\LSTM\ck+\with_googlenet\lenetsmall_vgg.mat','trainednet','trainednet');
end
          