function  accuracy = extract_train_test_features_per_video_updated
XTrain = load('G:\LSTM\ck+\XTrainSmall.mat');% datamatfile.XTrain;
TTrain = load('G:\LSTM\ck+\TTrainSmall.mat');
XTest =  load('G:\LSTM\ck+\XTestSmall.mat');
TTest = load('G:\LSTM\ck+\TTestSmall.mat');
%           layers = leeNetArchitecture;
%           options = trainingOptions('sgdm','MaxEpochs',10000,'InitialLearnRate',0.001);
%           [trainednet, netinfo] = trainNetwork(XTrain.XTrainSmall,TTrain.TTrainSmall,layers,options);
net = load('lenetsmall_vgg.mat');




fileBase = 'G:\LSTM\ck+';
folderNum = 5;
%total_train = 0,total_test = 0;
trainFeatures_columnwise = [];
testFeatures_columnwise = [];
XTrain_lstm = [];
XTest_lstm = [];
YTrain_lstm = [];
YTest_lstm = [];
for x = 1:folderNum
    a = strcat(fileBase,'\','un_augmented_training_properly_numbered', '\', num2str(x));
    b = strcat(fileBase,'\','un_augmented_testing_properly_numbered', '\',num2str(x));
    t = (length(dir(a))-2);
    q = (length(dir(b))-2);
    train(x) = (t);
    test(x) = (q);
    No_of_subject = t/3;
    subjects_in_test_folder = q/3;
    
    
    
    
    for z = 1:No_of_subject % For all images of one folder
        trainFeatures{1, z} = (activations(net.trainednet,XTrain.XTrainSmall(:, :, :, ((z-1)*3+1:z*3)),'fc7'))';  %considered 37th layer as its output is 4096
        YTrain_lstm = [YTrain_lstm; x];
    end
    Final_trainFeatures{1, x} = trainFeatures; % Combine all folder
    trainFeatures_columnwise = [trainFeatures_columnwise ; trainFeatures'];
    XTrain_lstm = trainFeatures_columnwise;
    
    clear trainFeatures
    
    
    
    
    for p= 1:subjects_in_test_folder
        testFeatures{1,p} = (activations(net.trainednet,XTest.XTestSmall(:,:,:,((p-1)*3+1:p*3)),'fc7'))';
        YTest_lstm = [YTest_lstm; x];
    end
    Final_testFeatures{1, x} = testFeatures; % Combine all folder
    testFeatures_columnwise = [testFeatures_columnwise ; testFeatures'];
    XTest_lstm =  testFeatures_columnwise;
    clear testFeatures
    
    
end
% Final_trainFeatures = Final_trainFeatures';
% Final_testFeatures = Final_testFeatures';

end