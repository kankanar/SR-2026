function  accuracy = features_extracted_from_googlenet_update

clear all;
clc;

XTrain = load('G:\LSTM\ck+\with_googlenet\XTrainSmall.mat');% datamatfile.XTrain;
TTrain = load('G:\LSTM\ck+\with_googlenet\TTrainSmall.mat');
XTest =  load('G:\LSTM\ck+\with_googlenet\XTestSmall.mat');
TTest = load('G:\LSTM\ck+\with_googlenet\TTestSmall.mat');

net = googlenet;

fileBase = 'G:\LSTM\ck+';
folderNum = 5;
%total_train = 0,total_test = 0;
trainFeatures_columnwise = [];
testFeatures_columnwise = [];
XTrain_lstm = [];
XTest_lstm = [];
YTrain_lstm = [];
YTest_lstm = [];
pp = 1;
ppp = 1;
for x = 1:folderNum
    a = dir(fullfile(strcat(fileBase,'\','un_augmented_training_properly_numbered', '\', num2str(x), '\'), '*.png'));
    b = dir(fullfile(strcat(fileBase,'\','un_augmented_testing_properly_numbered', '\', num2str(x), '\'), '*.png'));
    
    No_of_train_images = length(a);
    No_of_test_images = length(b);
    
    %     No_of_subject_train = No_of_train_images/3;
    %     No_of_subject_test = No_of_test_images/3;
    
    for z = 1:No_of_train_images % For all images of one folder
        %         trainFeatures{1, z} = (activations(net,XTrain.XTrainSmall(:, :, :, ((z-1)*3+1:z*3)),'pool5-drop_7x7_s1'));  %considered 37th layer as its output is 4096
        trainFeatures{1, z} = (activations(net,XTrain.XTrainSmall(:, :, :, z),'pool5-drop_7x7_s1'));  %considered 37th layer as its output is 4096
        YTrain_lstm = [YTrain_lstm; x];
    end
    Final_trainFeatures{1, x} = trainFeatures'; % Combine all folder
    trainFeatures_columnwise = [trainFeatures_columnwise ; trainFeatures'];
    
    trainFeatures_temp = trainFeatures';
    m = size(trainFeatures,2);
    for n = 1:m
        nfeatures = size(trainFeatures_temp{n,1}, 1) * size(trainFeatures_temp{n,1}, 2) * size(trainFeatures_temp{n,1}, 3);
        nobservations = size(trainFeatures_temp{n,1}, 4);
        trainingFeatures = reshape(trainFeatures_temp{n,1}, nfeatures, nobservations);
        XTrain_lstm{pp, 1} = trainingFeatures;
        pp = pp + 1;
    end
    clear trainFeatures
    
    for p = 1:No_of_test_images
        %         testFeatures{1,p} = (activations(net,XTest.XTestSmall(:,:,:,((p-1)*3+1:p*3)),'pool5-drop_7x7_s1'));
        testFeatures{1, p} = (activations(net,XTest.XTestSmall(:, :, :, p),'pool5-drop_7x7_s1'));
        YTest_lstm = [YTest_lstm; x];
    end
    Final_testFeatures{1, x} = testFeatures'; % Combine all folder
    testFeatures_columnwise = [testFeatures_columnwise ; testFeatures'];
    
    testFeatures_temp = testFeatures';
    mm = size(testFeatures,2);
    for nn = 1:mm
        nfeatures = size(testFeatures_temp{nn,1}, 1) * size(testFeatures_temp{nn,1}, 2) * size(testFeatures_temp{nn,1}, 3);
        nobservations = size(testFeatures_temp{nn,1}, 4);
        testingFeatures = reshape(testFeatures_temp{nn,1}, nfeatures, nobservations);
        XTest_lstm{ppp, 1} = testingFeatures;
        ppp = ppp + 1;
    end
    clear testFeatures
end
save('XTrain_lstm.mat', 'XTrain_lstm')
save('XTest_lstm.mat', 'XTest_lstm')
save('YTest_lstm.mat', 'YTest_lstm')
save('YTrain_lstm.mat', 'YTrain_lstm')
end