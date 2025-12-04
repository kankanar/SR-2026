XTest= load('XTest_lstm.mat');
YTest= load('YTest_lstm.mat');

numObservationsTest = numel(XTest.XTest);
for i=1:numObservationsTest
    sequence = XTest.XTest{i};
    sequenceLengthsTest(i) = size(sequence,2);
end
[sequenceLengthsTest,idx] = sort(sequenceLengthsTest);
XTest = XTest.XTest(idx);
YTest = YTest.YTest(idx);
miniBatchSize = 27;
load net.mat;   % defined here as if defined earlier in code gives error as some parameters have same name......

YPred = classify(net,XTest, 'MiniBatchSize',miniBatchSize,'SequenceLength','longest');
YTest= categorical(YTest);
acc = sum(YPred == YTest)./numel(YTest);