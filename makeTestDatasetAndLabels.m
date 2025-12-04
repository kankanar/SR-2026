function [XTestSmall,TTestSmall ] =  makeTestDatasetAndLabels
%The Base Dirctory
outputFolder = 'G:\LSTM\ck+\un_augmented_testing_properly_numbered';
rootFolder = fullfile(outputFolder);
%Labels for the classification
categories = {'1', '2','3', '4','5'};
%Making of dataset imds stores files and labels according to folders in
%cell arrya format
imds = imageDatastore(fullfile(rootFolder, categories), 'LabelSource', 'foldernames');
tbl = countEachLabel(imds);
% % % % % % % % % % % % % % minSetCount = min(tbl{:,2});
% % % % % % % % % % % % % % %we are randomizing the 
% % % % % % % % % % % % % % imds = splitEachLabel(imds, minSetCount, 'randomize');
%total no of counts
countEachLabel(imds)
[numberoffiles,~] = size(imds.Files);
%assigning the labels into the Train Label
TTestSmall = imds.Labels;
%assigning the value into Train images
XTestSmall = uint8(zeros(224,224,1,numberoffiles));
for i= 1:numberoffiles
    dir = char(imds.Files(i));
    im = (imread(dir));
     XTestSmall(:,:,1,i) = imresize(im,[224,224]);
       XTestSmall(:,:,2,i) = imresize(im,[224,224]);
         XTestSmall(:,:,3,i) = imresize(im,[224,224]);
%       XTestSmall(:,:,1,i) = imresize(im(:,:,1),[224,224]);
%      XTestSmall(:,:,2,i) = imresize(im(:,:,2),[224,224]);
%      XTestSmall(:,:,3,i) = imresize(im(:,:,3),[224,224]);
%  for j=1:3   
%     XTestSmall_color(:,:,j,i) = (im[32,32,3]);
%     end
end
save('G:\LSTM\ck+\with_googlenet\XTestSmall.mat','XTestSmall','XTestSmall');
save('G:\LSTM\ck+\with_googlenet\TTestSmall.mat','TTestSmall','TTestSmall');
end