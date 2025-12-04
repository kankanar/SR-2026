function [XTrainSmall,TTrainSmall ] = makeTrainDatasetAndLabels
%The Base Dirctory
outputFolder = 'G:\LSTM\ck+\un_augmented_training_properly_numbered';
rootFolder = fullfile(outputFolder);
%Labels for the classification
categories = {'1', '2','3', '4','5'};
%Making of dataset imds stores files and labels according to folders in
%cell arrya format
imds = imageDatastore(fullfile(rootFolder, categories), 'LabelSource', 'foldernames');
tbl = countEachLabel(imds);
% % % % % % % % minSetCount = min(tbl{:,2});  %commented for considering unequal elements per class
% % % % % % % % %we are randomizing the              
% % % % % % % % imds = splitEachLabel(imds, minSetCount, 'randomize');
%total no of counts
countEachLabel(imds);
[numberoffiles,~] = size(imds.Files);
%assigning the labels into the Train Label
TTrainSmall = imds.Labels;
%assigning the value into Train images
XTrainSmall = uint8(zeros(224,224,1,numberoffiles));
for i= 1:numberoffiles
    dir = char(imds.Files(i));
    im = (imread(dir));   %i made rgb2gray as the images were color.
   XTrainSmall(:,:,1,i) = imresize(im,[224,224]);
   XTrainSmall(:,:,2,i) = imresize(im,[224,224]);
   XTrainSmall(:,:,3,i) = imresize(im,[224,224]);
    
%       XTrainSmall(:,:,1,i) = imresize(im(:,:,1),[224,224]);
%     XTrainSmall(:,:,2,i) = imresize(im(:,:,2),[224,224]);
%     XTrainSmall(:,:,3,i) = imresize(im(:,:,3),[224,224]);     
end
save('G:\LSTM\ck+\with_googlenet\XTrainSmall.mat','XTrainSmall','XTrainSmall');
save('G:\LSTM\ck+\with_googlenet\TTrainSmall.mat','TTrainSmall','TTrainSmall');
end
