%% Download Image Data
% The category classifier will be trained on images from
% <http://www.vision.caltech.edu/Image_Datasets/Caltech101 Caltech 101>.
% Caltech 101 is one of the most widely cited and used image data sets,
% collected by Fei-Fei Li, Marco Andreetto, and Marc 'Aurelio Ranzato.

% Download the compressed data set from the following location
%%%%%%%%%%%%%url = 'http://www.vision.caltech.edu/Image_Datasets/Caltech101/101_ObjectCategories.tar.gz';
% Store the output in a temporary folder
% % % % % % % % % % % % outputFolder = fullfile(tempdir, 'caltech101'); % define output folder
% % % % % % % % % % % % % % % % % % outputFolder = 'E:\Aparna\101_ObjectCategories'; % define output folder

outputFolder = 'G:\LSTM\ck+\with_googlenet'; % define output folder


%%
% Note: Download time of the data depends on your internet connection. The
% next set of commands use MATLAB to download the data and will block
% MATLAB. Alternatively, you can use your web browser to first download the
% dataset to your local disk. To use the file you downloaded from the web,
% change the 'outputFolder' variable above to the location of the
% downloaded file.

% % % % % % % % % % % % if ~exist(outputFolder, 'dir') % download only once
% % % % % % % % % % % %     disp('Downloading 126MB Caltech101 data set...');
% % % % % % % % % % % %     untar(url, outputFolder);
% % % % % % % % % % % % end

%% Load Images
% Instead of operating on all of Caltech 101, which is time consuming, use
% three of the categories: airplanes, ferry, and laptop. The image category
% classifier will be trained to distinguish amongst these six categories.

%%%%%%%%%%%%%rootFolder = fullfile(outputFolder, '101_ObjectCategories');
rootFolder = fullfile('G:\LSTM\ck+\un_augmented_training_properly_numbered');
%%%%%%%%%%%%%%%%%%%% categories = {'airplanes', 'ferry', 'laptop'};
categories = {'1', '2', '3', '4', '5'};

%%
% Create an |ImageDatastore| to help you manage the data. Because
% |ImageDatastore| operates on image file locations, images are not loaded
% into memory until read, making it efficient for use with large image
% collections.
imds = imageDatastore(fullfile(rootFolder, categories), 'LabelSource', 'foldernames');

%%
% The |imds| variable now contains the images and the category labels
% associated with each image. The labels are automatically assigned from
% the folder names of the image files. Use |countEachLabel| to summarize
% the number of images per category.
tbl = countEachLabel(imds)
%%
% Because |imds| above contains an unequal number of images per category,
% let's first adjust it, so that the number of images in the training set
% is balanced.

% minSetCount = min(tbl{:,2}); % determine the smallest amount of images in a category
% 
% Use splitEachLabel method to trim the set.
% imds = splitEachLabel(imds, minSetCount, 'randomize');
% 
% Notice that each set now has exactly the same number of images.
% countEachLabel(imds)

%%
% Below, you can see example images from three of the categories included
% in the dataset.

% Find the first instance of an image for each category
% % % % % % % % % % % % % % % % airplanes = find(imds.Labels == 'airplanes', 1);
% % % % % % % % % % % % % % % % ferry = find(imds.Labels == 'ferry', 1);
% % % % % % % % % % % % % % % % laptop = find(imds.Labels == 'laptop', 1);
% % % % % % % % % % % % % % % %
% % % % % % % % % % % % % % % % figure
% % % % % % % % % % % % % % % % subplot(1,3,1);
% % % % % % % % % % % % % % % % imshow(imds.Files{airplanes})
% % % % % % % % % % % % % % % % subplot(1,3,2);
% % % % % % % % % % % % % % % % imshow(imds.Files{ferry})
% % % % % % % % % % % % % % % % subplot(1,3,3);
% % % % % % % % % % % % % % % % imshow(imds.Files{laptop})



% a = find(imds.Labels == '1', 1);
% b = find(imds.Labels == '2', 1);
% c = find(imds.Labels == '3', 1);
% d = find(imds.Labels == '4', 1);
% e = find(imds.Labels == '5', 1);
% f = find(imds.Labels == '6', 1);
% g = find(imds.Labels == '7', 1);
% h = find(imds.Labels == '8', 1);
% q = find(imds.Labels == '9', 1);
% r = find(imds.Labels == '10',1);
% s=  find(imds.Labels == '11',1);
% t=  find(imds.Labels == '12',1);

% figure
% subplot(4,3,1);
% imshow(imds.Files{1})
% subplot(4,3,2);
% imshow(imds.Files{57})
% subplot(4,3,3);
% imshow(imds.Files{113})
% subplot(4,3,4);
% imshow(imds.Files{169})
% subplot(4,3,5);
% imshow(imds.Files{225})
% subplot(4,3,6);
% imshow(imds.Files{281})
% subplot(4,3,7);
% imshow(imds.Files{337})
% subplot(4,3,8);
% imshow(imds.Files{393})
% subplot(4,3,9);
% imshow(imds.Files{449})
% subplot(4,3,10);
% imshow(imds.Files{505})
% subplot(4,3,11);
% imshow(imds.Files{801})
% subplot(4,3,12);
% imshow(imds.Files{801})
% subplot(4,3,10);

%% Download Pre-trained Convolutional Neural Network (CNN)
% Now that the images are prepared, you will need to download a pre-trained
% CNN model for this example. There are several pre-trained networks that
% have gained popularity. Most of these have been trained on the ImageNet
% dataset, which has 1000 object categories and 1.2 million training
% images[1]. "AlexNet" is one such model and can be downloaded from
% MatConvNet[2,3]:

% Location of pre-trained "AlexNet"
%%%%%%%%%%%%%cnnURL = 'http://www.vlfeat.org/matconvnet/models/beta16/imagenet-caffe-alex.mat';
% Store CNN model in a temporary folder
% % % % % % % % % % % % % cnnMatFile = fullfile(tempdir, 'imagenet-caffe-alex.mat');
save imds