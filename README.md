# Robust Dynamic Facial Expression Recognition Using Discriminative Features from LBP and RPCA with Deep Temporal Models
Code and Database Repository for our paper titled "Robust Dynamic Facial Expression Recognition Using Discriminative Features from LBP and RPCA with Deep Temporal Models," published in the journal **Scientific Reports**
## Dynamic *Navarasas* Database
We have uploaded the *Navarasas* dataset in zip format. The dataset here is uploaded as video files itself. For more detailed dataset please contact corresponding author Dr. Aparna Mohanty at [aparnamhnty@gmail.com]
## Method
This repository provides the algorithms for dynamic facial expression recognition proposed in the paper titled **"Robust Dynamic Facial Expression Recognition Using Discriminative Features from LBP and RPCA with Deep Temporal Models."** 
We propose to utilize local binary patterns (LBP) and robust principal component analysis (RPCA). We train four different CNNs namely, VGG16, GoogLeNet, ResNet-50, and TResNet over the LBP feature maps and sparse matrices obtained by robust PCA using image
sequences from CK+, Oulu-CASIA and AFEW datasets. The CNN features derived from the frames are used to form a concatenated feature matrix. Supervised learning is subsequently employed for feature fusion to derive discriminative representation. The features obtained are then fed to appropriately designed two-layer long short-term memory (LSTM) or a gated recurrent unit (GRU) or a transformer unit for classification. 

To further demonstrate the robustness of our algorithm we propose a dataset of *Navarasas* (nine emotions) collected from videos of Kathakali and Mohiniattam which are two Indian classical dance forms. Images of facial expressions in this dataset are affected by illumination
variations, heavy make-up and non-frontal face instances. 
![Screenshot of a comment on a GitHub issue showing an image, added in the Markdown, of an Octocat smiling and raising a tentacle.](Drawing6.png)

