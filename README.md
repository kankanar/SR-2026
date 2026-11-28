# Robust Dynamic Facial Expression Recognition Using Discriminative Features from LBP and RPCA with Deep Temporal Models
Code and Database Repository for our paper titled "Robust Dynamic Facial Expression Recognition Using Discriminative Features from LBP and RPCA with Deep Temporal Models," published in the journal **Scientific Reports**
## Dynamic *Navarasas* Database
The Dynamic Navarasa dataset was developed using publicly available YouTube videos of Kathakali and Mohiniyattam performances.

The repository provides the original video URLs, corresponding timestamps, emotion labels, and source information to support research traceability and reproducibility. The original YouTube videos are hosted on their respective channels and are not redistributed through this repository.

The videos and associated performance images remain subject to the copyright and usage conditions of their respective rights holders. Their inclusion as source references does not imply permission for redistribution or republication.

For further information about the dataset and research access, please contact the corresponding author, Dr. Aparna Mohanty, at [aparnamhnty@gmail.com]

Table 1. YouTube Video Sources and Emotion-wise Temporal Segments

| YouTube URL | Emotion (Rasa) | Timestamp(s) / Description} |
| --- | --- |--- |
| https://www.youtube.com/watch?v=vzy1itbPJGk | All Navarasas | From 1:45 seconds onwards, audio narration explicitly announces each Navarasa |
| https://www.youtube.com/watch?v=1uIan6u3UrQ | All Navarasas | Audio narration explicitly announces and explains each Navarasa  |
| https://www.youtube.com/watch?v=sSdMUaF3-18 | All Navarasas | Audio narration explicitly announces and explains each Navarasa |
| https://www.youtube.com/watch?v=BzSnQSDfYfg | All Navarasas | Audio narration explicitly announces and explains each Navarasa |
| https://www.youtube.com/shorts/tfh-lAB-D3g | All Navarasas | Short-format video with narrated Navarasa explanations |
| https://www.youtube.com/shorts/5EX57BVUFis | All Navarasas | Short-format video with narrated Navarasa explanations |
| https://www.youtube.com/watch?v=a67owcFlZoI | All Navarasas | Voice-guided explanation of each Navarasa at regular intervals |
| https://www.youtube.com/watch?v=Rne2xXCzEmA | All Navarasas | Voice-guided explanation of each Navarasa at regular intervals |
| https://www.youtube.com/watch?v=H6sNM-1mV3I | All Navarasas | All annotations are provided in the video |
| https://www.youtube.com/watch?v=yGV6w3a_yLQ | All Navarasas | All annotations are available in the video |

  

## Method
This repository provides the algorithms for dynamic facial expression recognition proposed in the paper titled **"Robust Dynamic Facial Expression Recognition Using Discriminative Features from LBP and RPCA with Deep Temporal Models."** 
We propose to utilize local binary patterns (LBP) and robust principal component analysis (RPCA). We train four different CNNs, namely VGG16, GoogLeNet, ResNet-50, and TResNet, over the LBP feature maps and sparse matrices obtained by robust PCA using image
sequences from CK+, Oulu-CASIA, and AFEW datasets. The CNN features derived from the frames are used to form a concatenated feature matrix. Supervised learning is subsequently employed for feature fusion to derive a discriminative representation. The features obtained are then fed to an appropriately designed two-layer long short-term memory (LSTM) or a gated recurrent unit (GRU), or a transformer unit for classification. 

To further demonstrate the robustness of our algorithm, we propose a dataset of *Navarasas* (nine emotions) collected from videos of Kathakali and Mohiniattam, which are two Indian classical dance forms. Images of facial expressions in this dataset are affected by illumination
variations, heavy make-up, and non-frontal face instances. 
![Screenshot of a comment on a GitHub issue showing an image, added in the Markdown, of an Octocat smiling and raising a tentacle.](Drawing6.png)
### Local binary pattern
Local binary pattern is a visual texture feature that has been used extensively in image classification. LBP operator is robust against monotonic gray-scale changes, for example, due to illumination variations. The computational simplicity of the operator
enables analyzing images in real-time. The LBP operator assigns a binary label to every pixel of an image by considering 3×3 neighborhoods wherein the center pixel value is used as a threshold. The histograms of the labels can be used as a local texture
feature descriptor.
### Robust PCA Feature
A facial-expression sequence can be decomposed into a neutral (low-rank) component and an expression (sparse) component. The sparse part is appealing as a feature because it removes identity information and smooth, textureless regions. Following Candès *et al.*, we stack vectorized video frames into a data matrix $D \in \mathbb{R}^{m\times n}$, assumed to decompose as $D = E + A$, where $𝐴$ is low-rank (neutral face) and $E$ is sparse (expression). Robust PCA solves this via the relaxed problem 
```math
\min_{A,E} ||A||_* + \gamma ||E||_1  \; \; s.t \; \; D = A+E,
```
known as Principal Component Pursuit (PCP), yielding the low-rank matrix $A$ and sparse matrix $E$.
### Learning features using CNNs
We show that LBP maps and RPCA sparse components both capture discriminative information for facial-expression classification. Instead of training a single CNN on raw grayscale frames, we train two separate CNNs (VGG16/GoogLeNet/ResNet/TResNet) on (i) LBP feature maps and (ii) RPCA sparse images. Their penultimate-layer features are then fed into separate LSTMs/GRUs/Transformers. Let $L$ be features from the LBP-CNN and $E$ from the RPCA-CNN. We also train models on the concatenated feature matrix $X=[EL]$, which consistently improves classification accuracy.
### Feature Fusion
Considering all training frames and their corresponding LBP feature maps, we extract CNN features from the CNN that is trained using LBP feature maps. We denote this CNN features from CNN which is trained using LBP feature maps as $L=[l_1,l_2,...,l_N]$ where $l_i \in \mathbb{R}^{4096}$. Similarly, for the same image frames, we extract the sparse component of RPCA and train another CNN using this sparse component. Features extracted from this sparse-component-trained CNN are denoted as $E=[e_1,e_2,...,e_N]$ where $e_i \in \mathbb{R}^{4096}$. The objective of recovering a fused representation from these concatenated features can be formulated as follows:
```math
\min_{W,S} \; \frac{1}{2} ||X - XW||_F^2 + \frac{1}{2}||XWS - H||_F^2 + \lambda ||W||_F^2 + \alpha ||S||_F^2
```
### LSTM-based classification
The CNNs (VGG16, GoogLeNet, ResNet-50, TResNet) applied to LBP and RPCA-sparse images extract only per-frame appearance features, so we use LSTMs to model long-term spatiotemporal structure. We concatenate the two CNN feature streams into a single sequence and feed it to a two-layer LSTM, which we found optimal for both CK+ and Oulu-CASIA. For VGG16 features, layers of 4096→1024→64 units performed best; for GoogLeNet, 1024→100→6 worked well. A final fully connected layer produces the expression classification. LSTMs maintain temporal memory through gated cell updates, enabling robust sequence modeling.
### Gated Recurrent Unit (GRU) based classification
We also use a GRU-based classifier for facial-expression recognition in videos. GRUs simplify LSTMs by merging the input and forget gates into a single update gate and adding a reset gate. Like LSTMs, they control information flow over time but without a separate memory cell.
The concatenated CNN feature sequence (from LBP and RPCA streams) is fed into GRU layers to model temporal dependencies. GRUs handle both short- and long-term patterns: the reset gate focuses on short-term cues, while the update gate preserves long-term information. Their simpler structure and strong performance have made GRUs increasingly popular for emotion recognition.
### Transformer-based classification
Transformers are encoder-decoder models that rely solely on self-attention to compute input-output representations, without RNNs or CNNs. Each encoder layer has multi-head self-attention and feed-forward networks, while the decoder adds attention over encoder outputs.

In this work, we use a vision-specific transformer encoder for spatio-temporal facial-expression recognition. Instead of text, the transformer receives fused CNN features from LBP and RPCA streams as sequential visual embeddings, following the design of feature-driven Vision Transformers. This allows the model to capture dynamic FER patterns effectively.
