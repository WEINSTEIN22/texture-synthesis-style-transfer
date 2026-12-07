# Texture Synthesis, Neural Style Transfer & Artist Classification

High school final project in Machine Learning (5 units, Israeli matriculation), 2026. Grade: 100.

The notebook and the project book are written in Hebrew.

## Overview

**Part A: Reproducing two papers.** I implemented in PyTorch the methods from two papers by Gatys et al.:
- *Texture Synthesis Using Convolutional Neural Networks* (2015)
- *A Neural Algorithm of Artistic Style* (2015/2016)

I used Gram matrices of VGG-19 features to synthesize textures from noise and transfer the style of one image to another. I also tested how changing the weights of the style layers affected the output and what happened when I applied texture synthesis to non-stationary images.

**Part B: Artist classification.** I tested whether paintings can be classified by artist using only their Gram matrices. I compared two models built on the same frozen VGG-19, on 10 artists from WikiArt:

| Model | Representation | Test accuracy |
|---|---|---|
| Model A | Spatial features (relu4_2) | 57.5% |
| Model B | Gram matrices from 5 layers | 46.7% |

Random guess: 10%.

On this dataset, Gram matrices alone captured enough information to predict the artist above chance, but the model using spatial features was more accurate.

## Files

- `texture_and_style_final.ipynb`: the full notebook, including all outputs
- `project_book.pdf`: the project book

## Running

The notebook was written for Google Colab with a GPU (Runtime → Change runtime type → T4 GPU).
Paths to the images and to the WikiArt cache are set in a single cell (Part 5).

## Notes

- The project was submitted in June 2026 and uploaded here in December 2026, after reviewing the code, fixing comments and improving the documentation.
- The project book is the version that was submitted. The notebook was re-run for this upload, so its Part B results differ slightly from the book (book: Model A 55.8%, Model B 47.5%), because GPU training is not fully deterministic.
- While reviewing the code I found that Part A uses shallower VGG-19 layers than the paper (style: conv1_1, pool1, pool2; content: conv2_2), because of the way the layers are named in the code. The notebook documents this in Part 3. The book describes the layers used in the paper.
- The Gradio demo described in the book is not included in this notebook. A demo video is linked in the book.
- I used AI tools to help write parts of the code. The design, experiments, analysis of the results and conclusions are my own.
