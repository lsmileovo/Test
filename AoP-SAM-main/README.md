# AoP-SAM 
The **Segment Anything Model (SAM)** has proven to be a powerful foundation model for segmentation, demonstrating robust zero-shot generalization through prompt engineering. 
However, relying on manual prompts is impractical for real-world applications, especially on edge devices that require rapid prompt provision and resource efficiency. 
In this paper, we propose the Automation of Prompts for SAM (**AoP-SAM**), a novel approach that learns to predict the locations of essential prompts (**Prompt Predictor**) and is integrated with the Adaptive Sampling and Filtering (**ASF**) technique. 
This method automatically generates essential prompts for segmentation, thereby eliminating the need for manual prompt provision. 
We employ a simple yet efficient model that detects essential entities from entire images and identifies the optimal locations of potential prompts for segmentation, leveraging SAM’s image embeddings while ensuring its zero-shot generalization without fine-tuning. 
Moreover, we propose ASF to collect essential prompts in a coarse-to-fine manner, significantly improving prompt and mask generation efficiency by greatly reducing redundant mask refinements. 
We evaluate AoP-SAM on three datasets and demonstrate that our approach substantially enhances prompt and mask generation efficiency compared to previous prompting methods while matching the performance of segmentation. This improves the accuracy and efficiency of SAM in segmentation applications on edge devices.

A brief introduction of how we **AoP-SAM** do!
<p float="left">
<img src="assets/AoP-SAM_Overview.png?raw=true" 
     style="width:100%;display:block; margin:auto;" />
</p>
The architecture of our proposed AoP-SAM consists of two key components: the Prompt Predictor and the Adaptive Sampler and Filter (ASF). The Prompt Predictor operates by taking the Image Input and the computed Image Embedding from SAM's Image Encoder as inputs. It then generates a Prompt Confidence Map that highlights potential locations for Prompt Candidates. During test-time, these candidates are adaptively sampled and filtered by predicting which prompts might result in redundant masks in ASF by using the generated masks as references. This process removes unnecessary prompts, and only essential prompts are utilized for generating final mask results.


&nbsp;
# Quick Start

### 1. Installation
The code requires `python>=3.8`, as well as `pytorch>=1.7` and `torchvision>=0.8`. 
Please follow the instructions [here](https://pytorch.org/get-started/locally/) to install both PyTorch and TorchVision dependencies. Installing both PyTorch and TorchVision with CUDA support is strongly recommended.

We also prepare a enviroment.yaml for a quick installation. The `environment.yaml` already includes the core dependencies.
```
conda env create -f environment.yaml
```

The following optional dependencies are necessary for mask post-processing, saving masks in COCO format, the example notebooks, and exporting the model in ONNX format. `jupyter` is also required to run the example notebooks.

```
pip install opencv-python pycocotools matplotlib onnxruntime onnx
```

### 2. Image Encoder and AoP-SAM Demo

Three model versions of the model are available with different backbone sizes. 
These models can be instantiated by running. Click the links below to download the checkpoint for the corresponding model type.

- `vit_h`: [ViT-H SAM model.](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth)
- `vit_l`: [ViT-L SAM model.](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth)
- `mobile_sam`: please see [Mobile SAM](https://github.com/ChaoningZhang/MobileSAM) for more details.

### 3. Demo

You can use the [provided script](./run.sh) to get start after setting the arguments properly.

We further prepaer a [jupyter notebook demo](./run_example.ipynb) for visualization. After setting up the environment, select `AoP-SAM` kernel in the running notebook. 

### 4. Dataset

SA-1B Dataset: See [here](https://ai.facebook.com/datasets/segment-anything/) for an overview of the datastet. The dataset can be downloaded [here](https://ai.facebook.com/datasets/segment-anything-downloads/).

COCO Dataset: See [here](https://cocodataset.org/#home) for an overview of the datastet. The dataset can be downloaded [here](http://images.cocodataset.org/zips/test2014.zip). 

VLIS Dataset: See [here](https://cocodataset.org/#home) for an overview of the datastet (same as COCO Dataset). The dataset can be downloaded [here](http://images.cocodataset.org/zips/val2017.zip).

### 5. Evaluation

Evaluation scripts are provided for:

- [SA-1B](./scripts/cal_iou_sa.py) 

- [COCO + LVIS](./scripts/cal_iou_coco_lvis.py) 

### 6. Segment Anything

For more details on SAM, please refer to the [Offical Repository](https://github.com/facebookresearch/segment-anything).

## License

The repository  is licensed under the [Apache 2.0 license](LICENSE).

## Citing AoP-SAM

If you think AoP-SAM is helpful for your research, please cite it as:

```
@inproceedings{chen2025aop,
  title={AoP-SAM: Automation of Prompts for Efficient Segmentation},
  author={Chen, Yi and Son, Muyoung and Hua, Chuanbo and Kim, Joo-Young},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={39},
  number={2},
  pages={2284--2292},
  year={2025}
}
```
