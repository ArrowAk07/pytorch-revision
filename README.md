# PyTorch Revision

A notebook-based study project for revising PyTorch, from creating tensors and computing gradients to building CNNs, transferring pretrained image features, and predicting words with an LSTM. Each numbered chapter pairs practice notebooks or PDF notes with a topic to revisit. Most notebooks include saved outputs for quick review.

**Maintained by Abhishek Kumar**

## Find a topic

- [Chapter index](#chapter-index) links directly to the practice material and notes.
- [Quick start](#quick-start) covers the Windows environment and Jupyter setup.
- [Dataset and notebook paths](#dataset-and-notebook-paths) explains which examples run with bundled data and which need a download.
- [Revision routes](#revision-routes) groups related chapters by what you want to practice.
- [Training loop checklist](#training-loop-checklist) covers shapes, gradients, devices, and evaluation.

## Chapter index

| Chapter | Practice and notes | What to recall |
| --- | --- | --- |
| 01 · Introduction | [Introduction PDF](01%20Introduction%20to%20PyTorch/1.0%20INTRODUCTION%20TO%20PyTorch.pdf) · [All chapter notes](01%20Introduction%20to%20PyTorch/) | Where tensors, `torch.autograd`, `torch.nn`, and optimizers fit together. |
| 02 · Tensors | [Tensor notebook](02%20Tensors%20in%20PyTorch/Tensors_In_PyTorch.ipynb) · [Notes](02%20Tensors%20in%20PyTorch/) | Create tensors, inspect shapes and dtypes, broadcast, reduce, reshape, and convert to or from NumPy. |
| 03 · Autograd | [Autograd notebook](03%20PyTorch%20autograd/PyTorch_autograd.ipynb) · [Notes](03%20PyTorch%20autograd/) | Compare hand-derived gradients with `.backward()`, clear accumulated gradients, and control tracking with `.detach()` or `torch.no_grad()`. |
| 04 · Training from scratch | [Training pipeline notebook](04%20PyTorch%20Training%20Pipeline/pytorch_training_pipeline.ipynb) | Follow a binary classifier from splitting and scaling data through forward pass, loss, manual updates, and evaluation. |
| 05 · Models and optimizers | [Module examples](05%20PyTorch%20NN%20Module/pytorch_nn_module.ipynb) · [Training with `nn.Module`](05%20PyTorch%20NN%20Module/pytorch_training_pipeline_using_nn_module.ipynb) · [Notes](05%20PyTorch%20NN%20Module/) | Register layers, define `forward()`, inspect parameters, and update them through an optimizer. |
| 06 · Datasets and batching | [Synthetic dataset](06%20Dataset%20%26%20DataLoader%20Class%20in%20PyTorch/dataset_and_dataloader.ipynb) · [Batched training](06%20Dataset%20%26%20DataLoader%20Class%20in%20PyTorch/pytorch_training_pipeline_using_dataset_and_dataloader.ipynb) · [Notes](06%20Dataset%20%26%20DataLoader%20Class%20in%20PyTorch/) | Implement `__len__` and `__getitem__`. Review batch size, shuffling, worker processes, samplers, and `collate_fn`. |
| 07 · Fashion-MNIST ANN | [ANN notebook](07%20Building%20a%20ANN%20using%20PyTorch/ann_fashion_mnist_pytorch.ipynb) · [Notes](07%20Building%20a%20ANN%20using%20PyTorch/) | Normalize images, flatten them to 784 features, and train a multilayer perceptron with ten output logits. |
| 08 · GPU training | [Device placement guide](08%20Neural%20Network%20Training%20on%20GPU/01_Steps_For_Training_A_Model_On_GPU.ipynb) · [GPU training notebook](08%20Neural%20Network%20Training%20on%20GPU/02_Training_ANN_On_GPU.ipynb) | Put the model, inputs, and labels on the same device. Review pinned memory and how batch size affects resource use. |
| 09 · Model regularization | [Regularized ANN](09%20Optimizing%20The%20Neural%20Network/GPU_Optimised_ANN.ipynb) · [Notes](09%20Optimizing%20The%20Neural%20Network/) | Compare training and evaluation accuracy. Explain dropout, batch normalization, and weight decay. |
| 10 · ANN tuning with Optuna | [ANN tuning notebook](10%20Hyperparameter%20Tuning%20of%20ANN%20Using%20Optuna/10.3%20Hyperparameter_Tuning_Of_The_ANN_Using_Optuna.ipynb) · [Sampler and pruning examples](10%20Hyperparameter%20Tuning%20of%20ANN%20Using%20Optuna/10.1%20BAYESIAN%20HYPERPARAMETER%20TUNING%20METHOD%20USING%20Optuna%20-%20%5B%20EXTRA%20%5D.ipynb) · [Notes](10%20Hyperparameter%20Tuning%20of%20ANN%20Using%20Optuna/) | Define an objective, choose a search space, compare trials, and inspect the best hyperparameters. |
| 11 · Convolutional networks | [CNN notebook](11%20Building%20CNN%20Using%20PyTorch/Building_CNN_Using_PyTorch.ipynb) · [CNN tuning notebook](11%20Building%20CNN%20Using%20PyTorch/Hyperparameter_Tuning_Of_A_CNN_Using_Optuna.ipynb) · [Notes](11%20Building%20CNN%20Using%20PyTorch/) | Track `[batch, channels, height, width]` through convolution, pooling, and flattening. |
| 12 · Transfer learning | [VGG16 notebook](12%20Transfer%20Learning%20Using%20PyTorch/Transfer_Learning_using_PyTorch.ipynb) · [Notes](12%20Transfer%20Learning%20Using%20PyTorch/) | Adapt grayscale inputs for a pretrained image model, freeze existing parameters, and train a ten-class head. |
| 13 · RNN question answering | [RNN notebook](13%20RNN%20Using%20PyTorch%20And%20Question%20Answering%20System/RNN_BASED_QUESTION_ANSWERING_SYSTEM_USING_PYTORCH.ipynb) · [Notes](13%20RNN%20Using%20PyTorch%20And%20Question%20Answering%20System/) | Encode questions, pad token sequences, and follow an embedding and a recurrent layer to the answer prediction. |
| 14 · LSTM next-word prediction | [LSTM notebook](14%20LSTM%20And%20Next%20Word%20Predictor%20Using%20Pytorch/PyTorch_LSTM_Next_Word_Prediction_Model.ipynb) · [Notes](14%20LSTM%20And%20Next%20Word%20Predictor%20Using%20Pytorch/) | Generate prefix and target pairs, pad sequences, train an LSTM, and feed a predicted word back in for multi-step prediction. |

## Quick start

From the project root in PowerShell, use Python 3.11 with the pinned Windows environment in [requirements.txt](requirements.txt).

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

1. Open the [tensor notebook](02%20Tensors%20in%20PyTorch/Tensors_In_PyTorch.ipynb) in JupyterLab and select the kernel from the new environment.
2. Run the cells in order. Restart the kernel before a fresh run so that definitions and tensor state come from the current notebook.
3. Before running a data-loading cell, check its CSV path. For relative paths, use `Path.cwd()` to see the notebook kernel's working directory.
4. For chapters with device selection, check `torch.cuda.is_available()`. CPU is enough for the fundamentals and small examples. CNN training, transfer learning, and repeated Optuna trials can take longer on CPU.

## Dataset and notebook paths

| Material | Chapters | Setup |
| --- | --- | --- |
| [Small Fashion-MNIST CSV](DATASETS/fmnist_small.csv) | 07, 12 | The bundled file has 6,000 rows, one label column, and 784 pixel columns. Chapter 07 has a copy beside its notebook. In chapter 12, replace `/content/fmnist_small.csv` with the bundled CSV path, such as `../DATASETS/fmnist_small.csv` when the kernel starts inside the chapter. |
| [Full Fashion-MNIST download instructions](DATASETS/Dataset.md) | 08–11 | The image training notebooks in these chapters read `/content/fashion-mnist_train.csv`. Download the full training CSV and point the loading cell to it locally. For a short practice run, point it to the bundled sample instead and compare results separately. |
| Remote binary-classification CSV | 04–06 | The three training pipeline notebooks load the breast cancer CSV from the URL in their loading cells. For offline use, save a copy and replace the URL with the local file path. Chapter 06 also has a self-contained synthetic dataset notebook. |
| Remote tabular example | 10 | The optional sampler and pruning notebook loads the Pima diabetes CSV from the URL in its data-loading cell. |
| [Question-answer pairs](DATASETS/100_Unique_QA_Dataset.csv) | 13 | The included file has 90 question-answer rows. A copy sits beside the notebook for its relative path. |
| Embedded practice text | 14 | The text is defined inside the notebook. Run the NLTK setup cell with internet access once to retrieve `punkt` and `punkt_tab`. |

Chapter 12 may also download VGG16 weights on its first run. Reuse a cached copy when revising offline.

## Revision routes

| Goal | Chapters | Practice |
| --- | --- | --- |
| Get comfortable with shapes and gradients | 02 → 03 | Predict the output shapes of a broadcast and a reduction. Compute the derivative of a scalar expression by hand, then compare it with `.grad`. |
| Rebuild the training loop from memory | 04 → 05 → 06 → 07 | Start with the manual update, move the model into `nn.Module`, and then add mini-batches. Inspect one batch's feature dtype, label dtype, and logit shape. |
| Diagnose performance and overfitting | 08 → 09 → 10 | Confirm device placement, compare train and evaluation behavior, and change one regularization setting at a time. Reserve a held-out test split for final evaluation when tuning. |
| Compare image model choices | 07 → 11 → 12 | Trace a single image as a flattened vector, a channel-first image, and an input to a pretrained feature extractor. Compare the models using the same data split and metric. |
| Review text and sequence modeling | 13 → 14 | Encode a sentence, inspect its padded token IDs, and compare an RNN answer prediction with an LSTM next-word prediction. |

## Training loop checklist

1. Split the data before fitting a scaler or selecting hyperparameters. Fit preprocessing on the training split and apply it to the other splits.
2. Use floating-point input features. For multiclass classification with `CrossEntropyLoss`, provide raw logits of shape `[batch, classes]` and integer class indices of shape `[batch]`.
3. Put the model and both batch tensors on the same device.
4. In training, call `model.train()`, clear gradients, compute the loss, call `loss.backward()`, and step the optimizer.
5. In evaluation, call `model.eval()` to switch dropout and batch normalization behavior and use `torch.no_grad()` to disable gradient tracking.
6. When an example fails, inspect the first failing batch's shape, dtype, and device. Check that data paths are relative to the kernel's working directory.
