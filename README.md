![image](https://user-images.githubusercontent.com/1952388/177148366-bb4f2d2f-92af-4f60-a0de-ce5e3b08f135.png)

*Bright Wire* is an extensible machine learning library for .NET with optional MKL and GPU support (via CUDA).

## Getting Started

*Bright Wire* is a .net 9 class library.

The previous .net 4.6 version can be found here: https://github.com/jdermody/brightwire-v2

*Bright Wire* runs "out of the box" with its own vectorised linear algebra library.

If you have a NVIDIA GPU then you can also use GPU based computation. You will need to install
[NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) 
(and have a [Kepler or better NVIDIA GPU](https://en.wikipedia.org/wiki/CUDA#GPUs_supported)).

To enable higher performance CPU based computation on Intel hardware, *Bright Wire* also supports the Intel Math Kernel Library (MKL).

## Tutorials

* [Getting Started](https://github.com/jdermody/brightwire/wiki/0.-Getting-Started)
* [Introduction](https://github.com/jdermody/brightwire/wiki/01.-Introduction)
* [Classification Overview](https://github.com/jdermody/brightwire/wiki/02.-Classification-Overview)
* [Building a Simple Language Model](https://github.com/jdermody/brightwire/wiki/03.-Generating-Text-with-Markov-Chains)
* [Recognising Handwritten Digits (MNIST)](https://github.com/jdermody/brightwire/wiki/04.-Recognising-Handwritten-Digits-(MNIST))
* [Sentiment Analysis](https://github.com/jdermody/brightwire/wiki/05.-Sentiment-Analysis)
* [Text Clustering](https://github.com/jdermody/brightwire/wiki/06.-Text-Clustering-Four-Ways)
* [Simple Recurrent Neural Networks](https://github.com/jdermody/brightwire/wiki/07.-Teaching-a-Recurrent-Neural-Net-Binary-Addition)
* [GRU Recurrent Neural Networks](https://github.com/jdermody/brightwire/wiki/08.-GRU-Recurrent-Neural-Networks)
* [Sequence to Sequence Neural Networks with LSTM](https://github.com/jdermody/brightwire/wiki/09.-Sequence-to-Sequence-with-LSTM)
* [Convolutional Neural Networks](https://github.com/jdermody/brightwire/wiki/10.-Convolutional-Neural-Networks)

## Nuget Installation

To install the cpu version (no CUDA support) use:

```
Install-Package BrightWire
```
### MKL
To add MKL support use:

```
Install-Package BrightWire
Install-Package BrightData.MKL
```
then install the MKL.NET nuget installation for your OS, for example `Install-Package MKL.NET.win-x64`

### AVX-512
On a CPU with the AVX-512 instruction set, the BrightData.Avx512 project adds a linear algebra provider on 512 bit vectors: `context.UseAvx512()`
(`Avx512LinearAlgebraProvider.IsSupported` tells whether the machine can run it). It needs no native library.

### CUDA
To add CUDA support use:

```
Install-Package BrightWire
Install-Package BrightData.Cuda
```

## Kumo Tabular-S

Use labeled BrightData rows as context to predict classes or regression quantiles for new rows. Download the [small classifier or regressor checkpoint](https://huggingface.co/nvidia/Kumo-Tabular/tree/v1.0.1/small) once. BrightWire reads the official file directly and runs inference in .NET.

```csharp
using BrightWire.Kumo;

var model = KumoTabularSmall.Load(context.LinearAlgebraProvider, "classifier.pt");
var (classes, probabilities) = await model.PredictClassesAsync(labeledTable, queryTable);
// probabilities[row][i] is the probability of classes[i].

var regressor = KumoTabularSmall.Load(context.LinearAlgebraProvider, "regressor.pt");
var quantiles = await regressor.PredictQuantilesAsync(labeledTable, queryTable);
var median = quantiles[0][499];
```

Mark the context target in the table metadata or pass its zero-based `targetColumn`. Query tables can omit the target or retain the context schema. Feature names, types and order must match. Numeric, string, Boolean and explicitly categorical numeric features are supported. Each regression result contains 999 quantiles in the target's original units.

The table API defaults to eight estimators with a reproducible .NET seed. Pass `estimators: 1` for one forward pass on problems with up to ten classes. Larger class sets use multiple ten-way classification subtasks. For comparisons with other runtimes, `Forward` accepts already-prepared rows and returns the raw checkpoint output. Randomized feature and label choices can differ from NVIDIA's Python ensemble for the same seed. Dense projections and attention products run on the selected provider. AVX-512 matrix products respect its `MaxDegreeOfParallelism` setting.

For repeated predictions, fit the table once. The predictor keeps the fitted feature transforms and each estimator’s column and in-context attention keys and values on the selected provider. Multiple estimators share model weights. Dispose the predictor to release the cache.

```csharp
using var fitted = await model.FitAsync(labeledTable);
var first = await fitted.PredictClassesAsync(firstQueryTable);
var second = await fitted.PredictClassesAsync(secondQueryTable);
```

A fitted regressor exposes `PredictQuantilesAsync(queryTable)`. For already-prepared rows, use `PrepareContext(contextRows, labels, categorical)` and call `Predict(queryRows)` on its result. The one-shot methods release each estimator’s context after use.

To use cross-attention independently, create a layer with `graphFactory.CreateCrossAttention(size, heads)` and call `layer.Attend(queryRows, memoryRows)`. Both matrices use the layer's provider and feature width. The output has one row per query. Dispose the layer and the returned matrix when finished.

To run the reference tests, set `BRIGHTWIRE_KUMO_SMALL` to a directory containing both official checkpoints and run the BrightWire unit tests. [Kumo Tabular paper](docs/papers/2611.23001v1.pdf)

### Training and fine-tuning

Each training step takes two labeled tables with the same schema. Split the rows into a context and a separate query. The context determines the feature encoding, class vocabulary and regression target scaling. The trainer predicts the query targets, reports the mean loss before the update and updates the model weights.

```csharp
using BrightData.Avx512;
using BrightData.Cuda;
using BrightWire.Kumo;

var provider = context.UseCuda(); // For an AVX-512 CPU, use context.UseAvx512().
var model = KumoTabularSmall.Load(provider, "classifier.pt");
// For training from scratch, use KumoTabularSmall.Create(provider, classifier: true, seed: 39).
using var trainer = model.CreateTrainer();

var loss = await trainer.TrainStepAsync(labeledContext, labeledQuery);
// Repeat TrainStepAsync on further episodes. Vary seed to change the feature transformation and ordering.
var trained = trainer.ExportModel();
trained.Save("classifier-tuned.bwkumo");
```

For regression, load `regressor.pt` or create a model with `classifier: false`. Regression minimizes mean pinball loss across 999 quantiles. Classification minimizes cross-entropy over up to ten context classes per episode. Every query class must appear in its context. Use `TrainStep` directly for already-prepared rows and targets.

The trainer uses full-precision SGD with a default learning rate of `0.001` and global gradient norm limit of `1`. Set `maxGradientNorm: 0` to disable clipping. Both providers run the training matrix products, their backward passes and parameter updates. Training retains block inputs and replays bounded batches during backpropagation. Long attention sequences use query tiles that keep the full labeled context. CUDA runs tensor rearrangement, normalization, activations and grouped attention on the GPU when its driver accepts the bundled transformer kernels. Older drivers use the portable implementation. Feature preparation and reporting the loss use the CPU. Load the exported checkpoint on either provider to predict or resume training.

## Features

### Neural Networks
* Feed Forward, Convolutional, Bidirectional and Sequence to Sequence (seq2seq) network architectures
* LSTM, GRU, Simple, Elman and Jordan recurrent neural networks
* L2, Dropout and DropConnect regularisation
* Relu, LeakyRelu, Sigmoid, Tanh and SoftMax activation functions
* Gaussian, Xavier and Identity weight initialisation
* Cross Entropy, Quadratic and Binary cost functions
* Momentum, NesterovMomentum, Adagrad, RMSprop and Adam gradient descent optimisations

### Bayesian
* Naive Bayes
* Multinomial Bayes
* Multivariate Bernoulli
* Markov Models

### Unsupervised
* K Means clustering
* Hierarchical clustering
* Non Negative Matrix Factorisation
* Random Projection

### Tree Based
* Decision Trees
* Random Forest

### Ensemble Methods
* Stacking

### Other
* K Nearest Neighbour classification
* In-memory and file based data processing
