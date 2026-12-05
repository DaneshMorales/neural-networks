

# Start Here

Motivation and backgrounds are described in the ```AMATH_649_Final_Project.ipynb``` notebook. It contains snipettes of codes used by the full wrapper classes as demonstration tools. 

Optimization requires user to specify the problem setting, which includes channel type, number of reference and input qubits, noise parameter, and optimizer choice and their hyper-parmaters. To help maintain such diverse settings, a runner wrapper class is found in ```Runner\run.ipynb```, where such configurations can be specified and simply ran easily. See ```Runner/settings``` for examples of such configurations. 

```Model``` class is wrapper class combining NN states for both FF and RBM. 
```optimizer/optimizer.py``` class contains optimizer class which merges Adam, Bee, and PSO optimizers under unified interface. 
```ff_data_collection``` contains all the jupyter notebooks used extract all the data used as a results of trainin the FF NNs
```training_results``` has a collection of csv files that contain all the data from ```ff_data_collection```
# AI Disclosure

We were assisted in AI in implementing many of the plotting and logging functionalities. Our repo combines many different optimizer usages, making it difficult and tedious for human to write and manitain the entire flow. 
The authors wrote the essential numerical computations: CI computation, channel definitions, channel application, NN state index label generations, etc. Initial usages and proof of concept runs were written and tested by hand. Merging into one single runner, were helped by AI. The interface class design were done by the authors. 
AI was able to produce a faster CI computation for symmetric codewords, making it fast and computable to optimize for larger n >> 10. 
