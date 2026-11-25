Config for optimization

# Configuration for Problem
Specifies which channel, which error param, how many references, encoding type, model Type
ProblemConfig = {
    m : int,
    n : int,
    dR = 2 : int,
    dA = 2 : int,

    basisType = "raw" | "schmidt",
    encoding  = "d-ary" | "one-hot" | "bitstring",

    "" For usual channels, p will be a single float, but for GAD may be a tuple of floats  ""
    p : float | (float),
    channelType = "Depol" | "TwoPauli" | "IndepXZ" | "GAD" | ...,

    modelType = "FF" | "RBM",
    "" Specifies the shape of the layers for FF, or number of hidden nodes for RBM ""
    modelSpec : Any
}

IMPORTANT: Contiutation of error param will require its own logic. The min and max will be specified in its own config specified later

# Optimizer Config
Specifies which optimizer will be used, and its necessary hyper-params
OptimizerConfig = {
    optimizerType = "Adam" | "Bee" | "PSO",

    "" Necessary hyperparam such as learning rate, betas for FF, or particle count for PSO, etc. ""
    **kwarg : ANY
}

TODO: certaintly different problem statement will be best performing at different optimizer config.
Finding the correct mapping will be the task of tuner.


# ContinuationConfig
Handles when and how often to increment p.
NOT YET IMPLEMENTED


## General Plan

Here we quickly outline the structure of the codebase.

1. Configure the problem setting. Configure optimizer setting.

2. Obtain model wrapper.
The model wrapper will be a class initilized by the config setting variables.
It will hold as field:
    a) the model
    b) history of training over epoch
    c) config settings
Will also expose as methods
    a) train(Epoch, showProgress = True, etc.)
        - will train the model for said number of Epoch
        - Perhaps plotting config should be given here
    b) getBestModel() -> returns deep copy of the optimal state
    c) updateOptimConfig() -> creates a new optimizer starting from the current best Model.


The idea is to allow easy singular way to specify the problem and train and tune the hyper param by simply setting the config.



TODO: Need a folder perhaps of just models, which specifies 

class Model():
    init(problemConfig)
        -> field labels
    getState()
        :: now with labels in the field, no need to pass anything.
    getParams()

^ To be used to unify the pass to optimizer

class Optimizer():
    init(model, optimConfig)

    train(Epochs)