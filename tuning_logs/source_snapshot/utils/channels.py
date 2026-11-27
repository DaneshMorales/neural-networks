import torch

def getPauliKraus(kraus_dist: torch.Tensor): 
  pauli_operators = torch.tensor([
    [[1, 0],
    [0, 1]],     # id
    [[0, 1],
    [1, 0]],     # X
    [[0, -1j],
    [1j,0]],     # Y
    [[1, 0],
    [0, -1]],     # Z
  ], dtype=torch.complex128) 
  
  return pauli_operators * kraus_dist.sqrt()[:, None, None]

def getDepolKraus(p):
  p = torch.as_tensor(p, dtype=torch.float64)
  return getPauliKraus(torch.stack((1 - 3*p, p, p, p)))
  return getPauliKraus(torch.tensor([(1 - 3*p), p, p, p], dtype=torch.float64))

def getTwoPKraus(p):
  p = torch.as_tensor(p, dtype=torch.float64)
  return getPauliKraus(torch.stack(((1 - 2*p), p, 0, p)))

def getIndepKraus(p):
  p = torch.as_tensor(p, dtype=torch.float64)
  return getPauliKraus(torch.stack(((1-p)**2, p*(1-p), p**2, p*(1-p))))
