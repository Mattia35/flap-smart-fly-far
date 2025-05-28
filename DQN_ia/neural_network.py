import torch
import torch.nn as nn
import torch.nn.functional as F

"""
Definizione della rete neurale per l'approssimazione della Q-function. Questa rete prende in input
 lo stato dell'ambiente e restituisce i valori Q per ogni azione possibile.
 """
class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(QNetwork, self).__init__()
        """
        Definizione dei layer della rete neurale. Si utilizzano due layer fully connected (fc1 e fc2)
        con funzioni di attivazione ReLU. I layer sono dei filtri che raffinano i dati grezzi dello stato posto in input.
        L'output della rete è dato da un ulteriore layer fully connected che restituisce i valori Q per ogni azione.
        """
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.out = nn.Linear(128, action_dim)

    """
    Definizione del metodo forward che definisce il passaggio in avanti della rete neurale (x è lo stato).
    In questo caso, si applicano le funzioni di attivazione ReLU dopo i primi due layer.
    Infine, si restituiscono i valori Q per ogni azione possibile.
    """
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)