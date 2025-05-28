import random
from collections import deque
import numpy as np

class ReplayBuffer:
    def __init__(self, capacity):

        """
        Inizializza il buffer di replay con una capacità massima. La struttura dati utilizzata è una deque, una queue
        che permette di aggiungere e rimuovere elementi da entrambe le estremità in modo efficiente.
        """
        self.buffer = deque(maxlen=capacity)

    def store(self, state, action, reward, next_state, done):

        """
        Memorizza una transizione nel buffer di replay. Ogni transizione è una tupla che contiene lo stato corrente,
        l'azione compiuta, la ricompensa ricevuta, lo stato successivo e un flag che indica se l'episodio è terminato.
        """
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):

        """
        Campiona un batch casuale di transizioni dal buffer di replay. Se il buffer non contiene abbastanza transizioni,
        restituisce un batch di dimensione minore.
        """
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return np.array(states), actions, rewards, np.array(next_states), dones

    def __len__(self):
        """
        Restituisce la lunghezza attuale del buffer di replay, ovvero il numero di transizioni memorizzate.
        """
        return len(self.buffer)

    def can_sample(self, batch_size):
        """
        Controlla se il buffer di replay contiene abbastanza transizioni per campionare un batch di dimensione batch_size.
        Restituisce True se il buffer contiene almeno batch_size transizioni, altrimenti False.
        """
        return len(self.buffer) >= batch_size