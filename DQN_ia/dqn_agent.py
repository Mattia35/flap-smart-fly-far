import torch
import random
import numpy as np
from DQN_ia.neural_network import QNetwork
from collections import deque
import torch.nn.functional as F
import torch.optim as optim

class DQNAgent:
    def __init__(self, state_dim, action_dim, gamma=0.99, lr=5e-4, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01, target_update_freq=350):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_start = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.target_update_freq = target_update_freq
        self.step_counter = 0

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        """
        Inizializzazione della rete neurale Q e della rete target. La rete target viene inizializzata con gli stessi pesi
        della rete Q e viene aggiornata periodicamente per stabilizzare l'apprendimento. Inoltre viene settato il modo di
        esecuzione della rete target in modalità eval per evitare che i pesi vengano aggiornati durante il forward pass,
        il che è importante per la stabilità dell'algoritmo DQN (disattivazione dei comportamenti casuali utili durante
        la fase di training).
        """
        self.q_network = QNetwork(state_dim, action_dim).to(self.device)
        self.target_network = QNetwork(state_dim, action_dim).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)

    """
    Funzione che ha il compito di selezionare che azione fare, usando una strategia chiamata ε-greedy:
	•	Con una certa probabilità (epsilon) fa un’azione casuale (esplora)
	•	Altrimenti sceglie l’azione migliore secondo la rete neurale
    """
    def select_action(self, state):

        """ 
        Con una certa probabilità (epsilon) fa un'azione casuale (esplora)
        """
        if np.random.rand() < self.epsilon:
            if np.random.rand() < 0.13:
                return 1  # Flap
            else:
                return 0  # No flap

        """ 
        Altrimenti passa lo stato alla rete neurale per ottenere i valori Q. Per farlo lo rende una batch (lista di stati, 
        prima della forma di tensore di PyTorch, e poi aggiungengo una dimensione per renderlo a tutti gli effetti 
        una lista) e lo sposta sul dispositivo (CPU o GPU).
        """
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        """
        Disabilita il calcolo dei gradienti (parametri utili durante la fase di training per calcolare l'errore) 
        per evitare di accumulare gradienti durante la fase di inferenza (di previsione dell'azione).
        """
        with torch.no_grad():

            """
            Passa lo stato alla rete neurale per ottenere i valori Q
            per ogni azione possibile. La rete neurale restituisce un tensore con i valori Q per ogni azione.
            """
            q_values = self.q_network(state)

        """ 
        Restituisce l'indice dell'azione con il valore Q più alto (la migliore azione secondo la rete neurale).
        """
        return q_values.argmax().item()



    def train(self, batch):

        """
        Definisce il batch di esperienze (stati, azioni, ricompense, stati successivi e flag di terminazione). La struttura
        del batch è una tupla che contiene una lista di stati (che sono a loro volta liste), una lista di azioni, 
        una lista di ricompense,buna lista di stati successivi (che sono a loro volta liste) e una lista di flag di 
        terminazione (True/False).
        """
        states, actions, rewards, next_states, dones = batch

        """
        Converte gli stati, le azioni, le ricompense, gli stati successivi e i flag di terminazione in tensori PyTorch
        e li sposta sul dispositivo (CPU o GPU). Inoltre, le azioni, le ricompense i flag di terminazione vengono 
        convertiti in batch di dimensione 1 (aggiungendo una dimensione) per essere compatibili con la rete neurale.
        """
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

        """
        Il batch di stati e di azioni compiute viene passato nella q_network per calcolare i Q-values correnti (i pesi).
	    Successivamente estrae solo il Q-value corrispondente all’azione effettivamente eseguita in ogni stato (gather prende
        in input 1 che sta ad indicare la selezione della colonna associata all'azione specifica).
        """
        current_q = self.q_network(states).gather(1, actions)

        """
        Disabilita il calcolo dei gradienti, perchè usata per calcolare i Q-values per gli stati successivi, e 
        successivamente calcola e prende i valori massimi rappresentanti l'azione più valida per ogni stato, e lo rende
        dimensionalmente uguale alle altre strutture dones e rewards. 
        Poi, calcola il Q-value target utilizzando la formula di Bellman.
        La formula di Bellman è Q(s, a) = r + γ * max(Q(s', a')) dove:
        - Q(s, a) è il Q-value corrente per lo stato s e l'azione a
        - r è la ricompensa ottenuta
        - γ è il fattore di sconto (gamma)
        - max(Q(s', a')) è il massimo Q-value per lo stato successivo s' su tutte le azioni possibili a'
        Il parametro dones viene utilizzato per gestire gli stati terminali, in cui il Q-value target è 
        semplicemente la ricompensa ottenuta (poiché non ci sono stati successivi).
        """
        with torch.no_grad():
            next_q = self.target_network(next_states).max(1)[0].unsqueeze(1)
            target_q = rewards + (1 - dones) * self.gamma * next_q

        """
        F.mse_loss è la Mean Squared Error (errore quadratico medio): misura quanto sbaglia la rete nelle sue stime 
        di Q(s, a) rispetto ai valori target.
        """
        loss = F.smooth_l1_loss(current_q, target_q)
        #print(f"Loss: {loss.item()}")

        """
        Ottimizza la rete neurale Q utilizzando l'ottimizzatore Adam. Prima azzera i gradienti accumulati,
        poi calcola il gradiente del loss rispetto ai pesi della rete neurale e infine aggiorna i pesi della rete neurale.
        Questo processo di ottimizzazione permette alla rete neurale di apprendere dai dati e migliorare 
        le sue stime dei Q-values.
        """
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)  # Clipping dei gradienti per stabilità
        self.optimizer.step()

        """
        Aggiorna il valore di epsilon per la strategia ε-greedy, riducendolo gradualmente per favorire 
        # l'esplorazione iniziale e l'exploitation successiva.
        """
        #if self.epsilon > self.epsilon_min:
        #    self.epsilon -= 1e-3
        #    self.epsilon = max(self.epsilon, self.epsilon_min)

        """
        Incrementa il contatore dei passi e, se raggiunge la frequenza di aggiornamento della rete target,
        aggiorna i pesi della rete target con quelli della rete Q. Questo processo di aggiornamento periodico
        della rete target aiuta a stabilizzare l'apprendimento, poiché la rete target fornisce stime più stabili
        dei Q-values per gli stati successivi.
        """
        self.step_counter += 1
        if self.step_counter % self.target_update_freq == 0:
            self.update_target_network()

    def update_target_network(self):
        self.target_network.load_state_dict(self.q_network.state_dict())


