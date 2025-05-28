import asyncio
import sys
import math

import torch
import pygame
from pygame.locals import K_ESCAPE, K_SPACE, K_UP, KEYDOWN, QUIT
from ultralytics import YOLO

"""Importo l'agente di rl dalla cartella DQN_ia"""
from DQN_ia.dqn_agent import DQNAgent
from DQN_ia.reply_buffer import ReplayBuffer

from .entities import (
    Background,
    Floor,
    GameOver,
    Pipes,
    Player,
    PlayerMode,
    Score,
    WelcomeMessage,
)
from .utils import GameConfig, Images, Sounds, Window


class Flappy:
    def __init__(self):
        pygame.init()
        window = Window(288, 512)
        screen = pygame.display.set_mode((window.width, window.height))
        images = Images()
        self.model = YOLO("src/yolo_medium_v4.pt")
        self.episode = 0

        """Setup dell'agente DQN"""
        self.state_dim = 4 # coordinate bird_y, distanza x e y rispetto al buco tra i tubi
        self.action_dim = 2 # due decisioni flap = 1 e no_flap = 0
        self.agent = DQNAgent(self.state_dim, self.action_dim) # creo l'agente con il numero totale di input e output
        self.buffer = ReplayBuffer(capacity=10000) # creo il buffer con capacità massima di esperienze a 10000
        self.batch_size = 64 # dimensione del mini-batch utilizzato per il train (64 esperienze casuali dal buffer per fare una singola iterazione)
        
        
        self.config = GameConfig(
            screen=screen,
            clock=pygame.time.Clock(),
            fps=30,
            window=window,
            images=images,
            sounds=Sounds(),
        )
    
    def get_state_from_yolo(self, results):
        min_dist = float('inf')
        bird_box = None
        pipe_box = None
        pipes_fake = []
        pipes = []
        upper_pipe = None
        lower_pipe = None 

        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            if cls_id == 0:
                bird_box = (x1, y1, x2, y2)
                break
        
        if bird_box is None:
            return None
    
        bird_x = (bird_box[0] + bird_box[2]) / 2
        bird_y = (bird_box[1] + bird_box[3]) / 2
        bird_center = (bird_x, bird_y)

        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            if cls_id == 1:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                pipes_fake.append((x1, y1, x2, y2))
                pipe_x = (x1 + x2) / 2
                pipe_y = (y1 + y2) / 2
                pipe_center = (pipe_x, pipe_y)
                if pipe_x >= bird_x:
                    dist = ((pipe_center[0] - bird_center[0]) ** 2 + (pipe_center[1] - bird_center[1]) ** 2) ** 0.5
                    if dist < min_dist:
                        min_dist = dist
                        pipe_box = (x1, y1, x2, y2)

        if pipe_box is None:
            return [bird_y / 512, self.player.vel_y / self.player.max_vel_y, 0.0, 0.0]
        
        for pipe in pipes_fake: 
            if abs(pipe[0] - pipe_box[0]) <= 10 :
                pipes.append(pipe)

        if len(pipes) < 2:
            return [bird_y / 512, self.player.vel_y / self.player.max_vel_y, 0.0, 0.0]
        
        if pipes[0][1] < pipes[1][1]:
            upper_pipe = pipes[0]
            lower_pipe = pipes[1]
        else:
            upper_pipe = pipes[1]
            lower_pipe = pipes[0]

        gap_box = (upper_pipe[0], upper_pipe[3], lower_pipe[2], lower_pipe[1])
        
        gap_center_x = (gap_box[0] + gap_box[2]) / 2
        gap_center_y = (gap_box[1] + gap_box[3]) / 2

        delta_x = (gap_center_x - bird_center[0]) / 288
        delta_y = (gap_center_y - bird_center[1]) / 512

        return [bird_y / 512, self.player.vel_y / self.player.max_vel_y, delta_x, delta_y]  # normalizzati

    async def start(self):
        while True:
            self.background = Background(self.config)
            self.floor = Floor(self.config)
            self.player = Player(self.config)
            self.welcome_message = WelcomeMessage(self.config)
            self.game_over_message = GameOver(self.config)
            self.pipes = Pipes(self.config)
            self.score = Score(self.config)
            #await self.splash()
            await self.play()
            await self.game_over()

    async def splash(self):
        """Shows welcome splash screen animation of flappy bird"""

        self.player.set_mode(PlayerMode.SHM)

        while True:
            for event in pygame.event.get():
                self.check_quit_event(event)
                if self.is_tap_event(event):
                    return

            self.background.tick()
            self.floor.tick()
            self.player.tick()
            self.welcome_message.tick()

            pygame.display.update()
            await asyncio.sleep(0)
            self.config.tick()

    def check_quit_event(self, event):
        if event.type == QUIT or (
            event.type == KEYDOWN and event.key == K_ESCAPE
        ):
            pygame.quit()
            sys.exit()

    def is_tap_event(self, event):
        m_left, _, _ = pygame.mouse.get_pressed()
        space_or_up = event.type == KEYDOWN and (
            event.key == K_SPACE or event.key == K_UP
        )
        screen_tap = event.type == pygame.FINGERDOWN
        return m_left or space_or_up or screen_tap

    async def play(self):
        self.score.reset()
        self.player.set_mode(PlayerMode.NORMAL)
        total_reward = 0
        total_pipes = 0




        self.background.tick()
        self.floor.tick()
        self.pipes.tick()
        self.score.tick()
        self.player.tick()

        
        ## codice per YOLO prodotto da noi
        surface = pygame.display.get_surface()
        frame = pygame.surfarray.array3d(surface).swapaxes(0, 1)
        results = self.model.predict(frame, imgsz=320, device='cpu', conf=0.5, verbose=False)
        
        state = self.get_state_from_yolo(results)




        while True:
            reward = 1.0
            
            #        reward += 10.0
            #        total_pipes +=1
            #        print("Superato il " + str(total_pipes) + "pipe")

            #for event in pygame.event.get():
            #    self.check_quit_event(event)
            #    if self.is_tap_event(event):
            #        self.player.flap()


            if state:
                # Decidi l'azione da eseguire con l'agente DQN
                action = self.agent.select_action(state)
                if action == 1:
                    self.player.flap()
            else:
                action = 0
                reward -= 5.0  # Penalizza se lo stato non è valido
            

            """ Essendo che ogni esperienza nel buffer salvata è una transizione (state, action, reward, next_state, done), ci serve prendere direttamente il next_state.
              Ciò è fondamentale nella formula di Bellman per aggiornare i Q-values (per sapere quanto vale l'azione eseguita dobbiamo stimare quanto valore
              ha il futuro dopo averla fatta)
            """
            # disegno YOLO (come già facevi)
            for box in results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_id = int(box.cls[0])
                color = (0, 0, 255) if cls_id == 0 else (255, 0, 0)
                pygame.draw.rect(surface, color, (x1, y1, x2 - x1, y2 - y1), 2)

            pygame.display.update()

            # next_state dopo il tick (simulazione avanzata). Avanza il mondo di 1 frame
            self.background.tick()
            self.floor.tick()
            self.pipes.tick()
            self.score.tick()
            self.player.tick()

            # prossimo frame
            surface = pygame.display.get_surface()
            frame = pygame.surfarray.array3d(surface).swapaxes(0, 1)
            results = self.model.predict(frame, imgsz=320, device='cpu', conf=0.5, verbose=False)
            next_state = self.get_state_from_yolo(results)

            done = self.player.collided(self.pipes, self.floor)
            if done:
                reward = -100.0
            else:
                for i, pipe in enumerate(self.pipes.upper):
                    if self.player.crossed(pipe):
                        print(f"Superato il {i + 1}° tubo")
                        self.score.add()
                        reward += 10.0
                if state and next_state:
                    if state[3] > 0 and next_state[3] < state[3] :
                        reward += 0.2
                    if state[3] < 0 and next_state[3] > state[3] :
                        reward += 0.2

            # Store esperienza se valida
            if state and next_state:
                
                #if state[2]==0.0 and state[3]==0.0 and next_state[2]==0.0 and next_state[3] == 0.0:
                #    if next_state[0] > state[0] and 0.70<next_state[0]<0.75484375:
                #        reward -= 10.0
                #    if next_state[0] < state[0] and 0.70<next_state[0]<0.75484375:
                #        reward += 5.0
                self.buffer.store(state, action, reward, next_state, done)

            # Allenamento agente
            if self.buffer.can_sample(self.batch_size):
                batch = self.buffer.sample(self.batch_size)
                self.agent.train(batch)

            await asyncio.sleep(0)
            self.config.tick()
            total_reward += reward
            if self.agent.epsilon < 0.05 and total_reward > 2000:
                torch.save(self.agent.q_network.state_dict(), "dqn_trained.pt")
                print("✅ Modello salvato (epsilon < 0.05)")
            if done:
                print(f"🏁 Episodio {self.episode} | Score: {self.score.score} | Epsilon: {self.agent.epsilon:.3f} | Reward: {total_reward}")
                #print(f"Episodio finito {self.episode} | Reward: {total_reward} | Epsilon: {self.agent.epsilon:.3f}")
                #if self.agent.epsilon > self.agent.epsilon_min:
                #    self.agent.epsilon -= 5e-3
                #    self.agent.epsilon = max(self.agent.epsilon_min, self.agent.epsilon)
                return  # fine round
            ## fine codice YOLO
            state = next_state

    async def game_over(self):
        """crashes the player down and shows gameover image"""

        self.episode += 1
        if self.agent.epsilon > self.agent.epsilon_min:
            decay_rate = 0.0092  # controlla la velocità di decay
            self.agent.epsilon = self.agent.epsilon_min + \
                (self.agent.epsilon_start - self.agent.epsilon_min) * math.exp(-decay_rate * self.episode)
            self.agent.epsilon = max(self.agent.epsilon_min, self.agent.epsilon)
        self.player.set_mode(PlayerMode.CRASH)
        self.pipes.stop()
        self.floor.stop()

        # Mostra la schermata di game over per un po'
        for _ in range(30):  # ≈ 1 secondo se il tuo FPS è 30
            self.background.tick()
            self.floor.tick()
            self.pipes.tick()
            self.score.tick()
            self.player.tick()
            self.game_over_message.tick()
            self.config.tick()
            pygame.display.update()
            await asyncio.sleep(0)

        # Poi ritorna direttamente a start() → nuovo round
        return
    























