import asyncio
import sys
import math
from Object_detection.cnn import SSD300
import cv2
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

class SSDBox:
    def __init__(self, cls_id, xyxy, device, image_size):
        if not isinstance(cls_id, int):
            self.cls = cls_id
        else:
            self.cls = torch.tensor([cls_id])
        xyxy = xyxy.clone().detach().float().to(device)  # assicura [1,4]

        W, H = image_size
        scale = torch.tensor([W, H, W, H], dtype=torch.float32, device=device)
        xyxy = xyxy * scale
        self.xyxy = xyxy

class SSDResult:
    def __init__(self, boxes, labels, device):
        frame_width, frame_height = 288, 512
        self.boxes = [SSDBox(cls, box, device, image_size=(frame_width, frame_height)) for cls, box in zip(labels, boxes)]


class Flappy:
    def __init__(self):
        pygame.init()
        window = Window(288, 512)
        screen = pygame.display.set_mode((window.width, window.height))
        images = Images()
        self.n_classes = 3
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
            print("[TRAIN] Device set to: Apple Silicon GPU (mps)")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
            print("[TRAIN] Device set to: CUDA GPU")
        else:
            self.device = torch.device("cpu")
            print("[TRAIN] Device set to: CPU")
        self.model = SSD300(n_classes=self.n_classes)     
        checkpoint = torch.load("src/best_model.pth", map_location="cpu")
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model = self.model.to(self.device)  
        self.model.eval()
        self.episode = 0

        """Setup dell'agente DQN"""
        self.state_dim = 4 # coordinate bird_y, distanza x e y rispetto al buco tra i tubi
        self.action_dim = 2 # due decisioni flap = 1 e no_flap = 0
        self.agent = DQNAgent(self.state_dim, self.action_dim) # creo l'agente con il numero totale di input e output
        self.buffer = ReplayBuffer(capacity=50000) # creo il buffer con capacità massima di esperienze a 10000
        self.batch_size = 64 # dimensione del mini-batch utilizzato per il train (64 esperienze casuali dal buffer per fare una singola iterazione)
        
        self.config = GameConfig(
            screen=screen,
            clock=pygame.time.Clock(),
            fps=30,
            window=window,
            images=images,
            sounds=Sounds(),
        )
    def preprocess_for_SSDResult(self, labels, boxes):
        """
        Trasforma labels e boxes in liste di singoli elementi.
        labels: lista di tensori, ciascuno con 1 o più classi
        boxes: lista di tensori, ciascuno con 1 o più box [1,4] o [N,4]
        """
        processed_labels = []
        processed_boxes = []

        for cls_tensor, box_tensor in zip(labels, boxes):
            # Se ci sono più classi rilevate
            if cls_tensor.ndim > 0 and box_tensor.ndim > 1:
                for cls_id, box in zip(cls_tensor, box_tensor):
                    processed_labels.append(int(cls_id.item()))
                    processed_boxes.append(box.unsqueeze(0) if box.ndim == 1 else box)
            else:
                processed_labels.append(int(cls_tensor.item()))
                processed_boxes.append(box_tensor.unsqueeze(0) if box_tensor.ndim == 1 else box_tensor)

        return processed_labels, processed_boxes
    
    def get_state_from_yolo(self, results):
        min_dist = float('inf')
        bird_box = None
        pipe_box = None
        pipes_fake = []
        pipes = []
        upper_pipe = None
        lower_pipe = None 

        for box in results.boxes:
            cls_id = int(box.cls[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            if cls_id == 1:
                bird_box = (x1, y1, x2, y2)
                break
        
        if bird_box is None:
            return None
    
        bird_x = (bird_box[0] + bird_box[2]) / 2
        bird_y = (bird_box[1] + bird_box[3]) / 2
        bird_center = (bird_x, bird_y)

        for box in results.boxes:
            cls_id = int(box.cls[0])
            if cls_id == 2:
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

        return [bird_y / 512, self.player.vel_y / self.player.max_vel_y, gap_center_x / 288, gap_center_y / 512]  # normalizzati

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

        # Carica il modello addestrato e disattiva l'esplorazione
        self.agent.q_network.load_state_dict(torch.load("src/dqn_trained.pt", map_location=self.device))
        self.agent.q_network.eval()
        self.agent.epsilon = 0.0

        # Setup iniziale
        self.background.tick()
        self.floor.tick()
        self.pipes.tick()
        self.score.tick()
        self.player.tick()

        surface = pygame.display.get_surface()
        frame = pygame.surfarray.array3d(surface).swapaxes(0, 1)
        frame_resized = cv2.resize(frame, (300, 300))
        frame_tensor = torch.tensor(frame_resized, dtype=torch.float32)
        frame_tensor = frame_tensor.permute(2, 0, 1)
        frame_tensor /= 255.0
        frame_tensor = frame_tensor.unsqueeze(0)
        frame_tensor = frame_tensor.to(self.device)
        with torch.no_grad():
            predicted_locs, predicted_scores = self.model(frame_tensor)
            boxes, labels, scores = self.model.detect_objects(
                predicted_locs, predicted_scores,
                min_score=0.2, max_overlap=0.45, top_k=200
            )
        labels_proc, boxes_proc = self.preprocess_for_SSDResult(labels, boxes)
        results = SSDResult(boxes_proc, labels_proc, device=self.device)


        state = self.get_state_from_yolo(results)

        while True:
            # Solo inferenza: niente reward shaping
            if state:
                action = self.agent.select_action(state)
                if action == 1:
                    self.player.flap()
            else:
                action = 0

            # Disegna bounding box YOLO
            pygame.font.init()
            font = pygame.font.SysFont("Arial", 18)

            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_id = int(box.cls[0])
                
                # Colore diverso per classe
                color = (0, 0, 255) if cls_id == 1 else (255, 0, 0)
                
                # Rettangolo
                pygame.draw.rect(surface, color, (x1, y1, x2 - x1, y2 - y1), 2)
                
                # Testo (puoi sostituire con un mapping classe → nome)
                if cls_id == 1:
                    label_text = "Bird" 
                else:
                    label_text = "Pipe"
                text_surface = font.render(label_text, True, color)
                
                # Disegna la label sopra al box
                if y1>=50:
                    surface.blit(text_surface, (x1+3, y1 - 20))
                else:
                    surface.blit(text_surface, (x1+3, y1 + 5))
            pygame.display.update()
            
            # Fai screenshot se premi "s"
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_s:  # premi "s" per screenshot
                        pygame.image.save(surface, "screenshot.png")
                        print("Screenshot salvato!")

            # Avanza il mondo di un frame
            self.background.tick()
            self.floor.tick()
            self.pipes.tick()
            self.score.tick()
            self.player.tick()

            # Nuovo frame + stato
            surface = pygame.display.get_surface()
            frame = pygame.surfarray.array3d(surface).swapaxes(0, 1)
            frame_resized = cv2.resize(frame, (300, 300))
            frame_tensor = torch.tensor(frame_resized, dtype=torch.float32)
            frame_tensor = frame_tensor.permute(2, 0, 1)
            frame_tensor /= 255.0
            frame_tensor = frame_tensor.unsqueeze(0)
            frame_tensor = frame_tensor.to(self.device)
            with torch.no_grad():
                predicted_locs, predicted_scores = self.model(frame_tensor)
                boxes, labels, scores = self.model.detect_objects(
                    predicted_locs, predicted_scores,
                    min_score=0.2, max_overlap=0.45, top_k=200
                )
            labels_proc, boxes_proc = self.preprocess_for_SSDResult(labels, boxes)
            results = SSDResult(boxes_proc, labels_proc, device=self.device)

            next_state = self.get_state_from_yolo(results)

            done = self.player.collided(self.pipes, self.floor)

            if done:
                print(f"🏁 Episodio {self.episode} | Score: {self.score.score} | Posizione morte: ({self.player.x}, {self.player.y})")
                return  # fine episodio
            else:
                for i, pipe in enumerate(self.pipes.upper):
                        if self.player.crossed(pipe):
                            self.score.add()

            await asyncio.sleep(0)
            self.config.tick()
            state = next_state

    async def game_over(self):
        """crashes the player down and shows gameover image"""

        self.episode += 1
        if self.agent.epsilon > self.agent.epsilon_min and self.episode > 50:
            decay_rate = 0.0080  # controlla la velocità di decay
            self.agent.epsilon = self.agent.epsilon_min + \
                (self.agent.epsilon_start - self.agent.epsilon_min) * math.exp(-decay_rate * (self.episode - 50))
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
    























