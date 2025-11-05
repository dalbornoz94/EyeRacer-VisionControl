import os
import cv2
import mediapipe as mp
import numpy as np
import random
import time
import warnings

# ---------------- LIMPIAR CONSOLA ----------------
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings("ignore")

# ---------------- CONFIGURACIÓN GENERAL ----------------
PLAYER_MODE = "car"

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1)

cap = cv2.VideoCapture(0)

WIDTH, HEIGHT = 960, 720
auto_x = WIDTH // 2
auto_y = HEIGHT - 120
speed = 12
tolerance = 5

lane_lines = np.linspace(0, HEIGHT, 15, dtype=int)
center_ref = None
obstacles = []
spawn_timer = time.time()
game_over = False
calibrated = False
race_finished = False
race_duration =5
race_start_time = None
player_won = False

# ---------------- CONFIGURACIÓN DE PISTA MÁS ANCHA ----------------
PISTA_IZQ = WIDTH//2 - 250
PISTA_DER = WIDTH//2 + 250
AUTO_MARGIN = 40
OBSTACLE_POS = [PISTA_IZQ + 50, PISTA_IZQ + 130, WIDTH//2, PISTA_DER - 130, PISTA_DER - 50]

# ---------------- CARGAR IMÁGENES ----------------
def load_png(path, scale=None):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"No se encontró la imagen: {path}")
    if scale:
        img = cv2.resize(img, (0, 0), fx=scale, fy=scale)
    return img

car_img = load_png("assets/car.png", scale=0.35)
obstacle_imgs = [
    load_png("assets/obstacle.png", scale=0.35),
    load_png("assets/obstacle2.png", scale=0.35),
    load_png("assets/obstacle3.png", scale=0.35),
    load_png("assets/obstacle4.png", scale=0.35),
]

# ---------------- FUNCIONES ----------------
def get_eye_center(landmarks, image_w, image_h):
    right_eye_indices = [33, 133]
    left_eye_indices = [362, 263]
    right_eye = np.mean([[landmarks[i].x * image_w, landmarks[i].y * image_h] for i in right_eye_indices], axis=0)
    left_eye = np.mean([[landmarks[i].x * image_w, landmarks[i].y * image_h] for i in left_eye_indices], axis=0)
    return (right_eye[0] + left_eye[0]) / 2

def check_collision(ax, ay, bx, by, bw, bh):
    return (abs(ax - bx) < (bw//2 + 25)) and (abs(ay - by) < (bh//2 + 45))

def overlay_png(background, overlay, x, y):
    h, w = overlay.shape[:2]
    y1, y2 = y - h//2, y + h//2
    x1, x2 = x - w//2, x + w//2

    y1_bg = max(0, y1)
    y2_bg = min(background.shape[0], y2)
    x1_bg = max(0, x1)
    x2_bg = min(background.shape[1], x2)

    y1_ov = max(0, -y1)
    y2_ov = y1_ov + (y2_bg - y1_bg)
    x1_ov = max(0, -x1)
    x2_ov = x1_ov + (x2_bg - x1_bg)

    if y2_bg - y1_bg == 0 or x2_bg - x1_bg == 0:
        return

    alpha = overlay[y1_ov:y2_ov, x1_ov:x2_ov, 3] / 255.0
    for c in range(3):
        background[y1_bg:y2_bg, x1_bg:x2_bg, c] = (
            alpha * overlay[y1_ov:y2_ov, x1_ov:x2_ov, c] +
            (1 - alpha) * background[y1_bg:y2_bg, x1_bg:x2_bg, c]
        )

def spawn_obstacle():
    x = random.choice(OBSTACLE_POS)
    y = -60
    img = random.choice(obstacle_imgs)
    h, w = img.shape[:2]
    speed_obs = random.randint(6, 13)
    obstacles.append([x, y, w, h, speed_obs, img])

# ---------------- BUCLE PRINCIPAL ----------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (WIDTH, HEIGHT))

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)
    direction = "centro"

    if results.multi_face_landmarks and calibrated and not race_finished:
        for face_landmarks in results.multi_face_landmarks:
            eyes_center_x = get_eye_center(face_landmarks.landmark, WIDTH, HEIGHT)
            diff = eyes_center_x - center_ref
            if diff < -tolerance:
                direction = "izquierda"
            elif diff > tolerance:
                direction = "derecha"

    if not game_over and calibrated and not race_finished:
        if direction == "izquierda":
            auto_x -= speed
        elif direction == "derecha":
            auto_x += speed
        auto_x = max(PISTA_IZQ + AUTO_MARGIN, min(PISTA_DER - AUTO_MARGIN, auto_x))

    # Fondo y carretera más ancha
    frame[:] = (30, 30, 30)
    cv2.rectangle(frame, (PISTA_IZQ, 0), (PISTA_DER, HEIGHT), (50, 50, 50), -1)

    # Líneas laterales
    for y in range(len(lane_lines)):
        cv2.line(frame, (PISTA_IZQ + 20, lane_lines[y]), (PISTA_IZQ + 30, lane_lines[y] + 30), (255,255,255), 2)
        cv2.line(frame, (PISTA_DER - 20, lane_lines[y]), (PISTA_DER - 30, lane_lines[y] + 30), (255,255,255), 2)
        lane_lines[y] += 12
        if lane_lines[y] > HEIGHT:
            lane_lines[y] = 0

    # Línea de llegada
    cv2.line(frame, (PISTA_IZQ, 50), (PISTA_DER, 50), (255, 255, 255), 4)
    cv2.putText(frame, "FINISH", (WIDTH//2 - 50, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    # Obstáculos
    if not game_over and calibrated and not race_finished and time.time() - spawn_timer > 1.0:
        spawn_obstacle()
        spawn_timer = time.time()

    for obs in obstacles[:]:
        if not race_finished:
            obs[1] += obs[4]
        if obs[1] > HEIGHT + 60:
            obstacles.remove(obs)
            continue
        if not game_over and check_collision(auto_x, auto_y, obs[0], obs[1], obs[2], obs[3]):
            game_over = True
            player_won = False
        overlay_png(frame, obs[5], obs[0], obs[1])

    overlay_png(frame, car_img, auto_x, auto_y)

    # Control de carrera
    if calibrated and not race_finished and race_start_time:
        elapsed = time.time() - race_start_time
        if elapsed >= race_duration and not game_over:
            race_finished = True
            player_won = True

    # Textos
    if not calibrated:
        cv2.putText(frame, "Mira al centro y presiona C para calibrar", (100, HEIGHT//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)
    elif game_over:
        cv2.putText(frame, "PERDISTE!!", (WIDTH//2 - 200, HEIGHT//2), cv2.FONT_HERSHEY_SIMPLEX, 2, (0,0,255), 4)
        cv2.putText(frame, "Presiona R para reiniciar", (WIDTH//2 - 200, HEIGHT//2 + 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
    elif race_finished and player_won:
        cv2.putText(frame, "GANASTE!", (WIDTH//2 - 200, HEIGHT//2), cv2.FONT_HERSHEY_SIMPLEX, 2, (0,255,255), 4)
        cv2.putText(frame, "Presiona R para reiniciar", (WIDTH//2 - 200, HEIGHT//2 + 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
    else:
        cv2.putText(frame, f"Mirada: {direction}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,0), 2)
        if race_start_time:
            remaining = int(race_duration - (time.time() - race_start_time))
            cv2.putText(frame, f"Tiempo: {remaining}s", (WIDTH//2 - 70, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255), 2)

    # Mostrar ventana grande
    cv2.namedWindow("Eye Racer - Mejorado", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Eye Racer - Mejorado", WIDTH, HEIGHT)
    cv2.imshow("Eye Racer - Mejorado", frame)

    # Teclas
    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC
        break

    if key == ord('c') and results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            center_ref = get_eye_center(face_landmarks.landmark, WIDTH, HEIGHT)
            calibrated = True
            race_finished = False
            race_start_time = time.time()
            obstacles.clear()
            game_over = False
            player_won = False
            print("[INFO] Recalibración y carrera iniciada")

    if key == ord('r'):
        game_over = False
        race_finished = False
        player_won = False
        obstacles.clear()
        auto_x = WIDTH // 2
        auto_y = HEIGHT - 120
        lane_lines = np.linspace(0, HEIGHT, 15, dtype=int)
        race_start_time = time.time() if calibrated else None

# Liberar cámara y cerrar ventanas
cap.release()
cv2.destroyAllWindows()
