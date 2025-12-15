import os
import sys
import glob
import numpy as np
import yt_dlp
import librosa
import librosa.display
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import cv2
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.preprocessing import image
from sklearn.metrics.pairwise import cosine_similarity

# Config de directorios
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FFMPEG_PATH = os.path.join(BASE_DIR, "SHAZAM+2.0")
DB_DIR = os.path.join(BASE_DIR, "cens_db")

# Revisar si existe ffmpeg
if not os.path.exists(os.path.join(FFMPEG_PATH, "ffmpeg.exe")):
    FFMPEG_PATH = BASE_DIR # Intenta en raiz si no esta en carpeta

if not os.path.exists(os.path.join(FFMPEG_PATH, "ffmpeg.exe")):
    print("Error: Falta ffmpeg.exe")
    sys.exit()

os.environ["PATH"] += os.pathsep + FFMPEG_PATH
if not os.path.exists(DB_DIR): os.makedirs(DB_DIR)

# Nombres bonitos para la grafica
SONG_LABELS = {
    "CardiB_ILikeIt": "Cardi B - I Like It",
    "Original_PeteRodriguez": "Pete Rodriguez - I Like It Like That",
    "CardiB_Bodak": "Cardi B - Bodak Yellow",
    "Original_KodakBlack": "Kodak Black - No Flockin",
    "CardiB_BeCareful": "Cardi B - Be Careful",
    "Original_LaurynHill": "Lauryn Hill - Ex Factor",
    "CardiB_WAP": "Cardi B - WAP",
    "Original_FrankSki": "Frank Ski - Whores In This House",
    "CardiB_Bickenhead": "Cardi B - Bickenhead",
    "Original_ProjectPat": "Project Pat - Chickenhead",
    "CardiB_Press": "Cardi B - Press",
    "Original_Choppa": "Choppa - Choppa Style",
    "CityGirls_Twerk": "City Girls - Twerk ft. Cardi B",
    "Original_ChoppaStyle": "Choppa - Choppa Style (Bounce)"
}

# Cargar VGG16 sin el top
print("Cargando modelo VGG16...")
try:
    model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
except:
    sys.exit()

# Procesar audio a imagen CENS
def process_audio(path_audio, path_save):
    try:
        # offset 10s para saltar intro
        y, sr = librosa.load(path_audio, duration=60, offset=10)
        
        # CQT y CENS para suavizar
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
        cens = librosa.feature.chroma_cens(C=chroma, win_len_smooth=41)
        
        plt.figure(figsize=(10, 10))
        librosa.display.specshow(cens, sr=sr, cmap='inferno')
        plt.axis('off')
        plt.savefig(path_save, bbox_inches='tight', pad_inches=0)
        plt.close()
        return True
    except:
        return False

# Detectar bordes con Canny
def get_edges(path_img):
    img = cv2.imread(path_img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Parametros de umbral
    edges = cv2.Canny(gray, 100, 200)
    return edges

# Descargar mp3 de youtube
def download_mp3(q, fname):
    target = os.path.join(FFMPEG_PATH, f"{fname}.mp3")
    if os.path.exists(target): os.remove(target)
    
    # buscar solo audio oficial
    search_q = f"{q} Official Audio"

    opts = {
        'format': 'bestaudio/best',
        'postprocessors': [{'key': 'FFmpegExtractAudio','preferredcodec': 'mp3'}],
        'outtmpl': os.path.join(FFMPEG_PATH, fname),
        'quiet': True,
        'ffmpeg_location': FFMPEG_PATH,
        'default_search': 'ytsearch1',
        'noplaylist': True,
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([f"ytsearch1:{search_q}"])
        return target if os.path.exists(target) else None
    except: return None

# Vectorizar imagen con VGG
def get_vector(path):
    try:
        img = image.load_img(path, target_size=(224, 224))
        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        x = preprocess_input(x)
        return model.predict(x, verbose=0).flatten()
    except: return None

# Mostrar resultados visuales
def show_dashboard(q_name, path_in, match_id, res):
    plt.figure(figsize=(15, 8))
    
    # 1. Input original
    plt.subplot(2, 3, 1)
    img1 = mpimg.imread(path_in)
    plt.imshow(img1)
    plt.title("Espectrograma CENS")
    plt.axis('off')

    # 2. Input bordes (Canny)
    plt.subplot(2, 3, 2)
    edges = get_edges(path_in)
    plt.imshow(edges, cmap='gray')
    plt.title("Bordes (Estructura)")
    plt.axis('off')

    # 3. Match
    plt.subplot(2, 3, 3)
    path_match = os.path.join(DB_DIR, f"{match_id}.png")
    if os.path.exists(path_match):
        img2 = mpimg.imread(path_match)
        plt.imshow(img2)
        real_name = SONG_LABELS.get(match_id, match_id)
        plt.title(f"Match: {real_name}", color='green')
    plt.axis('off')

    # 4. Grafica de barras
    plt.subplot(2, 1, 2)
    
    top5 = res[:5]
    names = [SONG_LABELS.get(r[0], r[0]) for r in top5]
    vals = [r[1] * 100 for r in top5]
    
    # Invertir orden
    names = names[::-1]
    vals = vals[::-1]
    
    cols = ['gray'] * len(vals)
    cols[-1] = '#1f77b4' # azul para el mejor

    bars = plt.barh(names, vals, color=cols, edgecolor='black')
    
    plt.grid(axis='x', linestyle='--', alpha=0.5)
    plt.xlabel('Similitud (%)')
    plt.title(f'Resultados para: {q_name}')
    plt.xlim(0, 100)

    # Poner numeritos
    for bar in bars:
        w = bar.get_width()
        plt.text(w + 1, bar.get_y() + bar.get_height()/2, 
                 f'{w:.1f}%', va='center')

    plt.tight_layout()
    plt.show()

# Crear dataset si no existe
def check_dataset():
    print("Checando dataset...")
    # lista de canciones
    data = [
        ("CardiB_ILikeIt", "Cardi B I Like It"),
        ("Original_PeteRodriguez", "Pete Rodriguez I Like It Like That"),
        ("CardiB_Bodak", "Cardi B Bodak Yellow"),
        ("Original_KodakBlack", "Kodak Black No Flockin"),
        ("CardiB_BeCareful", "Cardi B Be Careful"),
        ("Original_LaurynHill", "Lauryn Hill Ex Factor"),
        ("CardiB_WAP", "Cardi B WAP"),
        ("Original_FrankSki", "Frank Ski Whores In This House"),
        ("CardiB_Bickenhead", "Cardi B Bickenhead"),
        ("Original_ProjectPat", "Project Pat Chickenhead"),
        ("CityGirls_Twerk", "City Girls Twerk ft Cardi B"),
        ("Original_Choppa", "Choppa Choppa Style"),
        ("CardiB_Press", "Cardi B Press"),
        ("Original_ChoppaStyle", "Choppa Choppa Style New Orleans")
    ]

    for uid, q in data:
        p = os.path.join(DB_DIR, f"{uid}.png")
        if not os.path.exists(p):
            print(f"Descargando {uid}...")
            f = download_mp3(q, "tmp_dl")
            if f:
                process_audio(f, p)
                if os.path.exists(f): os.remove(f)

# Main
if __name__ == "__main__":
    check_dataset()
    
    print("\nIndexando vectores...")
    db_vecs = {}
    files = glob.glob(os.path.join(DB_DIR, "*.png"))
    
    for f in files:
        n = os.path.basename(f).replace(".png", "")
        v = get_vector(f)
        if v is not None: db_vecs[n] = v
        print(".", end="", flush=True)
    print(" Listo.\n")
    
    while True:
        q = input("Pon una cancion (o 'salir'): ")
        if q.lower() == 'salir': break
        
        print(f"Procesando: {q}")
        
        # 1. Pipeline
        mp3 = download_mp3(q, "tmp_q")
        img_p = os.path.join(FFMPEG_PATH, "tmp_q.png")
        
        if mp3 and process_audio(mp3, img_p):
            if os.path.exists(mp3): os.remove(mp3)
            
            # 2. Comparar
            vec_in = get_vector(img_p)
            res = []
            
            for k, v in db_vecs.items():
                sim = cosine_similarity([vec_in], [v])[0][0]
                res.append((k, sim))
            
            res.sort(key=lambda x: x[1], reverse=True)
            
            # 3. Print consola
            best = res[0]
            score = best[1]
            label = SONG_LABELS.get(best[0], best[0])
            
            print("-" * 40)
            if score > 0.90:
                print(f"IDENTIDAD: {label}")
            elif score > 0.65:
                print(f"SAMPLE DETECTADO: {label}")
            else:
                print("No se encontraron coincidencias.")
            print("-" * 40)

            # 4. Graficar
            show_dashboard(q, img_p, best[0], res)
            
            if os.path.exists(img_p): os.remove(img_p)