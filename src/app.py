import time
from collections import deque
from datetime import datetime

import cv2
import joblib
import numpy as np
import pandas as pd

from client_api import ClientApi
from features import NUME_CARACTERISTICI, extrage_caracteristici
from pose_detector import DetectorCorp

# Legătura cu serverul Java (posture-api). Dacă serverul e oprit, aplicația merge și fără el.
client = ClientApi()
client.porneste_sesiune()
SECUNDE_PANA_LA_ALERTA = client.citeste_prag_alerta(implicit=3)

model = joblib.load("models/model.joblib")
detector = DetectorCorp()
camera = cv2.VideoCapture(0)

# Pasul 2: memoria pentru filtrele în timp
ultimele_caracteristici = deque(maxlen=7)    # Lab 5: filtrul median
ultimele_probabilitati = deque(maxlen=15)    # Lab 4: filtrul medie

# Pasul 3: când a început postura greșită (None = stai drept)
inceput_postura_gresita = None

# Pentru server: postura de acum și de când durează (trimit perioada când se schimbă)
postura_curenta = None
inceput_postura_curenta = None

while True:
    ok, cadru = camera.read()
    if not ok:
        print("Nu pot citi de la camera.")
        break

    puncte = detector.detecteaza(cadru)
    postura = None

    if puncte:
        caracteristici = extrage_caracteristici(puncte)
        if caracteristici:
            # Mediana pe ultimele 7 cadre: ignoră un cadru în care punctele „sar”
            ultimele_caracteristici.append(caracteristici)
            mediana = np.median(ultimele_caracteristici, axis=0)
            intrare = pd.DataFrame([mediana], columns=NUME_CARACTERISTICI)

            # Media probabilităților pe ultimele 15 cadre: eticheta nu mai pâlpâie
            ultimele_probabilitati.append(model.predict_proba(intrare)[0])
            medie = np.mean(ultimele_probabilitati, axis=0)
            postura = model.classes_[np.argmax(medie)]

    # Când postura se schimbă, trimit la server perioada care tocmai s-a încheiat
    if postura and postura != postura_curenta:
        if postura_curenta is not None:
            durata_perioada = (datetime.now() - inceput_postura_curenta).total_seconds()
            client.trimite_eveniment(postura_curenta, inceput_postura_curenta, durata_perioada)
        postura_curenta = postura
        inceput_postura_curenta = datetime.now()

    # Alertă doar dacă postura greșită DUREAZĂ peste SECUNDE_PANA_LA_ALERTA
    if postura and postura != "drept":
        if inceput_postura_gresita is None:
            inceput_postura_gresita = time.time()
        durata = time.time() - inceput_postura_gresita
    else:
        inceput_postura_gresita = None
        durata = 0
    alerta = durata > SECUNDE_PANA_LA_ALERTA

    # Afișare: chenar verde sau roșu (culorile în OpenCV sunt BGR!)
    afisare = cv2.flip(cadru, 1)
    culoare = (0, 0, 255) if alerta else (0, 200, 0)
    inaltime, latime = afisare.shape[:2]
    cv2.rectangle(afisare, (0, 0), (latime - 1, inaltime - 1), culoare, 15)
    cv2.putText(afisare, f"Postura: {postura or '-'}  ({durata:.0f}s)", (25, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, culoare, 2)
    if alerta:
        cv2.putText(afisare, "INDREAPTA-TE!", (25, inaltime - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, culoare, 3)

    cv2.imshow("Monitor postura", afisare)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

# La ieșire: trimit ultima perioadă și închid sesiunea pe server
if postura_curenta is not None:
    durata_perioada = (datetime.now() - inceput_postura_curenta).total_seconds()
    client.trimite_eveniment(postura_curenta, inceput_postura_curenta, durata_perioada)
client.inchide_sesiune()
