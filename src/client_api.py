"""Legătura cu serverul Java (posture-api): trimite perioadele de postură, fără imagini.

Dacă serverul nu e pornit, aplicația merge mai departe normal, doar că nu se salvează statisticile.
"""
import requests

ADRESA_SERVER = "http://localhost:8080"
TIMEOUT = 1   # secunde: dacă serverul nu răspunde repede, nu blocăm camera


class ClientApi:
    def __init__(self, adresa=ADRESA_SERVER):
        self.adresa = adresa
        self.id_sesiune = None      # None = nu suntem conectați la server
        self.neprimite = []         # evenimente care n-au ajuns încă (le retrimitem data viitoare)

    def porneste_sesiune(self):
        try:
            raspuns = requests.post(f"{self.adresa}/api/sessions", timeout=TIMEOUT)
            raspuns.raise_for_status()
            self.id_sesiune = raspuns.json()["id"]
            print(f"Conectat la posture-api, sesiunea {self.id_sesiune}")
        except requests.RequestException:
            print("posture-api nu raspunde - aplicatia merge si fara el (statisticile nu se salveaza).")

    def citeste_prag_alerta(self, implicit):
        """Pragul alertei (în secunde) setat pe server; dacă serverul nu răspunde, valoarea implicită."""
        if self.id_sesiune is None:
            return implicit
        try:
            raspuns = requests.get(f"{self.adresa}/api/settings", timeout=TIMEOUT)
            raspuns.raise_for_status()
            return raspuns.json()["alertAfterSeconds"]
        except requests.RequestException:
            return implicit

    def trimite_eveniment(self, postura, inceput, durata_secunde):
        """O perioadă în aceeași postură, ex. ("cocosat", 14:32:05, 42.7 secunde)."""
        if self.id_sesiune is None or durata_secunde < 1:
            return

        self.neprimite.append({
            "posture": postura,
            "startedAt": inceput.isoformat(timespec="seconds"),   # "2027-01-10T14:32:05"
            "durationSeconds": int(durata_secunde),
        })
        try:
            raspuns = requests.post(f"{self.adresa}/api/sessions/{self.id_sesiune}/events",
                                    json={"events": self.neprimite}, timeout=TIMEOUT)
            raspuns.raise_for_status()
            self.neprimite = []
        except requests.HTTPError as eroare:
            # Serverul a răspuns, dar a refuzat datele (ex. 400): nu are rost să le retrimit
            print("posture-api a refuzat evenimentele:", eroare)
            self.neprimite = []
        except requests.RequestException:
            pass   # serverul nu răspunde acum: le păstrez și le retrimit la următorul eveniment

    def inchide_sesiune(self):
        if self.id_sesiune is None:
            return
        try:
            requests.patch(f"{self.adresa}/api/sessions/{self.id_sesiune}/end", timeout=TIMEOUT)
        except requests.RequestException:
            pass
