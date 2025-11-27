import joblib
from colorama import Fore, Style, init
import numpy as np

# Initialize colorama
init(autoreset=True)

# Load saved model and vectorizer
model = joblib.load("severity_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Color mapping for severity
SEVERITY_COLORS = {
    "ERROR": Fore.RED,
    "WARN": Fore.YELLOW,
    "INFO": Fore.GREEN,
    "DEBUG": Fore.CYAN,
    "FATAL": Fore.RED + Style.BRIGHT
}

def predict_severity(log_message):
    vec = vectorizer.transform([log_message])
    
    # prediction
    pred = model.predict(vec)[0]
    
    # probability for confidence
    probs = model.predict_proba(vec)[0]
    prob = np.max(probs) * 100  # Convert to %
    
    return pred, prob

print(Fore.MAGENTA + Style.BRIGHT + "=== LOG SEVERITY RANKER (Enhanced Version) ===")

while True:
    msg = input("\nEnter log message (or type 'quit'): ")

    if msg.lower() == "quit":
        break

    severity, confidence = predict_severity(msg)

    # Apply color
    color = SEVERITY_COLORS.get(severity, Fore.WHITE)

    print(color + f"Predicted Severity: {severity}  ({confidence:.2f}% confidence)")
