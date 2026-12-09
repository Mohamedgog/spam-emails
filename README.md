<div align="center">

# Sorter — Email Spam Detection

**An interactive, lecture-style project that shows how a spam classifier makes decisions—and lets you teach it with feedback.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-web%20app-000000?logo=flask&logoColor=white)
![scikit--learn](https://img.shields.io/badge/scikit--learn-TF--IDF%20%2B%20Logistic%20Regression-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-not%20specified-lightgrey)

[Get started](#run-the-project) · [How it works](#how-it-works) · [Gmail setup](#connect-google-gmail) · [API](#api-endpoints)

<br>

![Animated illustration of a message moving between the Ham and Spam sides](classifier-demo.svg)

</div>

> **In short:** Paste a message to get a Ham or Spam prediction and confidence score. See it on a model decision chart, then confirm or correct the prediction to add feedback and retrain the model.

## Contents

<details>
<summary>Open the table of contents</summary>

- [Why this project?](#why-this-project)
- [Features](#features)
- [Dataset at a glance](#dataset-at-a-glance)
- [How it works](#how-it-works)
- [Run the project](#run-the-project)
- [Connect Google Gmail](#connect-google-gmail)
- [API endpoints](#api-endpoints)
- [Project structure](#project-structure)
- [Notes and limitations](#notes-and-limitations)

</details>

## Why this project?

Sorter is an educational web app that pairs a machine-learning model with a visual interface. Instead of hiding the prediction, it shows where a message lands relative to the decision boundary and how user feedback changes the training data.

## Features

| Feature | What it does |
|---|---|
| Classify a message | Paste text to see a Ham (legitimate) or Spam prediction and its confidence. |
| Explore the decision chart | View dataset examples and mistakes; your message appears as a star with a guide arrow. |
| Give feedback | Confirm or correct a prediction. The message is saved to `emails.csv`, then the model is retrained. |
| Check a Gmail inbox | Optionally connect Google and classify the latest 20 inbox messages. Access is read-only. |
| Responsive interface | Use the app on desktop or mobile, with clear result and error states. |

## Dataset at a glance

The app reads `emails.csv`, with two columns: `Category` and `Message`.

| Label | Messages |
|---|---:|
| Total | 5,577 |
| Ham | 4,828 |
| Spam | 749 |

Training uses a stratified 80/20 train/test split with `random_state=42`. The displayed accuracy and error rate are measured on the held-out test split.

## How it works

```mermaid
flowchart LR
    A[Message text] --> B[Normalize text]
    B --> C[Word and character TF-IDF]
    C --> D[Logistic Regression]
    D --> E{Decision score}
    E -->|Below zero| F[Ham]
    E -->|Zero or above| G[Spam]
    F --> H[Confidence and chart]
    G --> H
    H --> I{User feedback}
    I -->|Confirm or correct| J[Save to CSV]
    J --> K[Retrain model]
    K --> H
```

<details>
<summary>Model and chart details</summary>

1. Text is lowercased; URLs, numbers, and currency symbols are replaced with common tokens.
2. Word TF-IDF features include unigrams and bigrams. Character TF-IDF features use n-grams from 2 to 5 characters.
3. `LogisticRegression` uses balanced class weights to account for the smaller Spam class.
4. The decision boundary is a score of zero: negative scores predict Ham and non-negative scores predict Spam. `TruncatedSVD` supplies the chart's vertical coordinate for visualization only; it does not affect the prediction.
5. Cross marks show mistakes on the held-out test split. After feedback, the corrected message is appended to the CSV and the model is trained again.

</details>

## Run the project

### Requirements

- Python 3.10 or newer.
- The included `emails.csv` dataset.
- Internet access is only needed for Google Fonts and the optional Gmail connection.

### Install and start

From the project directory:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Then open [http://localhost:5000](http://localhost:5000).

> The model is trained from `emails.csv` when the app starts, which may take a few seconds. Run `app.py` from the project directory so it can find the dataset.

## Connect Google Gmail

Gmail integration is optional. The app requests the `gmail.readonly` scope and reads the latest 20 inbox messages. It cannot send, delete, or move messages.

<details>
<summary>Local OAuth setup</summary>

1. In Google Cloud Console, create an OAuth client of type **Web application** and enable the Gmail API.
2. Add this authorized redirect URI: `http://localhost:5000/oauth2callback`.
3. Download the OAuth client JSON and save it locally as `client_secret.json` beside `app.py`, or keep it at another secure path.
4. If you use another path, set the `GOOGLE_CLIENT_SECRETS_FILE` environment variable before starting the app.
5. Click **Connect Google** in the app and complete Google's sign-in and consent flow.

`client_secret.json` is excluded by `.gitignore`. Never commit or share it. The app uses the local `localhost` redirect URI.

</details>

### Flask session key

For local use, Flask gets a random session key each time the app starts. To keep sessions valid across restarts, set `SECRET_KEY` to a private random value in your environment. Do not commit it. `.env.example` lists the variable names; the app does not load `.env` files automatically.

## API endpoints

| Route | Method | Purpose |
|---|---|---|
| `/` | `GET` | Serve the web interface. |
| `/api/check` | `POST` | Classify JSON such as `{"text":"message to classify"}`. |
| `/api/graph` | `GET` | Return chart points, accuracy, and error data. |
| `/api/feedback` | `POST` | Save a correction and retrain the model. |
| `/api/status` | `GET` | Check whether Gmail is connected. |
| `/api/inbox` | `GET` | Classify the latest 20 inbox messages after connecting. |
| `/login` and `/logout` | `GET` | Start sign-in and disconnect the account. |

## Project structure

```text
├── app.py                 # Model training, Flask server, API routes, and OAuth
├── index.html             # Interface, interaction, and chart rendering
├── emails.csv             # Ham and Spam training data
├── requirements.txt       # Python dependencies
├── .env.example           # Environment variable names, no secrets
├── .gitignore             # Excludes credentials and local environment files
└── classifier-demo.svg    # Animated illustration used in this README
```

## Notes and limitations

- The bundled dataset contains short labeled messages, while Gmail messages are represented by their subject and snippet. Results on real email may differ from the dataset evaluation.
- Confidence is a model estimate, not a guarantee. Review messages before acting on a prediction.
- Feedback appends messages to the local `emails.csv`, so the data file changes when feedback is submitted.
- This is an educational local project. Its local OAuth redirect and default session-key behavior are not a production deployment configuration.
- The project does not specify a license. Add an appropriate license before redistributing it.

---

<div align="center">Built for learning. Designed to make model decisions visible.</div>

